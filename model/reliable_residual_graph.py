"""Reliability-weighted residual graph enhancement for query features."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def masked_average_pool(features, masks, eps=1e-6):
    weights = masks.to(features.dtype)
    area = weights.flatten(2).sum(-1).clamp_min(eps)
    nodes = torch.einsum('bchw,bnhw->bnc', features, weights)
    return nodes / area.unsqueeze(-1), area


def feature_coherence(features, masks, nodes, eps=1e-6):
    """Mean pixel-to-centroid cosine similarity, mapped from [-1,1] to [0,1]."""
    normalized_features = F.normalize(features, dim=1, eps=eps)
    normalized_nodes = F.normalize(nodes, dim=-1, eps=eps)
    similarity = torch.einsum('bchw,bnc->bnhw', normalized_features, normalized_nodes)
    weights = masks.to(similarity.dtype)
    coherence = (similarity * weights).flatten(2).sum(-1)
    coherence = coherence / weights.flatten(2).sum(-1).clamp_min(eps)
    return ((coherence + 1.0) * 0.5).clamp(0.0, 1.0)


def residual_grid_masks(covered, block_size):
    """Split uncovered feature locations into fixed spatial residual nodes."""
    batch, _, height, width = covered.shape
    rows = math.ceil(height / block_size)
    cols = math.ceil(width / block_size)
    masks = covered.new_zeros((batch, rows * cols, height, width))
    centres = covered.new_zeros((batch, rows * cols, 2), dtype=torch.float32)
    index = 0
    for row in range(rows):
        y0, y1 = row * block_size, min((row + 1) * block_size, height)
        for col in range(cols):
            x0, x1 = col * block_size, min((col + 1) * block_size, width)
            masks[:, index, y0:y1, x0:x1] = ~covered[:, 0, y0:y1, x0:x1]
            centres[:, index, 0] = (y0 + y1 - 1) * 0.5
            centres[:, index, 1] = (x0 + x1 - 1) * 0.5
            index += 1
    return masks, centres


def mask_centres(masks, eps=1e-6):
    """Return mask centroids in normalized [0, 1] coordinates."""
    height, width = masks.shape[-2:]
    y = torch.linspace(0, 1, height, device=masks.device, dtype=torch.float32)
    x = torch.linspace(0, 1, width, device=masks.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    weights = masks.float()
    area = weights.flatten(2).sum(-1).clamp_min(eps)
    centre_y = (weights * yy).flatten(2).sum(-1) / area
    centre_x = (weights * xx).flatten(2).sum(-1) / area
    return torch.stack((centre_y, centre_x), dim=-1)


class ReliabilityGraphLayer(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        if dim % num_heads:
            raise ValueError('dim must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, nodes, adjacency, reliability, valid,
                attention_mode='logit', reliability_strength=2.0):
        batch, count, dim = nodes.shape
        q = self.q(nodes).view(batch, count, self.num_heads, self.head_dim)
        k = self.k(nodes).view(batch, count, self.num_heads, self.head_dim)
        v = self.v(nodes).view(batch, count, self.num_heads, self.head_dim)
        logits = torch.einsum('bihd,bjhd->bijh', q, k) / math.sqrt(self.head_dim)
        if attention_mode == 'logit':
            source_prior = reliability.clamp_min(1e-4).log()
            logits = logits + reliability_strength * source_prior[:, None, :, None]
        allowed = adjacency & valid[:, :, None] & valid[:, None, :]
        logits = logits.masked_fill(~allowed[..., None], -1e4)
        attention = logits.softmax(dim=2)
        source_values = (v * reliability[:, :, None, None]
                         if attention_mode == 'value' else v)
        message = torch.einsum('bijh,bjhd->bihd', attention, source_values).flatten(2)
        updated = self.norm(nodes + self.out(message))
        return updated * valid.unsqueeze(-1)


class ReliableResidualGraph(nn.Module):
    """Enhance query features using reliable SAM and uncovered-region nodes.

    Variants correspond directly to the requested ablation table:
    ``original``, ``reliability``, ``residual``, and ``full``.
    """

    def __init__(self, dim=256, variant='full', num_layers=2, num_heads=4,
                 residual_block_size=8, similarity_threshold=0.25,
                 residual_alpha=0.1, coherence_source='resnet',
                 refinement_mode='selective', graph_topk=8,
                 reliability_strength=2.0, residual_topk=4,
                 spatial_weight=0.5):
        super().__init__()
        if variant not in {'original', 'reliability', 'residual', 'full'}:
            raise ValueError(f'Unsupported graph variant: {variant}')
        self.variant = variant
        self.use_reliability = variant in {'reliability', 'full'}
        self.use_residual = variant in {'residual', 'full'}
        self.residual_block_size = residual_block_size
        self.similarity_threshold = similarity_threshold
        if coherence_source not in {'resnet', 'dual'}:
            raise ValueError(f'Unsupported coherence source: {coherence_source}')
        self.coherence_source = coherence_source
        if refinement_mode not in {'legacy', 'calibrated', 'selective'}:
            raise ValueError(f'Unsupported refinement mode: {refinement_mode}')
        self.refinement_mode = refinement_mode
        self.graph_topk = graph_topk
        self.reliability_strength = reliability_strength
        self.residual_topk = residual_topk
        self.spatial_weight = spatial_weight
        self.layers = nn.ModuleList([
            ReliabilityGraphLayer(dim, num_heads) for _ in range(num_layers)
        ])
        self.output = nn.Conv2d(dim, dim, 1, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(residual_alpha)))
        self.quality_weights = nn.Parameter(torch.zeros(3))
        self.selective_gate = nn.Conv2d(dim * 2 + 1, 1, 1)
        nn.init.zeros_(self.selective_gate.weight)
        nn.init.constant_(self.selective_gate.bias, math.log(0.2 / 0.8))
        self.uncovered_gate = nn.Conv2d(dim * 2 + 1, 1, 1)
        nn.init.zeros_(self.uncovered_gate.weight)
        nn.init.constant_(self.uncovered_gate.bias, math.log(0.4 / 0.6))

    @staticmethod
    def _normal_adjacency(valid):
        adjacency = valid[:, :, None] & valid[:, None, :]
        eye = torch.eye(valid.shape[1], device=valid.device, dtype=torch.bool)[None]
        return adjacency | eye

    def _sparse_normal_adjacency(self, nodes, valid):
        count = nodes.shape[1]
        similarity = torch.einsum(
            'bnc,bmc->bnm', F.normalize(nodes, dim=-1),
            F.normalize(nodes, dim=-1))
        similarity = similarity.masked_fill(~valid[:, None, :], -1e4)
        topk = min(max(1, self.graph_topk), count)
        indices = similarity.topk(topk, dim=-1).indices
        adjacency = torch.zeros_like(similarity, dtype=torch.bool)
        adjacency.scatter_(2, indices, True)
        adjacency &= valid[:, :, None] & valid[:, None, :]
        adjacency = adjacency | adjacency.transpose(1, 2)
        eye = torch.eye(count, device=nodes.device, dtype=torch.bool)[None]
        return adjacency | (eye & valid[:, :, None] & valid[:, None, :])

    @staticmethod
    def _relative_score(score, valid, eps=1e-5):
        weights = valid.to(score.dtype)
        count = weights.sum(1, keepdim=True).clamp_min(1.0)
        mean = (score * weights).sum(1, keepdim=True) / count
        variance = ((score - mean).square() * weights).sum(1, keepdim=True) / count
        standardized = (score - mean) / variance.add(eps).sqrt()
        return standardized.clamp(-3, 3).sigmoid() * weights

    def _topology(self, normal_masks, normal_nodes, normal_valid,
                  residual_masks, residual_nodes, residual_valid,
                  residual_centres=None):
        batch, normal_count = normal_valid.shape
        residual_count = residual_valid.shape[1]
        total = normal_count + residual_count
        adjacency = torch.zeros((batch, total, total), device=normal_masks.device,
                                dtype=torch.bool)
        if self.refinement_mode == 'selective':
            adjacency[:, :normal_count, :normal_count] = \
                self._sparse_normal_adjacency(normal_nodes, normal_valid)
        else:
            adjacency[:, :normal_count, :normal_count] = \
                self._normal_adjacency(normal_valid)

        # Residual-to-mask edges require spatial contact and feature similarity.
        dilated_normal = F.max_pool2d(normal_masks.float(), 3, stride=1, padding=1) > 0
        spatial = torch.einsum(
            'bnhw,brhw->bnr', dilated_normal.float(), residual_masks.float()) > 0
        similarity = torch.einsum(
            'bnc,brc->bnr', F.normalize(normal_nodes, dim=-1),
            F.normalize(residual_nodes, dim=-1))
        cross = spatial
        if self.refinement_mode == 'selective' and residual_centres is not None:
            normal_centres = mask_centres(normal_masks)
            height, width = normal_masks.shape[-2:]
            normalized_residual_centres = residual_centres.clone()
            normalized_residual_centres[..., 0] /= max(height - 1, 1)
            normalized_residual_centres[..., 1] /= max(width - 1, 1)
            distance = torch.cdist(normal_centres, normalized_residual_centres)
            route_score = similarity - self.spatial_weight * distance
            route_score = route_score.masked_fill(~normal_valid[:, :, None], -1e4)
            route_score = route_score.masked_fill(~residual_valid[:, None, :], -1e4)
            topk = min(max(1, self.residual_topk), normal_count)
            indices = route_score.transpose(1, 2).topk(topk, dim=-1).indices
            routed = torch.zeros(
                batch, residual_count, normal_count,
                device=normal_masks.device, dtype=torch.bool)
            routed.scatter_(2, indices, True)
            cross = cross | routed.transpose(1, 2)
        cross &= similarity >= self.similarity_threshold
        cross &= normal_valid[:, :, None] & residual_valid[:, None, :]
        # In selective refinement residual nodes receive evidence from reliable
        # mask nodes, but cannot inject unknown-region noise back into them.
        if self.refinement_mode == 'legacy':
            adjacency[:, :normal_count, normal_count:] = cross
        adjacency[:, normal_count:, :normal_count] = cross.transpose(1, 2)

        # Residual nodes do not communicate with unrelated residual regions;
        # apart from self-loops, they only use the restricted mask-node edges.
        residual_edges = torch.eye(residual_count, device=normal_masks.device,
                                   dtype=torch.bool)
        adjacency[:, normal_count:, normal_count:] = residual_edges[None]
        adjacency &= torch.cat((normal_valid, residual_valid), 1)[:, :, None]
        adjacency &= torch.cat((normal_valid, residual_valid), 1)[:, None, :]
        return adjacency

    def forward(self, features, masks, predicted_iou, stability_score,
                sam_features=None):
        masks = F.interpolate(masks.float(), size=features.shape[-2:], mode='nearest') > 0.5
        normal_nodes, normal_area = masked_average_pool(features, masks)
        normal_valid = normal_area > 0
        resnet_coherence = feature_coherence(features, masks, normal_nodes)
        sam_coherence = None
        if self.use_reliability and self.coherence_source == 'dual':
            if sam_features is None:
                raise ValueError('Dual-view reliability requires SAM image features')
            sam_features = F.interpolate(
                sam_features.float(), size=features.shape[-2:],
                mode='bilinear', align_corners=False)
            sam_nodes, _ = masked_average_pool(sam_features, masks)
            sam_coherence = feature_coherence(sam_features, masks, sam_nodes)
            # Both views must consider an object region internally coherent.
            # The geometric mean avoids one high score hiding one poor view.
            coherence = (resnet_coherence * sam_coherence).clamp_min(1e-6).sqrt()
        else:
            coherence = resnet_coherence

        if self.use_reliability:
            if self.refinement_mode == 'selective':
                quality = torch.stack((
                    self._relative_score(predicted_iou, normal_valid),
                    self._relative_score(stability_score, normal_valid),
                    self._relative_score(coherence, normal_valid),
                ), dim=-1)
                weights = self.quality_weights.softmax(0)
                logits = torch.logit(quality.clamp(1e-4, 1 - 1e-4))
                normal_reliability = torch.sigmoid(
                    (logits * weights).sum(-1))
            else:
                quality = torch.stack((
                    predicted_iou.clamp(0, 1),
                    stability_score.clamp(0, 1),
                    coherence,
                ), dim=-1)
                normal_reliability = quality.clamp_min(1e-6).prod(-1).pow(1.0 / 3.0)
        else:
            normal_reliability = torch.ones_like(coherence)
        normal_reliability = normal_reliability * normal_valid

        covered = masks.any(dim=1, keepdim=True)
        if self.use_residual:
            residual_masks, residual_centres = residual_grid_masks(
                covered, self.residual_block_size)
            residual_nodes, residual_area = masked_average_pool(features, residual_masks)
            residual_valid = residual_area > 0
            nodes = torch.cat((normal_nodes, residual_nodes), dim=1)
            valid = torch.cat((normal_valid, residual_valid), dim=1)
            adjacency = self._topology(
                masks, normal_nodes, normal_valid,
                residual_masks, residual_nodes, residual_valid,
                residual_centres=residual_centres)
            if self.refinement_mode == 'calibrated':
                # An uncovered node has no independent semantic confidence.
                # Its trust is inherited from adjacent, reliable SAM regions.
                incoming = adjacency[:, normal_nodes.shape[1]:,
                                     :normal_nodes.shape[1]].to(nodes.dtype)
                residual_reliability = (
                    incoming * normal_reliability[:, None, :]).sum(-1)
                residual_reliability /= incoming.sum(-1).clamp_min(1.0)
            elif self.refinement_mode == 'selective':
                residual_reliability = torch.full_like(residual_area, 0.5)
            else:
                residual_reliability = torch.ones_like(residual_area)
            reliability = torch.cat((
                normal_reliability,
                residual_reliability * residual_valid), dim=1)
            all_masks = torch.cat((masks, residual_masks), dim=1)
        else:
            nodes = normal_nodes
            valid = normal_valid
            reliability = normal_reliability
            adjacency = (self._sparse_normal_adjacency(nodes, valid)
                         if self.refinement_mode == 'selective'
                         else self._normal_adjacency(valid))
            all_masks = masks

        initial_nodes = nodes
        for layer in self.layers:
            nodes = layer(
                nodes, adjacency, reliability, valid,
                attention_mode=('logit' if self.refinement_mode == 'selective'
                                else 'value'),
                reliability_strength=self.reliability_strength)

        values = (nodes - initial_nodes
                  if self.refinement_mode in {'calibrated', 'selective'}
                  else nodes)
        if self.refinement_mode == 'selective':
            normal_weights = masks.to(nodes.dtype)
            normal_backfill = torch.einsum(
                'bnc,bnhw->bchw', values[:, :normal_nodes.shape[1]], normal_weights)
            normal_backfill /= normal_weights.sum(1, keepdim=True).clamp_min(1.0)
            confidence = (masks.to(normal_reliability.dtype) *
                          normal_reliability[:, :, None, None]).amax(1, keepdim=True)
            covered_uncertainty = ((1.0 - confidence) * covered
                                   if self.use_reliability else covered.float())
            covered_gate = torch.sigmoid(self.selective_gate(
                torch.cat((features, normal_backfill, covered_uncertainty), dim=1)))
            covered_delta = (0.5 * covered_gate * covered_uncertainty *
                             self.output(normal_backfill))

            if self.use_residual:
                residual_values = values[:, normal_nodes.shape[1]:]
                residual_weights = residual_masks.to(nodes.dtype)
                residual_backfill = torch.einsum(
                    'brc,brhw->bchw', residual_values, residual_weights)
                residual_backfill /= residual_weights.sum(1, keepdim=True).clamp_min(1.0)
                uncovered = (~covered).to(features.dtype)
                hole_gate = torch.sigmoid(self.uncovered_gate(
                    torch.cat((features, residual_backfill, uncovered), dim=1)))
                uncovered_delta = 0.75 * hole_gate * uncovered * self.output(residual_backfill)
            else:
                hole_gate = torch.zeros_like(covered_gate)
                uncovered_delta = torch.zeros_like(covered_delta)
            uncertainty = covered_uncertainty
            gate = covered_gate
            enhanced = features + covered_delta + uncovered_delta
        elif self.refinement_mode == 'calibrated':
            normal_weights = masks.to(nodes.dtype)
            normal_values = values[:, :normal_nodes.shape[1]]
            normal_values = normal_values * normal_reliability.unsqueeze(-1)
            normal_backfill = torch.einsum(
                'bnc,bnhw->bchw', normal_values, normal_weights)
            normal_backfill /= normal_weights.sum(1, keepdim=True).clamp_min(1.0)

            if self.use_residual:
                residual_values = values[:, normal_nodes.shape[1]:]
                residual_values = residual_values * residual_reliability.unsqueeze(-1)
                residual_weights = residual_masks.to(nodes.dtype)
                residual_backfill = torch.einsum(
                    'brc,brhw->bchw', residual_values, residual_weights)
                residual_backfill /= residual_weights.sum(1, keepdim=True).clamp_min(1.0)
            else:
                residual_backfill = torch.zeros_like(normal_backfill)
            delta = self.output(normal_backfill + residual_backfill)
            enhanced = features + self.alpha * delta
            gate = (
                masks.to(normal_reliability.dtype) *
                normal_reliability[:, :, None, None]).amax(1, keepdim=True)
            uncertainty = 1.0 - gate
            hole_gate = (
                torch.einsum(
                    'br,brhw->bhw', residual_reliability,
                    residual_masks.to(residual_reliability.dtype))[:, None]
                if self.use_residual else torch.zeros_like(gate))
        else:
            weights = all_masks.to(nodes.dtype)
            backfill = torch.einsum('bnc,bnhw->bchw', values, weights)
            backfill /= weights.sum(1, keepdim=True).clamp_min(1.0)
            uncertainty = torch.ones_like(covered, dtype=features.dtype)
            gate = torch.ones_like(uncertainty)
            hole_gate = torch.ones_like(uncertainty)
            enhanced = features + self.alpha * self.output(backfill)
        diagnostics = {
            'reliability': normal_reliability.detach(),
            'coherence': coherence.detach(),
            'resnet_coherence': resnet_coherence.detach(),
            'sam_coherence': (sam_coherence.detach()
                              if sam_coherence is not None else None),
            'covered': covered.detach(),
            'normal_valid': normal_valid.detach(),
            'uncertainty': uncertainty.detach(),
            'refinement_gate': gate.detach(),
            'uncovered_gate': hole_gate.detach(),
            'residual_reliability': (
                residual_reliability.detach() if self.use_residual else None),
            'residual_cross_edges': (adjacency[:, normal_nodes.shape[1]:,
                                                :normal_nodes.shape[1]].sum().detach()
                                     if self.use_residual else
                                     torch.zeros((), device=features.device)),
            'residual_feedback_edges': (
                adjacency[:, :normal_nodes.shape[1],
                          normal_nodes.shape[1]:].sum().detach()
                if self.use_residual else
                torch.zeros((), device=features.device)),
        }
        return enhanced, diagnostics
