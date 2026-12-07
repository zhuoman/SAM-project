"""Object-level correlation prompting for the ReliableGraph VRP-SAM model.

The module deliberately keeps the SAM prompt dimensionality unchanged.  It
only changes how the prompt tokens are formed: support object tokens and query
candidate tokens are extracted independently, then correlated at object level.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base.transformer_decoder import PositionEmbeddingSine, transformer_decoder


class _CrossAttention(nn.Module):
    """Post-norm cross attention that also exposes spatial attention maps."""

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            dim, num_heads, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 2, dim))
        self.ffn_norm = nn.LayerNorm(dim)

    def forward(self, tokens, memory, memory_pos=None,
                key_padding_mask=None):
        key = memory if memory_pos is None else memory + memory_pos
        update, weights = self.attention(
            tokens, key, memory,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True)
        tokens = self.norm(tokens + update)
        tokens = self.ffn_norm(tokens + self.ffn(tokens))
        return tokens, weights


class _SelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            dim, num_heads, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens):
        update, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return self.norm(tokens + update)


class ObjectCorrelationPrompt(nn.Module):
    """Build SAM prompt tokens through support/query object correlation.

    Ablations map to the manuscript's OCP design analysis:
      * ``full``: complete object correlation prompting;
      * ``no_support_mask``: standard support cross-attention;
      * ``no_query_prior``: remove the query discriminative prior;
      * ``no_query_prototype``: directly match support tokens to query pixels.
    """

    VALID_ABLATIONS = {
        'full', 'no_support_mask', 'no_query_prior',
        'no_query_prototype'}

    def __init__(self, num_queries, dim=256, num_heads=4,
                 ablation='full'):
        super().__init__()
        if ablation not in self.VALID_ABLATIONS:
            raise ValueError('Unsupported OCP ablation: %s' % ablation)
        self.ablation = ablation
        self.position = PositionEmbeddingSine(dim // 2, normalize=True)
        self.support_queries = nn.Embedding(num_queries, dim)
        self.query_queries = nn.Embedding(num_queries, dim)
        self.support_cross = _CrossAttention(dim, num_heads)
        self.query_cross = _CrossAttention(dim, num_heads)
        self.prototype_cross = _CrossAttention(dim, num_heads)
        self.prompt_self = _SelfAttention(dim, num_heads)

    @staticmethod
    def _flatten_feature(feature):
        return feature.flatten(2).transpose(1, 2)

    @staticmethod
    def _orthogonality_loss(attention):
        """Penalize overlap among normalized object-query attention maps."""
        attention = attention / attention.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        gram = torch.bmm(attention, attention.transpose(1, 2))
        eye = torch.eye(
            gram.shape[-1], device=gram.device,
            dtype=gram.dtype).unsqueeze(0)
        return ((gram - eye) ** 2).mean()

    def forward(self, query_feature, support_feature, support_mask):
        batch_size = query_feature.shape[0]
        query_memory = self._flatten_feature(query_feature)
        support_memory = self._flatten_feature(support_feature)
        query_position = self._flatten_feature(
            self.position(query_feature, None)).to(query_feature.dtype)
        support_position = self._flatten_feature(
            self.position(support_feature, None)).to(support_feature.dtype)

        support_tokens = self.support_queries.weight.unsqueeze(0).expand(
            batch_size, -1, -1)
        support_padding = None
        if self.ablation != 'no_support_mask':
            support_padding = support_mask.flatten(1) < 0.5
            # MultiheadAttention cannot consume an all-masked sample.  This is
            # only a safety path for degenerate annotations.
            empty = support_padding.all(dim=1)
            if empty.any():
                support_padding = support_padding.clone()
                support_padding[empty] = False
        support_tokens, support_attention = self.support_cross(
            support_tokens, support_memory, support_position,
            key_padding_mask=support_padding)

        if self.ablation == 'no_query_prototype':
            prompt_tokens, query_attention = self.prototype_cross(
                support_tokens, query_memory, query_position)
        else:
            query_tokens = self.query_queries.weight.unsqueeze(0).expand(
                batch_size, -1, -1)
            query_tokens, query_attention = self.query_cross(
                query_tokens, query_memory, query_position)
            prompt_tokens, _ = self.prototype_cross(
                support_tokens, query_tokens)

        prompt_tokens = self.prompt_self(prompt_tokens)
        orthogonality = (
            self._orthogonality_loss(support_attention) +
            self._orthogonality_loss(query_attention))
        return prompt_tokens, {
            'orthogonality_loss': orthogonality,
            'support_attention': support_attention,
            'query_attention': query_attention,
        }


class ResidualObjectCorrelationPrompt(nn.Module):
    """Preserve the aligned VRP prompt path and add OCP as a gated residual.

    A replacement OCP decoder discards a strong, already aligned prompt path.
    This wrapper makes the object-correlation branch initially conservative and
    lets training learn a channel-wise contribution without changing the number
    or dimensionality of SAM prompt tokens.
    """

    def __init__(self, args, num_queries, dim=256, num_heads=4,
                 ablation='full', ocp_dim=128, adaptive_gate=False,
                 sam_guided_gate=False, gate_init_logit=-3.0):
        super().__init__()
        ocp_dim = min(ocp_dim, dim)
        self.adaptive_gate = adaptive_gate
        self.sam_guided_gate = sam_guided_gate
        self.vrp_decoder = transformer_decoder(
            args, num_queries, dim, dim * 2)
        self.feature_projection = nn.Conv2d(
            dim, ocp_dim, kernel_size=1, bias=False)
        self.ocp_decoder = ObjectCorrelationPrompt(
            num_queries, ocp_dim, num_heads=num_heads, ablation=ablation)
        self.ocp_norm = nn.LayerNorm(ocp_dim)
        self.ocp_projection = nn.Linear(ocp_dim, dim)
        # The default, sigmoid(-3) ~= 0.047, preserves the validated static
        # residual behaviour and the names/shapes of existing checkpoint keys.
        self.gate_logit = nn.Parameter(
            torch.full((dim,), float(gate_init_logit)))
        if adaptive_gate and not sam_guided_gate:
            self.gate_predictor = nn.Sequential(
                nn.Linear(dim * 3, dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(dim // 2, dim))
            # Start exactly from the already validated conservative gate; the
            # predictor learns episode-specific deviations during training.
            nn.init.zeros_(self.gate_predictor[-1].weight)
            nn.init.zeros_(self.gate_predictor[-1].bias)
        elif sam_guided_gate:
            # Query and support use the same projection.  A small bottleneck
            # keeps this branch below the aligned FCP parameter budget.
            self.sam_projection = nn.Conv2d(
                dim, dim, kernel_size=1, bias=False)
            gate_hidden = max(dim // 8, 16)
            self.sam_gate_predictor = nn.Sequential(
                nn.Linear(dim * 4, gate_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden, dim))
            # Begin exactly at gate_init_logit; episode-specific deviations
            # are learned without perturbing the strong VRP path at step zero.
            nn.init.zeros_(self.sam_gate_predictor[-1].weight)
            nn.init.zeros_(self.sam_gate_predictor[-1].bias)

    @staticmethod
    def _weighted_descriptor(feature, weight):
        weight = F.interpolate(
            weight.float(), size=feature.shape[-2:], mode='bilinear',
            align_corners=False).to(feature.dtype).clamp(0.0, 1.0)
        denominator = weight.flatten(2).sum(-1).clamp_min(1e-6)
        return (feature * weight).flatten(2).sum(-1) / denominator

    def forward(self, vrp_query_feature, vrp_support_feature,
                ocp_query_feature, ocp_support_feature, support_mask,
                query_sam_feature=None, support_sam_feature=None,
                query_prior=None):
        vrp_prompts = self.vrp_decoder(
            vrp_query_feature, vrp_support_feature, support_mask)
        ocp_prompts, auxiliary = self.ocp_decoder(
            self.feature_projection(ocp_query_feature),
            self.feature_projection(ocp_support_feature), support_mask)
        ocp_residual = self.ocp_projection(self.ocp_norm(ocp_prompts))
        gate_logit = self.gate_logit.unsqueeze(0)
        if self.sam_guided_gate:
            if any(value is None for value in (
                    query_sam_feature, support_sam_feature, query_prior)):
                raise ValueError(
                    'SAM-guided OCP gate requires query/support SAM features '
                    'and a query prior')
            vrp_descriptor = vrp_prompts.mean(dim=1)
            ocp_descriptor = ocp_residual.mean(dim=1)
            prompt_disagreement = torch.abs(
                vrp_descriptor - ocp_descriptor)
            projected_query_sam = self.sam_projection(query_sam_feature)
            projected_support_sam = self.sam_projection(support_sam_feature)
            query_sam_descriptor = self._weighted_descriptor(
                projected_query_sam, query_prior)
            support_sam_descriptor = self._weighted_descriptor(
                projected_support_sam, support_mask)
            sam_disagreement = torch.abs(
                query_sam_descriptor - support_sam_descriptor)
            gate_delta = self.sam_gate_predictor(torch.cat([
                vrp_descriptor, ocp_descriptor, prompt_disagreement,
                sam_disagreement], dim=-1))
            gate_logit = gate_logit + gate_delta
        elif self.adaptive_gate:
            vrp_descriptor = vrp_prompts.mean(dim=1)
            ocp_descriptor = ocp_residual.mean(dim=1)
            agreement_descriptor = torch.abs(
                vrp_descriptor - ocp_descriptor)
            gate_delta = self.gate_predictor(torch.cat([
                vrp_descriptor, ocp_descriptor,
                agreement_descriptor], dim=-1))
            gate_logit = gate_logit + gate_delta
        gate = torch.sigmoid(gate_logit).unsqueeze(1)
        prompts = vrp_prompts + gate * ocp_residual
        auxiliary['ocp_gate_mean'] = gate.mean()
        auxiliary['ocp_gate_std'] = gate.std(unbiased=False)
        return prompts, auxiliary
