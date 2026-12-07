import torch
import numpy as np
from pathlib import Path

from model.reliable_residual_graph import ReliableResidualGraph, residual_grid_masks
from data.sam_region_cache import load_sam_regions
from model.VRP_encoder import VRP_encoder
from train import uncovered_region_loss


def test_residual_masks_cover_only_uncovered_pixels():
    covered = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    covered[:, :, 2:6, 2:6] = True
    residual, _ = residual_grid_masks(covered, block_size=4)
    assert not (residual & covered).any()
    assert torch.equal(residual.any(1, keepdim=True), ~covered)


def test_all_ablation_variants_forward_backward():
    torch.manual_seed(0)
    for variant in ('original', 'reliability', 'residual', 'full'):
        features = torch.randn(2, 32, 8, 8, requires_grad=True)
        masks = (torch.rand(2, 6, 16, 16) > 0.75).float()
        iou = torch.rand(2, 6)
        stability = torch.rand(2, 6)
        sam_features = torch.randn(2, 24, 8, 8)
        module = ReliableResidualGraph(
            dim=32, variant=variant, num_layers=2, num_heads=4,
            residual_block_size=4)
        output, diagnostics = module(
            features, masks, iou, stability, sam_features=sam_features)
        output.mean().backward()
        assert output.shape == features.shape
        assert torch.isfinite(output).all()
        assert diagnostics['reliability'].shape == iou.shape
        assert features.grad is not None


def test_dual_view_reliability_uses_sam_feature_coherence():
    features = torch.ones(1, 8, 4, 4)
    masks = torch.zeros(1, 2, 4, 4)
    masks[:, 0, :, :2] = 1
    masks[:, 1, :, 2:] = 1
    quality = torch.ones(1, 2)
    sam_features = torch.ones(1, 6, 4, 4)
    sam_features[:, :, ::2, 2:] = -1
    module = ReliableResidualGraph(
        dim=8, variant='reliability', num_layers=1, num_heads=2,
        coherence_source='dual')
    _, diagnostics = module(
        features, masks, quality, quality, sam_features=sam_features)
    assert diagnostics['reliability'][0, 0] > diagnostics['reliability'][0, 1]
    assert diagnostics['sam_coherence'] is not None


def test_selective_refinement_is_uncertainty_gated():
    features = torch.randn(1, 16, 8, 8)
    masks = torch.zeros(1, 2, 8, 8)
    masks[:, 0, :, :4] = 1
    masks[:, 1, :, 4:] = 1
    module = ReliableResidualGraph(
        dim=16, variant='full', num_layers=1, num_heads=4,
        coherence_source='resnet', refinement_mode='selective')
    output, diagnostics = module(
        features, masks, torch.tensor([[0.95, 0.6]]),
        torch.tensor([[0.98, 0.7]]))
    assert output.shape == features.shape
    assert diagnostics['uncertainty'].shape == (1, 1, 8, 8)
    assert diagnostics['refinement_gate'].min() >= 0
    assert diagnostics['refinement_gate'].max() <= 1


def test_uncovered_nodes_receive_routed_mask_messages():
    features = torch.randn(1, 16, 8, 8)
    masks = torch.zeros(1, 2, 8, 8)
    masks[:, 0, :, :2] = 1
    masks[:, 1, 2:6, 2:4] = 1
    module = ReliableResidualGraph(
        dim=16, variant='full', num_layers=1, num_heads=4,
        residual_block_size=2, coherence_source='resnet',
        refinement_mode='selective', residual_topk=2)
    _, diagnostics = module(
        features, masks, torch.tensor([[0.95, 0.8]]),
        torch.tensor([[0.98, 0.85]]))
    assert diagnostics['residual_cross_edges'].item() > 0
    assert diagnostics['uncovered_gate'].shape == (1, 1, 8, 8)


def test_calibrated_residual_nodes_are_directional_and_confidence_bounded():
    features = torch.randn(1, 16, 8, 8, requires_grad=True)
    masks = torch.zeros(1, 2, 8, 8)
    masks[:, 0, :, :2] = 1
    masks[:, 1, 2:6, 2:4] = 1
    quality = torch.tensor([[0.95, 0.55]])
    module = ReliableResidualGraph(
        dim=16, variant='full', num_layers=1, num_heads=4,
        residual_block_size=2, coherence_source='resnet',
        refinement_mode='calibrated')
    output, diagnostics = module(features, masks, quality, quality)
    output.mean().backward()
    residual_reliability = diagnostics['residual_reliability']
    assert output.shape == features.shape
    assert features.grad is not None
    assert diagnostics['residual_cross_edges'].item() > 0
    assert diagnostics['residual_feedback_edges'].item() == 0
    assert residual_reliability.min() >= 0
    assert residual_reliability.max() <= diagnostics['reliability'].max() + 1e-6


def test_uncovered_loss_rewards_correct_hole_prediction():
    target = torch.zeros(1, 4, 4)
    target[:, 1:3, 1:3] = 1
    coverage = torch.zeros(1, 4, 4, dtype=torch.bool)
    correct = torch.where(target.bool(), torch.tensor(5.0), torch.tensor(-5.0))
    wrong = -correct
    assert (uncovered_region_loss(correct, target, coverage) <
            uncovered_region_loss(wrong, target, coverage))


def test_mask_perturbations_are_deterministic(tmp_path):
    cache = Path(tmp_path) / 'pascal'
    cache.mkdir(parents=True)
    masks = np.zeros((10, 16, 16), dtype=np.bool_)
    for index in range(10):
        masks[index, index:index + 4, index:index + 4] = True
    np.savez_compressed(
        cache / 'sample.npz', masks=masks,
        predicted_iou=np.linspace(0.5, 0.9, 10, dtype=np.float32),
        stability_score=np.linspace(0.6, 0.95, 10, dtype=np.float32))
    for perturbation in ('delete', 'erode', 'noise'):
        first = load_sam_regions(
            tmp_path, 'pascal', 'sample', 20, perturbation, 30, 7)
        second = load_sam_regions(
            tmp_path, 'pascal', 'sample', 20, perturbation, 30, 7)
        assert torch.equal(first['masks'], second['masks'])
        assert torch.equal(first['coverage'], first['masks'].any(0))


def test_five_shot_path_uses_each_support_image():
    class DummyModel(torch.nn.Module):
        predict_mask_nshot = VRP_encoder.predict_mask_nshot
        use_original_imgsize = False
        graph_variant = 'original'

        def forward(self, condition, query_img, support_img, support_mask,
                    training, **kwargs):
            assert support_img.ndim == 4
            return torch.zeros(query_img.shape[0], 3, 256), support_mask

    class DummySam(torch.nn.Module):
        def forward(self, query_img, query_name, protos, input_point=None):
            masks = torch.zeros(query_img.shape[0], 1, *query_img.shape[-2:])
            return masks, masks.squeeze(1)

    class Args:
        condition = 'mask'

    batch = {
        'query_img': torch.zeros(1, 3, 32, 32),
        'query_mask': torch.ones(1, 32, 32),
        'query_name': ['query'],
        'support_imgs': torch.zeros(1, 5, 3, 32, 32),
        'support_masks': torch.ones(1, 5, 32, 32),
        'support_names': [('s0',), ('s1',), ('s2',), ('s3',), ('s4',)],
    }
    sam = DummySam()
    prediction, _, _ = DummyModel().predict_mask_nshot(
        Args(), batch, sam, nshot=5)
    assert prediction.shape == (1, 32, 32)
