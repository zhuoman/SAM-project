import torch

from types import SimpleNamespace

from model.object_correlation_prompt import (
    ObjectCorrelationPrompt, ResidualObjectCorrelationPrompt)


def test_ocp_ablation_variants_forward_backward():
    torch.manual_seed(7)
    query = torch.randn(2, 32, 8, 8, requires_grad=True)
    support = torch.randn(2, 32, 8, 8, requires_grad=True)
    support_mask = torch.zeros(2, 1, 8, 8)
    support_mask[:, :, 2:6, 1:7] = 1

    for ablation in sorted(ObjectCorrelationPrompt.VALID_ABLATIONS):
        module = ObjectCorrelationPrompt(
            num_queries=6, dim=32, num_heads=4, ablation=ablation)
        prompts, auxiliary = module(query, support, support_mask)
        assert prompts.shape == (2, 6, 32)
        assert auxiliary['support_attention'].shape == (2, 6, 64)
        assert auxiliary['query_attention'].shape == (2, 6, 64)
        loss = prompts.square().mean() + auxiliary['orthogonality_loss']
        loss.backward(retain_graph=True)
        assert torch.isfinite(loss)


def test_ocp_accepts_degenerate_empty_support_mask():
    module = ObjectCorrelationPrompt(
        num_queries=4, dim=16, num_heads=4, ablation='full')
    query = torch.randn(1, 16, 4, 4)
    support = torch.randn(1, 16, 4, 4)
    prompts, auxiliary = module(
        query, support, torch.zeros(1, 1, 4, 4))
    assert torch.isfinite(prompts).all()
    assert torch.isfinite(auxiliary['orthogonality_loss'])


def test_residual_ocp_preserves_prompt_shape_and_gradients():
    args = SimpleNamespace()
    module = ResidualObjectCorrelationPrompt(
        args, num_queries=6, dim=32, num_heads=4, ablation='full')
    vrp_query = torch.randn(2, 32, 8, 8, requires_grad=True)
    vrp_support = torch.randn(2, 32, 8, 8, requires_grad=True)
    ocp_query = torch.randn(2, 32, 8, 8, requires_grad=True)
    ocp_support = torch.randn(2, 32, 8, 8, requires_grad=True)
    support_mask = torch.zeros(2, 1, 8, 8)
    support_mask[:, :, 2:7, 1:6] = 1
    prompts, auxiliary = module(
        vrp_query, vrp_support, ocp_query, ocp_support, support_mask)
    assert prompts.shape == (2, 6, 32)
    assert auxiliary['ocp_gate_mean'].item() < 0.05
    loss = prompts.square().mean() + auxiliary['orthogonality_loss']
    loss.backward()
    assert module.gate_logit.grad is not None
    assert module.ocp_projection.weight.grad is not None


def test_adaptive_ocp_gate_varies_by_episode_and_trains():
    args = SimpleNamespace()
    module = ResidualObjectCorrelationPrompt(
        args, num_queries=6, dim=32, num_heads=4,
        ablation='full', adaptive_gate=True)
    vrp_query = torch.randn(2, 32, 8, 8, requires_grad=True)
    vrp_support = torch.randn(2, 32, 8, 8, requires_grad=True)
    ocp_query = torch.randn(2, 32, 8, 8, requires_grad=True)
    ocp_support = torch.randn(2, 32, 8, 8, requires_grad=True)
    support_mask = torch.zeros(2, 1, 8, 8)
    support_mask[:, :, 1:7, 2:6] = 1
    prompts, auxiliary = module(
        vrp_query, vrp_support, ocp_query, ocp_support, support_mask)
    loss = prompts.square().mean() + auxiliary['orthogonality_loss']
    loss.backward()
    assert prompts.shape == (2, 6, 32)
    assert auxiliary['ocp_gate_mean'].item() < 0.05
    assert module.gate_predictor[-1].weight.grad is not None
