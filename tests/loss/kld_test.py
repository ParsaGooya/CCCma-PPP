from dataclasses import dataclass

import pytest
import torch

from S2D4P.loss.kld import KLD, BetaAnnealing


@dataclass
class DummyCvaeOutput:
    output: object = None
    mu: object = None
    log_var: object = None
    cond_mu: object = None
    cond_log_var: object = None


def test_beta_no_warmup():
    beta = BetaAnnealing(beta=1.0, beta_min=0.0, num_epoch_to_warmup=0)
    beta.build(num_batches=10)

    assert beta(0) == pytest.approx(1.0)

    assert beta(1) == pytest.approx(1.0)


def test_beta_linear_increase():
    beta = BetaAnnealing(beta=1.0, beta_min=0.0, num_epoch_to_warmup=2)
    beta.build(num_batches=10)

    assert beta(0) == pytest.approx(0.0)
    assert beta(10) == pytest.approx(0.5)
    assert beta(20) == pytest.approx(1.0)


def test_beta_with_hold_cycle():
    beta = BetaAnnealing(
        beta=1.0,
        beta_min=0.0,
        num_epoch_to_warmup=2,
        num_epochs_to_hold=1,
    )
    beta.build(num_batches=10)

    assert beta(5) < 1.0

    assert beta(25) == pytest.approx(1.0)


def test_beta_requires_build():
    beta = BetaAnnealing()
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        beta(0)


def test_kld_standard_normal():
    kld = KLD()

    mu = torch.zeros(10, 5)
    logvar = torch.zeros(10, 5)

    loss = kld(mu, logvar)

    assert loss.item() < 1e-5


def test_kld_nonzero_mean():
    kld = KLD()

    mu = torch.ones(10, 5)
    logvar = torch.zeros(10, 5)

    loss = kld(mu, logvar)

    assert loss.item() > 0


def test_kld_with_condition():
    kld = KLD()

    mu = torch.ones(10, 5)
    logvar = torch.zeros(10, 5)

    cond_mu = torch.zeros(10, 5)
    cond_logvar = torch.zeros(10, 5)

    loss = kld(mu, logvar, cond_mu=cond_mu, cond_log_var=cond_logvar)

    assert loss.item() > 0


def test_kld_shape_mismatch():
    kld = KLD()

    mu = torch.zeros(10, 5)
    logvar = torch.zeros(10, 4)

    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        kld(mu, logvar)


def test_kld_sum_reduction():
    kld = KLD(reduction="sum")

    mu = torch.ones(10, 5)
    logvar = torch.zeros(10, 5)

    loss = kld(mu, logvar)

    assert loss.item() > 0


class DummyFlowOutput:
    def __init__(self, e_samples, log_det):
        self.e_samples = e_samples
        self.log_det = log_det


class DummyFlow:
    def __init__(self):
        self.flow_sample_size = 2

    def __call__(self, x, condition=None):

        return DummyFlowOutput(
            e_samples=x,
            log_det=torch.zeros(x.shape[0]),
        )


def test_kld_with_flow():
    kld = KLD()

    mu = torch.zeros(4, 3)
    logvar = torch.zeros(4, 3)

    flow = DummyFlow()

    loss = kld(mu, logvar, prior_flow=flow)

    assert loss.item() >= 0


def test_kld_with_flow_and_condition():
    kld = KLD()

    mu = torch.zeros(4, 3)
    logvar = torch.zeros(4, 3)
    cond_mu = torch.ones(4, 3)

    flow = DummyFlow()

    loss = kld(
        mu,
        logvar,
        cond_mu=cond_mu,
        cond_log_var=torch.zeros_like(cond_mu),
        prior_flow=flow,
    )

    assert loss.item() >= 0


def test_flow_clamps_loss():
    kld = KLD()

    dummy_loss = torch.tensor(-1.0)
    kld._has_prior_flow = True

    result = kld._aggregate(dummy_loss, use_flow=True)

    assert result.item() == 0


def test_mean_aggregation():
    kld = KLD(reduction="mean")
    loss = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    result = kld._aggregate(loss, use_flow=False)

    assert result.item() == pytest.approx(loss.mean().item())


def test_sum_aggregation():
    kld = KLD(reduction="sum")
    loss = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    result = kld._aggregate(loss, use_flow=False)

    expected = loss.sum(dim=-1).mean()
    assert result.item() == pytest.approx(expected.item())


def test_beta_rejects_negative_beta_min():
    with pytest.raises(ValueError, match="beta_min"):
        BetaAnnealing(beta_min=-1)


def test_beta_rejects_beta_smaller_than_beta_min():
    with pytest.raises(ValueError, match="beta must be >="):
        BetaAnnealing(
            beta=0.5,
            beta_min=1.0,
        )


def test_beta_rejects_hold_without_warmup():
    with pytest.raises(ValueError, match="num_epochs_to_hold"):
        BetaAnnealing(
            beta=1.0,
            beta_min=0.0,
            num_epoch_to_warmup=0,
            num_epochs_to_hold=1,
        )


def test_beta_hold_cycle_wraps():
    beta = BetaAnnealing(
        beta=1.0,
        beta_min=0.0,
        num_epoch_to_warmup=2,
        num_epochs_to_hold=1,
    )
    beta.build(num_batches=10)

    assert beta(0) == pytest.approx(0.0)
    assert beta(20) == pytest.approx(1.0)
    assert beta(30) == pytest.approx(0.0)


def test_kld_requires_conditional_arguments_together():
    kld = KLD()

    mu = torch.zeros(2, 3)
    log_var = torch.zeros(2, 3)

    with pytest.raises(ValueError, match="provided together"):
        kld(
            mu,
            log_var,
            cond_mu=torch.zeros_like(mu),
        )


def test_kld_requires_conditional_arguments_together_reverse():
    kld = KLD()

    mu = torch.zeros(2, 3)
    log_var = torch.zeros(2, 3)

    with pytest.raises(ValueError, match="provided together"):
        kld(
            mu,
            log_var,
            cond_log_var=torch.zeros_like(mu),
        )


def test_kld_conditional_shape_mismatch():
    kld = KLD()

    mu = torch.zeros(2, 3)
    log_var = torch.zeros(2, 3)

    cond_mu = torch.zeros(2, 3)
    cond_log_var = torch.zeros(2, 4)

    with pytest.raises(ValueError, match="same shape"):
        kld(
            mu,
            log_var,
            cond_mu=cond_mu,
            cond_log_var=cond_log_var,
        )


def test_flow_aggregate_preserves_positive_values():
    kld = KLD()

    loss = torch.tensor(3.5)

    result = kld._aggregate(loss, use_flow=True)

    assert result.item() == pytest.approx(3.5)


def test_kld_print_loss(capsys):
    kld = KLD()

    kld._print_loss(torch.tensor(1.23456))

    captured = capsys.readouterr()

    assert "KLD :" in captured.out


def test_get_normal_matches_reference_tensor():
    kld = KLD()

    ref = torch.zeros(
        2,
        3,
        dtype=torch.float64,
    )

    dist = kld._get_normal(ref, std=2.0)

    assert dist.loc.shape == ref.shape
    assert dist.loc.dtype == ref.dtype
    assert torch.allclose(
        dist.scale,
        torch.full_like(ref, 2.0),
    )


def test_sample_returns_expected_shape():
    kld = KLD()

    mu = torch.zeros(4, 3)
    log_var = torch.zeros(4, 3)

    samples = kld.sample(
        mu,
        log_var,
        sample_size=5,
    )

    assert samples.shape == (5, 4, 3)
