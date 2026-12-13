"""CPU unit tests for scripts/01_run_eval.py extra-lens rules, centering, and multi-layer stability."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_eval_01", REPO / "scripts/01_run_eval.py")
LOCAL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LOCAL)


def test_rule_and_name_parsing():
    assert LOCAL.base_lens("jpp") == "jpp"
    assert LOCAL.rule_of("jpp", "legacy_pinv") == "legacy_pinv"
    assert LOCAL.base_lens("jpp__sign_guarded") == "jpp"
    assert LOCAL.rule_of("jpp__sign_guarded", "legacy_pinv") == "sign_guarded"
    assert LOCAL.base_lens("gain_uc_jpp__pos_sign_guarded") == "gain_uc_jpp"
    assert LOCAL.rule_of("gain_uc_jpp__pos_sign_guarded", "legacy_pinv") == "pos_sign_guarded"
    assert LOCAL.part_of("wide_pooled@attn__microlens_swap") == "attn"
    assert LOCAL.base_lens("wide_pooled@attn__microlens_swap") == "wide_pooled"
    assert LOCAL.rule_of("wide_pooled@attn__microlens_swap", "legacy_pinv") == "microlens_swap"


def test_sign_guarded_pos_sign_guarded_and_microlens_swap():
    d = 32
    a = torch.zeros(d)
    a[0] = 1.0
    b = torch.zeros(d)
    b[1] = 1.0
    pb = LOCAL.build_part_basis(torch.stack([a, b], dim=1), ns=1)

    x = torch.zeros(1, 2, d)
    x[0, 0, 0] = 3.0
    x[0, 1, 0] = -2.0

    # sign_guarded: x + |x^T a| (b - a)
    d_sg = LOCAL.compute_edit_delta(x, pb, ns=1, add=True, remove=True, rule="sign_guarded")
    assert torch.allclose(d_sg[0, 0], 3.0 * (b - a), atol=1e-6)
    assert torch.allclose(d_sg[0, 1], 2.0 * (b - a), atol=1e-6)

    # microlens_swap: h - (h . a) a + |h . a| b
    d_ml = LOCAL.compute_edit_delta(x, pb, ns=1, add=True, remove=True, rule="microlens_swap")
    assert torch.allclose(d_ml[0, 0], -3.0 * a + 3.0 * b, atol=1e-6)
    assert torch.allclose(d_ml[0, 1], +2.0 * a + 2.0 * b, atol=1e-6)

    # pos_sign_guarded stays bounded across 15 stacked residual layers where sign_guarded explodes
    d_psg = LOCAL.compute_edit_delta(x, pb, ns=1, add=True, remove=True, rule="pos_sign_guarded")
    assert torch.allclose(d_psg[0, 0], 3.0 * (b - a), atol=1e-6)
    assert torch.allclose(d_psg[0, 1], torch.zeros(d), atol=1e-6)

    alpha = torch.tensor([1.4142])
    h_sg = (3.0 * a)[None, None, :].clone()
    h_psg = (3.0 * a)[None, None, :].clone()
    for _ in range(15):
        h_sg = h_sg + LOCAL.compute_edit_delta(h_sg, pb, ns=1, add=True, remove=True, rule="sign_guarded", alphas=alpha)
        h_psg = h_psg + LOCAL.compute_edit_delta(h_psg, pb, ns=1, add=True, remove=True, rule="pos_sign_guarded", alphas=alpha)
    assert h_sg.norm().item() > 1e5
    assert h_psg.norm().item() < 10.0


def test_centered_fused_matches_compute_edit_delta():
    g = torch.Generator().manual_seed(7)
    d = 40
    pb = LOCAL.build_part_basis(torch.randn(d, 3, generator=g), ns=2)
    mean_h = torch.randn(d, generator=g) * 5.0
    x = torch.randn(2, 5, d, generator=g)

    basis = {14: {"resid": pb}}
    group_specs = {("itemA", "edit"): (basis, 2, True, True), ("itemA", "ctrl_only"): (basis, 2, False, True)}
    row_meta = [(("itemA", "edit"), 1.25), (("itemA", "ctrl_only"), 0.75)]
    ctx = LOCAL.FusedLegacyPinvContext(row_meta, group_specs, [14], ("resid",), torch.device("cpu"), mean_h={14: mean_h})

    xf = x.float() - mean_h
    fused_delta = torch.bmm(torch.bmm(xf, ctx.A[14]["resid"]), ctx.B_T[14]["resid"])
    ref0 = LOCAL.compute_edit_delta(
        x[0:1], pb, 2, add=True, remove=True, rule="legacy_pinv", alphas=torch.tensor([1.25]), mean_h=mean_h
    )
    ref1 = LOCAL.compute_edit_delta(
        x[1:2], pb, 2, add=False, remove=True, rule="legacy_pinv", alphas=torch.tensor([0.75]), mean_h=mean_h
    )
    assert torch.allclose(fused_delta, torch.cat([ref0, ref1], dim=0), atol=1e-5)
