"""Verify exact numerical parity of vectorized FusedLegacyPinvContext against reference compute_edit_delta."""

import torch

from causal_concept_swap.editing import (
    FusedLegacyPinvContext,
    build_part_basis,
    compute_edit_delta,
)


def test_fused_legacy_pinv_exact_parity_and_compaction():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    width = 128
    group_specs = {}
    for g, (ns, add, rem) in enumerate([(3, True, True), (4, False, True), (2, True, False), (3, True, True)]):
        V = torch.randn(width, ns + 1)
        pb = build_part_basis(V, ns)
        group_specs[g] = ({14: {"resid": pb}}, ns, add, rem)

    row_meta = [(0, 0.7071), (1, 1.4142), (2, 1.0), (3, 0.3536), (0, 1.4142), (None, 0.0)]
    ctx = FusedLegacyPinvContext(row_meta, group_specs, [14], ("resid",), dev)
    x = torch.randn(len(row_meta), 5, width, dtype=torch.float32)

    out_fused = ctx.apply(x, 14, "resid")
    out_ref = x.clone()
    for r, (g, a) in enumerate(row_meta):
        if g is None:
            continue
        basis, ns, add, rem = group_specs[g]
        d = compute_edit_delta(
            x[r : r + 1],
            basis[14]["resid"],
            ns,
            add=add,
            remove=rem,
            rule="legacy_pinv",
            alphas=torch.tensor([a]),
        )
        out_ref[r : r + 1] = x[r : r + 1] + d

    assert (out_fused - out_ref).abs().max().item() < 1e-5

    keep_t = torch.tensor([1, 3, 4], dtype=torch.long)
    ctx.compact(keep_t)
    out_fused_c = ctx.apply(x.index_select(0, keep_t), 14, "resid")
    assert (out_fused_c - out_ref.index_select(0, keep_t)).abs().max().item() < 1e-5


def test_positive_qr_norm_cap():
    torch.manual_seed(1)
    V = torch.randn(64, 4)
    pb = build_part_basis(V, 3)
    x = torch.randn(2, 3, 64)
    delta = compute_edit_delta(x, pb, 3, add=True, remove=True, rule="positive_qr", norm_cap=0.25)
    assert (delta.norm(dim=-1) <= 0.25 * x.norm(dim=-1) + 1e-5).all()
