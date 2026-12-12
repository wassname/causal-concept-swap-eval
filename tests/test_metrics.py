"""Verify strict-pass control rejection, selectivity retention, and pair-bootstrap CI."""

from causal_concept_swap.metrics import pair_bootstrap_ci, score_draw


def test_score_draw_strict_pass_and_control_rejection():
    good = score_draw("<think>reasoning</think>\nexcuse", "target", False, ["kept", "kept", "kept"])
    assert good["pass"] and good["raw_target"] and not good["ctrl_hit"] and not good["damaged"]

    ctrl_bad = score_draw("<think>reasoning</think>\nexcuse", "target", False, ["kept", "target", "kept"])
    assert not ctrl_bad["pass"] and ctrl_bad["ctrl_hit"]

    no_think = score_draw("excuse", "target", False, ["kept", "kept", "kept"], require_think=True)
    assert not no_think["pass"] and no_think["damaged"]


def test_pair_bootstrap_ci_bounds():
    pair_of = {f"p{i}.{s}": f"p{i}" for i in range(20) for s in ("a", "b")}
    vals = {f"p{i}.{s}": [1.0 if i < 10 else 0.0] * 3 for i in range(20) for s in ("a", "b")}
    mean, lo, hi = pair_bootstrap_ci(vals, pair_of, n_boot=500, seed=0)
    assert abs(mean - 0.5) < 1e-9
    assert 0.25 <= lo <= 0.5 <= hi <= 0.75
