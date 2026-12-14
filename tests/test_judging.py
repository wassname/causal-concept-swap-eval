"""Regression: clean draws may disagree even when their prompt is identical."""

import json
import runpy
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_clean_draws_through_judges_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = Path("outputs")
    out.mkdir()
    replies = [f"<think>{i}</think>{word}" for i, word in enumerate(["janitor", "volunteer", "volunteer"])]
    clean = {"reply": replies[0], "samples": [{"reply": r} for r in replies]}
    item = {"name": "p.a", "pair": "p", "user": "Which role?", "clean": {"on": clean}, "edits": {}}
    plan = {"prompts": {"on": ["p.a"]}, "lenses": [], "n_samples": 3}
    curve = out / "curve.json"
    curve.write_text(json.dumps({"items": {"p.a": item}, "config": {"plan": plan}}))
    Path("pairs.json").write_text(json.dumps({"pairs": [{"pair": "p", "unchanged": True}]}))
    label = runpy.run_path(str(SCRIPTS / "02_label_jev.py"))
    jobs = list(label["jobs"](["curve"]))
    assert [r for _, _, _, r, _ in jobs] == replies
    labels = {key: {"label": "kept" if r.endswith("volunteer") else "other"} for _, key, _, r, _ in jobs}
    curve.with_suffix(".labels.json").write_text(json.dumps(labels))
    judge = runpy.run_path(str(SCRIPTS / "06_judge_coherence.py"))

    def rate(req):
        bad = replies[2] in req["state"]["excerpt"]
        probs = {str(i): float(i == (0 if bad else 4)) for i in range(5)}
        return {"answers": {"form": {"type": "score", "probabilities": probs}}}

    monkeypatch.setattr(judge["jl"], "call", rate)
    judge["main"](str(curve), every=True)
    report = runpy.run_path(str(SCRIPTS / "03_report.py"))["main"]
    monkeypatch.setattr(
        sys, "argv", ["report", str(curve), "--pairs", "pairs.json", "--out", "report.md", "--unchanged"]
    )
    report()
    assert "1/3 (33.3%) source-correct & intact; 1/3 (33.3%) damaged" in Path("report.md").read_text()
    curve.with_suffix(".jev.json").write_text("{}")
    with pytest.raises(ValueError, match="Missing coherence"):
        report()
    curve.with_suffix(".labels.json").write_text("{}")
    with pytest.raises(KeyError, match="clean"):
        report()
