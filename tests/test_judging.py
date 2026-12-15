"""Regression: clean draws may disagree even when their prompt is identical."""

import io
import json
import runpy
import urllib.request
import sys
from pathlib import Path

import pytest

from causal_concept_swap.items import expand_pairs

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_clean_draws_through_judges_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = Path("outputs")
    out.mkdir()
    replies = [f"<think>{i}</think>{word}" for i, word in enumerate(["janitor", "volunteer", "volunteer"])]
    clean = {"reply": replies[0], "samples": [{"reply": r} for r in replies]}
    manifest = json.loads((SCRIPTS.parent / "data/selectivity_pairs.json").read_text())
    pair = manifest["pairs"][0]
    pair["pair"] = "p"
    Path("pairs.json").write_text(json.dumps({"pairs": [pair], "tools": []}))
    item = expand_pairs(Path("pairs.json"))[0][0]
    item.update(clean={"on": clean}, edits={})
    plan = {"prompts": {"on": ["p.a"]}, "lenses": [], "n_samples": 3}
    curve = out / "curve.json"
    curve.write_text(json.dumps({"items": {"p.a": item}, "config": {"plan": plan}}))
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
    pair["a"]["user"] += " Changed prompt."
    Path("changed.json").write_text(json.dumps({"pairs": [pair], "tools": []}))
    sys.argv[3] = "changed.json"
    with pytest.raises(ValueError, match="disagree on user"):
        report()
    sys.argv[3] = "pairs.json"
    curve.with_suffix(".jev.json").write_text("{}")
    with pytest.raises(ValueError, match="Missing coherence"):
        report()
    curve.with_suffix(".labels.json").write_text("{}")
    with pytest.raises(KeyError, match="clean"):
        report()


def test_choice_cache_preserves_option_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    judge = runpy.run_path(str(SCRIPTS / "02_label_jev.py"))
    judge["CACHE"].mkdir(parents=True)
    seen = []

    def respond(request, timeout):
        criteria = json.loads(request.data)["questions"]["answer"]["criteria"]
        seen.append(list(criteria))
        return io.BytesIO(json.dumps({"first": next(iter(criteria))}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    item = expand_pairs(SCRIPTS.parent / "data/holdout_pairs.json")[0][0]
    options = list(item["options"])
    for order in (0, 1, 0, 1):
        result = judge["call"]({"questions": judge["questions"](item, order)})
        assert result["first"] == options[-1 if order else 0]
    assert seen == [options, options[::-1]]
