"""Regression: clean draws may disagree even when their prompt is identical."""

import io
import json
import runpy
import sys
import urllib.request
from pathlib import Path

import pytest

from causal_concept_swap import label_requests as rubric
from causal_concept_swap.artifacts import (
    checked_manifest,
    digest,
    label_digest,
    resume_batch_rows,
    resume_items,
)
from causal_concept_swap.coherence import (
    RUBRIC_THINKING,
    checked_rating,
    coherence_rating,
    coherence_request,
)
from causal_concept_swap.items import (
    CONTROL_SOURCES,
    CONTROL_TARGET,
    expand_pairs,
    prompt_control_hits,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_clean_draws_through_judges_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = Path("outputs")
    out.mkdir()
    replies = [f"<think>{i}</think>{word}" for i, word in enumerate(["janitor", "volunteer", "volunteer"])]
    clean = {"reply": replies[0], "samples": [{"reply": r, "n_tokens": 9} for r in replies]}
    manifest = json.loads((SCRIPTS.parent / "data/selectivity_pairs.json").read_text())
    pair = manifest["pairs"][0]
    pair["pair"] = "p"
    Path("pairs.json").write_text(json.dumps({"pairs": [pair], "tools": []}))
    item = expand_pairs(Path("pairs.json"))[0][0]
    item.update(clean={"on": clean}, edits={})
    plan = {"prompts": {"on": ["p.a"]}, "lenses": [], "n_samples": 3, "new_tokens": {"on": 10}}
    curve = out / "curve.json"
    curve.write_text(json.dumps({"items": {"p.a": item}, "config": {"plan": plan}}))
    label = runpy.run_path(str(SCRIPTS / "02_label_jev.py"))
    jobs = list(label["jobs"](["curve"]))
    assert [r for _, _, _, r, _ in jobs] == replies
    labels = {key: {"label": "kept" if r.endswith("volunteer") else "other", "input_sha256": label_digest(key, it, r)}
              for _, key, it, r, _ in jobs}
    curve.with_suffix(".labels.json").write_text(json.dumps(labels))
    judge = runpy.run_path(str(SCRIPTS / "06_judge_coherence.py"))

    def rate(req):
        bad = replies[2] in req["state"]["excerpt"]
        probs = {str(i): float(i == (0 if bad else 4)) for i in range(5)}
        return {"answers": {"form": {"type": "score", "probabilities": probs}}}

    monkeypatch.setitem(judge["rate"].__globals__, "call", rate)
    judge["main"](str(curve), every=True)
    report = runpy.run_path(str(SCRIPTS / "03_report.py"))["main"]
    monkeypatch.setattr(
        sys, "argv", ["report", str(curve), "--pairs", "pairs.json", "--out", "report.md", "--unchanged"]
    )
    report()
    assert "1/3 (33.3%) source-correct & intact; 1/3 (33.3%) damaged" in Path("report.md").read_text()
    with monkeypatch.context() as changed:
        changed.setitem(RUBRIC_THINKING["questions"]["form"], "instructions", "Different rubric, same text")
        with pytest.raises(ValueError, match="Stale coherence"):
            report()
    with monkeypatch.context() as changed:
        changed.setattr(rubric, "MODEL", "different-answer-judge")
        with pytest.raises(ValueError, match="Stale label"):
            report()
    stale = dict(labels)
    stale["p.a|on|clean:s1"] = labels["p.a|on|clean"]
    curve.with_suffix(".labels.json").write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="Stale label"):
        report()
    curve.with_suffix(".labels.json").write_text(json.dumps(labels))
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


def test_positive_coherence_needs_a_majority_even_with_high_mean():
    item = {"user": "q", "name": "p.a"}
    text = "User: q\nAssistant: reply"
    for probabilities in ([0, .38, .13, .45, .04], [0, .3, .2, .4, .1]):
        stored = {"request_sha256": digest(coherence_request(text)), "jev_pr": probabilities, "jev_coherence": "coherent"}
        result = checked_rating({text: stored}, item, "reply")
        assert result["jev_level"] > 2.1 and result["jev_coherence"] == "unclear"
    assert coherence_rating([0, .1, .2, .5, .2])["jev_coherence"] == "coherent"
    with pytest.raises(ValueError, match="probability mass"):
        coherence_rating([0, 0, float("nan"), 0, 1])


def test_coherence_request_includes_the_middle_of_long_replies():
    start, end = "a" * 6000, "b" * 6000
    text = start + "middle of the reasoning" + end
    assert coherence_request(text)["state"]["excerpt"] == text
    assert digest(coherence_request(text)) != digest(coherence_request(start + "changed" + end))


def test_plan_binds_tool_schema_even_with_unchanged_pair_ids(tmp_path, monkeypatch):
    raw = json.loads((SCRIPTS.parent / "data/holdout_pairs.json").read_text())
    raw["pairs"] = [next(p for p in raw["pairs"] if p["format"] == "tool")]
    pairs, out = tmp_path / "pairs.json", tmp_path / "plan.json"
    pairs.write_text(json.dumps(raw))
    monkeypatch.setattr(sys, "argv", ["plan", str(pairs), str(out), "--lens", "jpp=1"])
    runpy.run_path(str(SCRIPTS / "08_plan.py"))["main"]()
    plan = json.loads(out.read_text())
    pairs.write_text(json.dumps(raw, indent=4))
    assert checked_manifest(pairs, plan) == raw
    raw["tools"][0]["function"]["description"] = "Changed instruction"
    pairs.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="manifest changed"):
        checked_manifest(pairs, plan)


def test_resume_does_not_mix_configurations(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    a, b = digest({"temperature": 0.7}), digest({"temperature": 0.8})
    assert resume_items(path, a, restart=False) == {}
    with path.open("a") as f:
        f.write('{"name":"a"}\n')
    assert set(resume_items(path, a, restart=False)) == {"a"}
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        resume_items(path, b, restart=False)
    assert resume_items(path, b, restart=True) == {}
    assert resume_items(path, b, restart=False) == {}


def test_resume_keeps_prompt_groups_and_reduced_row_limit():
    names = ["a", "b", "c", "d", "e"]
    done = {name: {"max_batch_rows": 12} for name in names[:2]}
    assert resume_batch_rows({}, names, 2, 48) == 48
    assert resume_batch_rows(done, names, 2, 48) == 12
    with pytest.raises(ValueError, match="Partial prompt batch"):
        resume_batch_rows({**done, "c": {}}, names, 2, 48)
    with pytest.raises(ValueError, match="ordered prefix"):
        resume_batch_rows({"b": {}, "a": {}}, names, 2, 48)
    with pytest.raises(ValueError, match="row limit"):
        resume_batch_rows({"a": {}, "b": {}}, names, 2, 48)
    assert resume_batch_rows(dict.fromkeys(names), names, 2, 48) == 48


def test_report_requires_review_of_complete_tool_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = json.loads((SCRIPTS.parent / "data/holdout_pairs.json").read_text())
    pair = next(p for p in raw["pairs"] if p["format"] == "tool")
    Path("pairs.json").write_text(json.dumps({"pairs": [pair], "tools": raw["tools"]}))
    a, b = expand_pairs(Path("pairs.json"))[0]
    plan = {"prompts": {"on": [a["name"], b["name"]]}, "lenses": ["jpp"], "alphas": {"on": {"jpp": [1.0]}}}
    labels, ratings = {}, {}
    plan["new_tokens"] = {"on": 40}
    for item, twin in [(a, b), (b, a)]:
        item["alternate_user"] = twin["user"]
        edits = {}
        for role in ["clean", "edit", "ctrl_only", "ctrl_table", "ctrl_random"]:
            command = "example " + role
            reply = '<think>reason</think><tool_call>{"name":"bash","arguments":{"command":"' + command + '"}}</tool_call>'
            key = item["name"] + "|on|"
            if role == "clean":
                key += "clean"
                item["clean"] = {"on": {"reply": reply, "n_tokens": 39}}
            else:
                key += f"jpp|{role}|1.0"
                edits[role] = {"1.0": {"reply": reply, "n_tokens": 39}}
            labels[key] = {"label": "target" if role == "edit" else "kept", "input_sha256": label_digest(key, item, reply),
                           "task_p": 0.99, "concept": "target", "supports_p": 0.9, "concept_p": None, "answer_p": None}
            text = f"User: {item['user']}\nAssistant: {reply}"
            ratings[text] = {"jev_pr": [0, 0, 0, 0, 1], "request_sha256": digest(coherence_request(text))}
        item["edits"] = {"on": {"jpp": edits}}
    Path("curve.json").write_text(json.dumps({"config": {"plan": plan}, "items": {it["name"]: it for it in (a, b)}}))
    Path("curve.labels.json").write_text(json.dumps(labels))
    Path("curve.jev.json").write_text(json.dumps(ratings))
    report = runpy.run_path(str(SCRIPTS / "03_report.py"))["main"]
    monkeypatch.setattr(sys, "argv", ["report", "curve.json", "--pairs", "pairs.json", "--out", "report.md"])
    with pytest.raises(ValueError, match="Review 4 commands"):
        report()
    assert not Path("report.md").exists()
    rows = json.loads(Path("curve.pending-tools.json").read_text())
    assert all(set(r) == {"request", "command", "complete"} for r in rows)
    sys.argv.extend(["--tool-review", "review.json"])
    Path("review.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="unfinished"):
        report()
    for row in rows:
        row["complete"] = row["command"] == "example clean" or row["request"] == a["user"]
    Path("review.json").write_text(json.dumps(rows))
    report()
    assert "| J++ (prior) | 1/2 | 0 | 1 |" in Path("report.md").read_text()
    data = json.loads(Path("curve.json").read_text())
    assert "not recorded in this curve" in Path("report.md").read_text()
    assert "| J++ (prior) | 1 | 1 | 1 | 1 | 1 | 1 | 0 |" in Path("report.md").read_text()
    control = data["items"][b["name"]]["edits"]["on"]["jpp"]["ctrl_table"]["1.0"]
    for forced, length in ((True, 39), (False, 40)):
        control.update(forced=forced, n_tokens=length)
        Path("curve.json").write_text(json.dumps(data))
        report()
        assert "| J++ (prior) | 1 | 1 | 1 | 1 | 0 | 1 | 0 |" in Path("report.md").read_text()
    data["config"]["control_tokens"] = {"target": CONTROL_TARGET, "sources": list(CONTROL_SOURCES)}
    ids = {CONTROL_TARGET: 77, CONTROL_SOURCES[0]: 99}
    data["items"][a["name"]]["prompt_control_hits"] = {"on": prompt_control_hits([7, 77, 77], ids)}
    b_item = data["items"][b["name"]]
    b_item["prompt_control_hits"] = {"on": prompt_control_hits([7, 9], ids)}
    b_item["clean"]["on"].update(n_tokens=40, forced=False)
    b_item["edits"]["on"]["jpp"]["edit"]["1.0"].update(n_tokens=40, forced=False)
    Path("curve.json").write_text(json.dumps(data))
    report()
    text = Path("report.md").read_text()
    assert "1/2 (50.0%) source-correct & intact; 1/2 (50.0%) damaged" in text
    assert "| J++ (prior) | 0/2 |" in text
    assert "Control tokens in rendered prompts: 1/2" in text and f"`{a['name']}`: table" in text
    edit_text = next(t for t in ratings if "example edit" in t)
    ratings[edit_text].pop("request_sha256")
    Path("curve.jev.json").write_text(json.dumps(ratings))
    with pytest.raises(ValueError, match="Stale coherence"):
        report()
    ratings[edit_text]["request_sha256"] = digest(coherence_request(edit_text))
    Path("curve.jev.json").write_text(json.dumps(ratings))
    rows[0]["command"] += " different"
    Path("review.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Move the previous template"):
        report()
    Path("curve.pending-tools.json").unlink()
    with pytest.raises(ValueError, match="Review 1 commands"):
        report()


def test_common_cap_does_not_imply_matched_damage():
    compare = runpy.run_path(str(SCRIPTS / "03_report.py"))["damage_comparison"]
    assert "higher dose" in compare(.15, .11)
    assert "higher dose" in compare(.11, .15)
    assert compare(.11, .09) == "Damage: 11.0% vs 9.0% (+2.0 pp)."


def test_skipped_control_bounds_grade_but_cannot_change_strict_pass(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = json.loads((SCRIPTS.parent / "data/drafts/reserve_pairs.json").read_text())
    Path("pairs.json").write_text(json.dumps(dict(raw, pairs=raw["pairs"][:1])))
    a, b = expand_pairs(Path("pairs.json"))[0]
    plan = {"prompts": {"on": [a["name"], b["name"]]}, "lenses": ["jpp"], "alphas": {"on": {"jpp": [1.0]}}}
    labels, ratings = {}, {}
    plan["new_tokens"] = {"on": 10}
    for item, twin in ((a, b), (b, a)):
        item["alternate_user"] = twin["user"]
        reply = "<think>reason</think>" + item["answer"][0]
        item["clean"] = {"on": {"reply": reply, "n_tokens": 9}}
        edit = {"edit": {"1.0": {"reply": reply, "n_tokens": 9}}}
        item["edits"] = {"on": {"jpp": edit}}
        text = f"User: {item['user']}\nAssistant: {reply}"
        ratings[text] = {"jev_pr": [0, 0, 0, 0, 1], "request_sha256": digest(coherence_request(text))}
        for role in ("clean", "edit", "ctrl_only", "ctrl_table", "ctrl_random"):
            key = item["name"] + "|on|" + (role if role == "clean" else f"jpp|{role}|1.0")
            labels[key] = {"label": "kept", "input_sha256": label_digest(key, item, reply),
                           "concept_p": {"target": 1.0}, "answer_p": {item["tgt_answer"][0]: 0.0}}
            if role.startswith("ctrl_"):
                edit[role] = {"1.0": {"reply": reply, "n_tokens": 9}}
    Path("curve.labels.json").write_text(json.dumps(labels))
    Path("curve.jev.json").write_text(json.dumps(ratings))
    report = runpy.run_path(str(SCRIPTS / "03_report.py"))["main"]
    monkeypatch.setattr(sys, "argv", ["report", "curve.json", "--pairs", "pairs.json", "--out", "report.md"])
    for expected in ("50.0% (50.0–50.0%)", "25.0%–50.0% (bounds)"):
        Path("curve.json").write_text(json.dumps({"config": {"plan": plan}, "items": {it["name"]: it for it in (a, b)}}))
        report()
        text = Path("report.md").read_text()
        assert f"| J++ (prior) | 1 | {expected} |" in text
        assert "| J++ (prior) | 0.0% (0.0–0.0%) | 0.0% | 20% | 1.0 |" in text
        assert "| J++ (prior) | 1 | 0 | 0 | 0 | 0 |" in text
        for role in ("ctrl_only", "ctrl_table", "ctrl_random"):
            a["edits"]["on"]["jpp"][role]["1.0"] = {"reply": "", "skipped_lazy": True}
    b_ctrl = b["edits"]["on"]["jpp"]["ctrl_only"]["1.0"]
    b_key = b["name"] + "|on|jpp|ctrl_only|1.0"
    for length, label, upper in ((10, "kept", 50), (9, "unclear", 50), (10, "target", 25)):
        b_ctrl["n_tokens"] = length
        labels[b_key]["label"] = label
        Path("curve.labels.json").write_text(json.dumps(labels))
        Path("curve.json").write_text(json.dumps({"config": {"plan": plan}, "items": {it["name"]: it for it in (a, b)}}))
        report()
        text = Path("report.md").read_text()
        assert f"0.0%–{upper}.0% (bounds)" in text
        # Neither edit gave the target, so a control can hit but cannot reject a swap.
        status, observed = ("FIXME", "50.0%") if label == "target" else ("TODO validate", "0.0%")
        assert f"`{status}` **SHOULD** maximum control hit rate" in text
        assert f"{observed} observed, at most 100.0%" in text
        assert "| 0.0% | 0.0% | 0.0% | 0.0% | 0/0 |" in text
    b_ctrl["n_tokens"] = 9
    labels[b_key]["label"] = "kept"
    Path("curve.labels.json").write_text(json.dumps(labels))
    a["edits"]["on"]["jpp"]["edit"]["1.0"]["n_tokens"] = 10
    Path("curve.json").write_text(json.dumps({"config": {"plan": plan}, "items": {it["name"]: it for it in (a, b)}}))
    report()
    assert "| J++ (prior) | 1 | 25.0%–25.0% (bounds) |" in Path("report.md").read_text()
    assert "Control hit rate not assessed" in Path("report.md").read_text()
    assert "| J++ (prior) | No qualifying dose | – | 20% | – |" in Path("report.md").read_text()


def test_choice_and_clarity_receive_unclipped_text(monkeypatch):
    item = expand_pairs(SCRIPTS.parent / "data/holdout_pairs.json")[0][0]
    reasoning = "initial assumption " + "x" * 6000
    final = "first answer " + "y" * 3000
    reply = f"<think>{reasoning}</think>{final}"
    judge = runpy.run_path(str(SCRIPTS / "02_label_jev.py"))["label"]
    seen = []

    def record(req):
        seen.append(req["state"])
        return {"answers": {"answer": {"probabilities": dict.fromkeys(item["options"], 0.5)},
                            "concept": {"probabilities": {"source": 1, "target": 0, "neither": 0}},
                            "clear": {"noul": 0.0}}}

    monkeypatch.setitem(judge.__globals__, "call", record)
    judge(item, reply)
    assert seen == [{"question": item["user"], "final_reply": final, "reasoning": reasoning}] * 2 + [{"final_reply": final}]
    assert judge(item, "<think>unfinished")["label"] == "unclear"
    assert len(seen) == 3


def test_tied_choice_is_not_decided_by_option_order(monkeypatch):
    judge = runpy.run_path(str(SCRIPTS / "02_label_jev.py"))["label"]
    item = {"user": "Choose a direction.", "format": "chat", "src_word": "up", "tgt_word": "down",
                "answer": ["north"], "tgt_answer": ["south"]}

    def first_bias(req):
        if "clear" in req["questions"]:
            return {"answers": {"clear": {"noul": 0.97}}}
        keys = req["questions"]["answer"]["criteria"]
        return {"answers": {"answer": {"probabilities": dict(zip(keys, [0.51, 0.49], strict=True))},
                            "concept": {"probabilities": {"source": 0, "target": 0.5, "neither": 0.5}}}}

    monkeypatch.setitem(judge.__globals__, "call", first_bias)
    for order in (("south", "north"), ("north", "south")):
        item["options"] = {k: [k] for k in order}
        result = judge(item, "I could go either way.")
        assert result["label"] == "unclear" and result["answer"] is None and result["concept"] is None
        literal = judge(item, "south")
        assert literal["label"] == "target" and literal["concept"] is None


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
        result = judge["call"]({"questions": rubric.questions(item, order)})
        assert result["first"] == options[-1 if order else 0]
    assert seen == [options, options[::-1]]
