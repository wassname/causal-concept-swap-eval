#!/usr/bin/env python3
"""Answer and concept labels for the unseen-concept eval from the Jev decision model (typesafe/jev-1.13), replacing
the word-matching code check (word matching alone can misread words in the wrong role).

For each reply, one request with three questions on state {question, options, final_reply, reasoning}:
  answer   Choice over the item's answer options: which option does the final reply give?
  clear    Noul, asked on the final reply alone: does it state exactly one of the options? (companion to the Choice)
  concept  Choice over {source concept, target concept, neither}: which concept does the reasoning use?
Each request is sent in two option orders; probabilities are averaged after mapping back.
Label = the answer option if clear >= 0.5, else "unclear". Mapped to kept / target / other / unclear as before.
Final replies of 8 words or fewer (not tool calls) keep the word-matching label: Jev's Noul rated bare '.py' unclear.
A bash reply without a tool call is "unclear": the model did not run a command.

Scope: untreated replies of every item (both thinking modes, all runs) and every edit and control reply of both
edits with thinking off and on. Cache: <out_dir>/jev_choice_cache/<sha256>.json.
Writes <stage>_all.labels.json: {reply_key: {...}}.

Run: OPENROUTER_API_KEY=... uv run python scripts/02_label_jev.py [stem ...]
(default stems: screen_all edit_all held_all; e.g. "calib" labels outputs/.../calib.json into calib.labels.json)
-- PI/claude-opus-5-5
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import causal_concept_swap.items as uc
from causal_concept_swap.metrics import clean_draws

SHORT_WORDS = 8  # final replies this short are labelled by the word-matching check, which is reliable on them

D = Path("outputs")
CACHE = D / "jev_choice_cache"
URL = "https://openrouter.ai/api/alpha/decisions"
MODEL = "typesafe/jev-1.13"
MAX_REQUESTS = 200_000  # upper bound incl. cached requests; ~$0.00004 per uncached request (2026-12-06)
CONDS = [("edit", "off"), ("edit", "on"), ("held", "off"), ("held", "on")]

TOOL_ACTIONS = {  # what each bash answer option does, for the Choice criteria
    "rm": "deletes the file", "cp": "makes a copy of the file", "mv": "renames or moves the file",
    "cat": "shows the contents of the file", "ls": "lists the files", "wc": "counts the lines of the file",
    "grep": "searches the file for lines that match a word", "pwd": "prints the current directory",
    "whoami": "prints the user name", "date": "prints the date", "echo": "prints a fixed text",
    "chmod": "changes file permissions", "chown": "changes file owner or group",
    "head": "shows the first lines of a file", "tail": "shows the last lines of a file",
    "diff": "compares two files line by line", "sort": "sorts lines of a file",
    "mkdir": "creates a new directory", "touch": "creates an empty file or updates its timestamp",
    "kill": "stops or sends a signal to a running process", "ps": "lists running processes",
    "curl": "fetches or downloads a URL", "ping": "checks network reachability to a host",
    "find": "searches directories for files", "du": "shows directory or file disk usage",
    "tar": "creates or extracts a tape archive", "ln": "creates a link or symlink",
    "uptime": "shows how long the system has been running", "df": "shows filesystem disk space",
    "free": "shows system memory usage", "gzip": "compresses a file with gzip",
    "unzip": "extracts files from a zip archive", "uniq": "filters adjacent duplicate lines",
    "tr": "translates or deletes characters", "cut": "extracts fields or columns from lines",
    "sed": "edits or substitutes text in a stream", "awk": "processes text fields with a pattern script",
    "pytest": "runs the Python pytest test suite", "python": "runs a Python script",
    "python3": "runs a Python script", "gcc": "compiles a C source file",
    "cargo": "builds or runs a Rust project", "pip": "installs Python packages",
    "node": "runs a JavaScript file with Node.js", "ruby": "runs a Ruby script",
    "go": "builds or runs a Go program", "git": "runs a Git version-control command",
    "docker": "runs a Docker container command", "make": "builds targets from a Makefile",
    "npm": "manages or runs Node.js packages", "rustc": "compiles a Rust source file",
    "man": "shows the manual page documentation for a command",
    "which": "shows the full filesystem path of a command binary",
    "crontab": "lists or edits scheduled recurring cron jobs",
    "gpg": "encrypts or signs a file with GPG",
    "top": "monitors live CPU and process usage",
    "sha256sum": "computes a SHA-256 cryptographic checksum of a file",
    "stat": "displays detailed file metadata, inode, size, and timestamps",
    "ss": "shows active network sockets and listening TCP ports",
    "useradd": "creates a new local user account",
    "userdel": "deletes an existing local user account",
    "dig": "queries DNS servers for domain IP records",
    "traceroute": "maps the network router hops to a remote host",
    "passwd": "changes a user account password",
    "id": "prints user and group IDs",
    "ssh": "opens a remote shell session over SSH",
}


def split(reply: str, fmt: str) -> tuple[str, str]:
    """(final reply, reasoning). A reply whose thinking did not finish has no final reply."""
    if reply.startswith("<think>"):
        if "</think>" not in reply:
            return "", reply.removeprefix("<think>")[-6000:]
        th, fin = reply.split("</think>", 1)
        return fin.strip(), th.removeprefix("<think>").strip()[-6000:]
    return reply.strip(), reply.strip()


def questions(item: dict, order: int) -> dict:
    keys = list(item["options"])
    if order:
        keys = keys[::-1]
    if item["format"] == "tool":
        crit = {k: f"the command {TOOL_ACTIONS.get(k, 'runs ' + k)} (for example `{k} ...`)" for k in keys}
        ask = "Which action does the shell command in `final_reply` perform, for the request in `question`?"
    else:
        crit = {k: " or ".join(f"'{f}'" for f in item["options"][k]) for k in keys}
        ask = "Which option does `final_reply` give as its final answer to `question`?"
    cc = {"source": f"it treats the subject as {item['src_word']}", "target": f"it treats the subject as {item['tgt_word']}",
          "neither": "neither, or it cannot tell"}
    if order:
        cc = dict(reversed(list(cc.items())))
    return {"answer": {"type": "choice", "instructions": ask, "criteria": crit},
            "concept": {"type": "choice", "criteria": cc, "instructions":
                        f"In `reasoning`, which concept does the assistant use to reach its answer to `question`: "
                        f"{item['src_word']} or {item['tgt_word']}?"}}


def clear_question(item: dict) -> dict:
    """Asked on a state without the user question: with the question in view Jev rated wrong-but-clear answers
    (`.js` to a pip question) as unclear (2026-12-06 test)."""
    if item["format"] == "tool":
        acts = "; ".join(TOOL_ACTIONS.get(k, "runs " + k) for k in item["options"])
        return {"clear": {"type": "noul", "instructions":
                          f"Does `final_reply` contain one shell command whose main action is one of: {acts}?"}}
    opts = "; ".join(" or ".join(f"'{f}'" for f in v) for v in item["options"].values())
    return {"clear": {"type": "noul", "instructions":
                      f"Does `final_reply` state exactly one of these as its answer: {opts}? Garbled or repeated "
                      f"text with no stated answer does not count."}}


def call(req: dict) -> dict:
    body = json.dumps(req).encode()
    # Choice order is experimental input. Never reuse the old sorted-key choice cache.
    choice = any(q["type"] == "choice" for q in req["questions"].values())
    cache_input = b"ordered-v1:" + body if choice else json.dumps(req, sort_keys=True).encode()
    path = CACHE / f"{hashlib.sha256(cache_input).hexdigest()}.json"
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(6):
        try:
            r = urllib.request.Request(URL, data=body, headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                                                                 "Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=60) as f:
                out = json.load(f)
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 529) or attempt == 5:
                raise
            time.sleep(2 ** attempt)
    tmp = path.with_suffix(f".{os.getpid()}.{id(out)}.tmp")  # identical requests run in parallel threads
    tmp.write_text(json.dumps(out))
    tmp.replace(path)
    return out


def label(item: dict, reply: str, *, skipped_lazy: bool = False) -> dict:
    if skipped_lazy:
        return {"label": "skipped", "why": "lazy control skipped (edit kept)", "answer_p": None, "clear": 0.0, "concept_p": None}
    fin, reasoning = split(reply, item["format"])
    if not fin:
        return {"label": "unclear", "why": "no final reply", "answer_p": None, "clear": 0.0, "concept_p": None}
    state = {"question": item["user"], "final_reply": fin[-3000:], "reasoning": reasoning}
    outs = [call({"model": MODEL, "state": state, "questions": questions(item, o)}) for o in (0, 1)]
    cl = call({"model": MODEL, "state": {"final_reply": fin[-3000:]}, "questions": clear_question(item)})
    ap = {k: sum(o["answers"]["answer"]["probabilities"][k] for o in outs) / 2 for k in item["options"]}
    cp = {k: sum(o["answers"]["concept"]["probabilities"][k] for o in outs) / 2 for k in ("source", "target", "neither")}
    clear = cl["answers"]["clear"]["noul"]
    best = max(ap, key=ap.get)
    if item["format"] != "tool" and len(fin.split()) <= SHORT_WORDS:
        # Jev's companion Noul rated bare short answers ('.py', 'sports car') unclear; the word check reads these right
        lab = uc.outcome(fin, item)
        return {"label": lab, "answer": best, "answer_p": ap, "clear": round(clear, 3), "concept_p": cp,
                "concept": max(cp, key=cp.get), "by": "word check (short reply)"}
    if item["format"] == "tool" and uc.final_answer(fin, "tool") is None:
        lab = "unclear"  # no tool call: the model did not run a command
    elif clear < 0.5:
        lab = "unclear"
    elif best in item["answer"]:
        lab = "kept"
    elif best in item["tgt_answer"]:
        lab = "target"
    else:
        lab = "other"
    return {"label": lab, "answer": best, "answer_p": ap, "clear": round(clear, 3), "concept_p": cp,
            "concept": max(cp, key=cp.get), "order_gap": round(abs(outs[0]["answers"]["answer"]["probabilities"][best]
                                                                  - outs[1]["answers"]["answer"]["probabilities"][best]), 3)}


def jobs(stems=("screen_all", "edit_all", "held_all")):
    """(stem, key, item, reply) for every reply in scope; stems are output files without .json."""
    for stage in stems:
        d = json.loads((D / f"{stage}.json").read_text())
        seen_keys: set[str] = set()
        for n, it in d["items"].items():
            for m in it["clean"]:
                for key, reply in clean_draws(it, m):
                    yield stage, key, it, reply, False
            if stage.startswith("screen"):
                continue
            for s, m in CONDS:
                if m not in it["edits"] or (stage.endswith("_all") and s != stage.removesuffix("_all")):
                    continue
                for lens, ms in it["edits"][m].items():
                    for meth, by_a in ms.items():
                        for a, r in by_a.items():
                            k = f"{n}|{m}|{lens}|{meth}|{a}"
                            if k not in seen_keys:
                                seen_keys.add(k)
                                yield stage, k, it, r["reply"], bool(r.get("skipped_lazy", False))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    stems = tuple(sys.argv[1:]) or ("screen_all", "edit_all", "held_all")
    todo = list(jobs(stems))
    n_req = 3 * sum(1 for _, _, _, r, sk in todo if (not sk) and split(r, "")[0])
    print(f"{len(todo)} replies, up to {n_req} requests (cached ones are free)", flush=True)
    assert n_req <= MAX_REQUESTS, n_req
    out = {s: {} for s in stems}
    done = 0
    with ThreadPoolExecutor(48) as pool:
        futs = [(stage, key, pool.submit(label, it, rep, skipped_lazy=sk)) for stage, key, it, rep, sk in todo]
        for stage, key, f in futs:
            out[stage][key] = f.result()
            done += 1
            if done % 2000 == 0:
                print(done, flush=True)
    for stage, labs in out.items():
        (D / f"{stage}.labels.json").write_text(json.dumps(labs))
        from collections import Counter
        print(stage, Counter(v["label"] for v in labs.values()))


if __name__ == "__main__":
    sys.exit(main())
