"""Stage 4's annotations: section labels, the sufficiency audit (S) and the answer keys (PLAN.md, "Annotations").

They are made the way Stage 3 made v2's labels (analysis/v2_labels.py): every
worksheet sits alone in its own folder outside the project, is judged by
claude-opus-5-5 in Claude Code at no API cost, and only a whole batch that
fails validation is judged again. The pilot's commands were frozen at freeze
point 1 and keep that behaviour:

  pilot-worksheets   the pilot's pool (every section on each target page and in
                     each pilot window) and its windows for S, one worksheet per batch
  pilot-merge        check every batch, then write pilot/labels.json and pilot/sufficiency.json
  pilot-keys         the key worksheets: each question's reference, built by the v3 rule
  pilot-merge-keys   check every key, then write pilot/keys.json (keys and reference lists)
  pilot-swaps        after the pilot's answers: a blind worksheet confirming each near-miss swap candidate
  pilot-merge-swaps  check it, then write pilot/checks.json (which candidates are confirmed)

The golden set's commands are planned work (PLAN.md, "Freeze points", item 1), pushed with freeze point 2's
inputs before any golden answer exists:

  golden-pool        a pool round of golden/v3.yaml's section labels: every section the current labels leave
                     unjudged in the 4.8k windows of hhr, heading+bm25 and heading+hybrid, in hhr's 2.4k and
                     9.6k windows, and in the masked and oracle windows built on those labels; one blind
                     worksheet per batch, each with its run's instruction (v2's pool judge, word for word)
  golden-merge-pool  check every returned worksheet, then write golden/v3.yaml (v2 plus every round's grades,
                     never changing one) and the pool's part of golden/v3-provenance.json. Rounds repeat on
                     the merged labels until one finds nothing new; that round is merged too, closing the pool.
  golden-sufficiency
                     S on golden/v3.yaml's final labels: every window generation sends, one per question and
                     kind of window, blind to its arm, mixed in sha256 order 8 to a worksheet; 20 are judged
                     twice, under fresh ids in other worksheets. Each run's instruction is
                     golden/prompts/v3-sufficiency.md, word for word
  golden-merge-sufficiency
                     check every returned worksheet (the pilot's S rules, and also: a "no" carries no quote, and
                     no quote runs over 300 characters), then write golden/v3-sufficiency.json (the first
                     verdict counts) and S's part of golden/v3-provenance.json, which also names the pilot's
                     windows (pilot/sufficiency.json, judged at freeze point 1) by SHA-256
  golden-keys        the key worksheets, once S is merged: each question's reference on golden/v3.yaml's final
                     labels by the pilot's rule, whole questions in id order, a worksheet closing at 60,000
                     characters of reference; with --trim QID=N, a worksheet of its own for QID at each trim from
                     1 to N. Each run's instruction is golden/prompts/v3-keys.md, word for word
  golden-merge-keys  check every returned worksheet (the pilot's key rules, and no two nuggets of a key alike), then
                     write golden/v3-keys.json (each key, its reference and what the cap removed) and the keys'
                     part of golden/v3-provenance.json
  verify             `annotate verify`: recompute every draw and check every committed annotation file against it
                     (the pool rounds, S's windows and repeats, each reference and key, each worksheet's SHA-256,
                     the provenance's SHA-256s, each recorded run, and v3.yaml, S and the keys rebuilt from those
                     runs), the pilot's against freeze point 1, and freeze point 4's files once they exist. It reads
                     no key, calls no model and writes nothing; any problem fails it, listed

Runs are recorded whole in golden/v3-provenance.json, so no run files need keeping elsewhere: each worksheet's record
there holds the run its merge took, as returned, and a golden batch judged again is logged with its first run.

    cd "Stage 4" && ../.venv/bin/python analysis/v3_annotations.py pilot-worksheets --out <folder outside the project>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Collection, Iterable, Mapping, NamedTuple, Sequence

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raglab import params  # noqa: E402
from raglab.annotations4 import (  # noqa: E402
    CHAIN_WINDOWS, MASKED, S_CONDITIONS, S_VERDICTS, AnnotationFileError, cite_grades, load_checks, load_cited,
    load_keys, load_rekeys, load_sufficiency,
)
from raglab.blocks import window_documents  # noqa: E402
from raglab.corpus import CorpusLock, Document, default_corpus_dir, default_lock_path, load_corpus  # noqa: E402
from raglab.evaluate import _rounded  # noqa: E402
from raglab.golden import (  # noqa: E402
    GRADES, GoldenError, GoldenSet, Question, _StrictLoader, check_against_corpus, dump_golden, load_golden,
    merge_judgments, questions_fingerprint, strict_json,
)
from raglab.judge import quote_holds  # noqa: E402
from raglab.sections import SectionIndex  # noqa: E402
from raglab.windows import CONDITIONS, Windows  # noqa: E402

STAGE = Path(__file__).resolve().parents[1]
PILOT = STAGE / "pilot"
PROMPTS = STAGE.parent / "golden" / "prompts"
JUDGE_MODEL = "claude-opus-5-5"
POOL_BATCH_ITEMS = 60       # a pool batch closes once it holds at least this many items (v2's rule)
WINDOW_BATCH = 8            # windows per S worksheet: a baseline window runs to about 8,500 characters
PILOT_WINDOWS = ("hhr-4.8k-med", "hhr-9.6k-med", "base-4.8k-med")


class AnnotationError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(kind: str, *parts: str) -> str:
    return hashlib.sha256(":".join((kind,) + parts).encode("utf-8")).hexdigest()


def context():
    lock = CorpusLock.load(default_lock_path())
    docs = list(load_corpus(default_corpus_dir(lock.ref), lock=lock).documents)
    return lock, docs, {d.doc_id: d for d in docs}, SectionIndex(docs)


def section_text(by_id, index, location: str) -> str:
    ref = index.get(location)
    if ref is None:
        raise AnnotationError(f"no section {location}")
    return by_id[ref.doc_id].text[ref.start:ref.end]


def outside_project(out: Path) -> Path:
    out = out.resolve()
    project = STAGE.parent.resolve()
    if out == project or project in out.parents:
        raise AnnotationError(f"worksheets go outside the project, not in {out}")
    return out


def load_pilot() -> dict:
    data = yaml.safe_load((PILOT / "questions.yaml").read_text(encoding="utf-8"))
    qs = data["questions"]
    if len(qs) != params.PILOT["questions"] or len({q["id"] for q in qs}) != len(qs):
        raise AnnotationError(f"the pilot needs {params.PILOT['questions']} distinct questions")
    return data


def pilot_windows(qs, docs, index) -> dict[tuple[str, str], list]:
    """Every pilot window that S judges and that the pool covers, keyed by (question id, condition)."""
    w = Windows(docs, index)
    return {(q["id"], c): w.window(CONDITIONS[c], q["question"]) for q in qs for c in PILOT_WINDOWS}


def refuse_if_frozen(phase: str, *rels: str) -> None:
    """A merge never rewrites a file once the phase it decides has been authorized: from then on the file is
    frozen (PLAN.md, "Freeze points": freeze point 1 is the commit the pilot's first authorization is given at).
    Before that, a pushed file is a draft and may be merged again. Authorization records are append-only, so
    this never reopens."""
    from raglab import cli4
    from raglab.authorize import _load

    given = [r for r in _load(cli4.api_dir() / "authorization.json") if r["phase"] == phase]
    if given:
        raise AnnotationError(f"{', '.join(rels)} is frozen: phase {phase!r} was authorized at commit "
                              f"{given[0]['commit'][:8]}. A change now is a deviation, logged in the README first")


def write_worksheet(folder: Path, entries: list) -> dict:
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "worksheet.json"
    path.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return {"label": folder.name, "path": str(path), "sha256": sha256_of(path), "entries": len(entries)}


def cmd_pilot_worksheets(out: Path) -> None:
    out = outside_project(out)
    data = load_pilot()
    qs = data["questions"]
    _, docs, by_id, index = context()
    windows = pilot_windows(qs, docs, index)
    pool, manifest = {}, {"pool": [], "sufficiency": []}
    for q in qs:
        cands = set()
        if q.get("target"):
            page = q["target"].split("#", 1)[0]
            cands |= {r.location for r in index if r.doc_id == page}
        for c in PILOT_WINDOWS:
            cands |= {ref.location for span in windows[(q["id"], c)] for ref, _ in index.retrieved_by(*span)}
        cands.discard(q.get("target"))
        pool[q["id"]] = sorted(cands)
    # Pool batches: whole questions in id order, closing at POOL_BATCH_ITEMS or more items.
    batch, size, k = [], 0, 0
    for q in sorted(qs, key=lambda q: q["id"]):
        answers = {q["target"]: section_text(by_id, index, q["target"])} if q.get("target") else {}
        batch.append({"id": q["id"], "question": q["question"], "answers": answers,
                      "candidates": [{"location": loc, "heading_path": " > ".join(index.get(loc).heading_path),
                                      "text": section_text(by_id, index, loc)} for loc in pool[q["id"]]]})
        size += len(pool[q["id"]])
        if size >= POOL_BATCH_ITEMS:
            k += 1
            manifest["pool"].append(write_worksheet(out / f"pool-{k:02d}", batch) | {"questions": [e["id"] for e in batch]})
            batch, size = [], 0
    if batch:
        k += 1
        manifest["pool"].append(write_worksheet(out / f"pool-{k:02d}", batch) | {"questions": [e["id"] for e in batch]})
    # S batches: windows from every condition mixed, in sha256 order.
    items = []
    for (qid, cond), spans in windows.items():
        q = next(x for x in qs if x["id"] == qid)
        wdocs = window_documents(spans, by_id, index)
        items.append({"id": f"{qid}|{rank('s', qid, cond)[:8]}", "question": q["question"],
                      "documents": [{"title": d.title, "text": "\n\n".join(b.text for b in d.blocks)} for d in wdocs],
                      "_window": cond, "_blocks": evidence_blocks(wdocs)})
    items.sort(key=lambda e: rank("s-order", e["id"]))
    key_of = {e["id"]: e.pop("_window") for e in items}
    blocks_of = {e["id"]: e.pop("_blocks") for e in items}  # kept beside the worksheets, never shown to the judge
    for k, start in enumerate(range(0, len(items), WINDOW_BATCH), 1):
        chunk = items[start:start + WINDOW_BATCH]
        manifest["sufficiency"].append(write_worksheet(out / f"sufficiency-{k:02d}", chunk)
                                       | {"items": [e["id"] for e in chunk]})
    manifest["window_of"] = key_of  # the id -> condition map stays with the worksheets, never shown to a judge
    manifest["blocks_of"] = blocks_of  # what an S quote may come from: one block, never a heading line
    manifest["pool_items"] = {qid: locs for qid, locs in pool.items()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    n_pool = sum(len(v) for v in pool.values())
    print(f"{len(manifest['pool'])} pool worksheets ({n_pool} sections) and {len(manifest['sufficiency'])} S "
          f"worksheets ({len(items)} windows) in {out}")


def check_pool_batch(expected: set[tuple[str, str]], graded: list[dict]) -> list[str]:
    seen, problems = set(), []
    for g in graded:
        key = (g.get("question"), g.get("location"))
        if key not in expected:
            problems.append(f"unexpected item {key}")
        elif key in seen:
            problems.append(f"graded twice: {key}")
        elif g.get("grade") not in (0, 1, 2) or isinstance(g.get("grade"), bool):
            problems.append(f"bad grade for {key}: {g.get('grade')!r}")
        seen.add(key)
    return problems + [f"missing {key}" for key in sorted(expected - seen)]


def evidence_blocks(wdocs) -> list[str]:
    """The texts an S quote may come from (PLAN.md, "S"): each block of each document on its own, leaving out
    heading lines, so neither a title nor a heading can count as evidence."""
    return [b.text for d in wdocs for b in d.blocks if b.section is not None]


def check_s_batch(expected: list[str], answers: list[dict], blocks_of: dict[str, list[str]]) -> list[str]:
    seen, problems = set(), []
    for a in answers:
        i = a.get("id")
        if i not in expected:
            problems.append(f"unexpected item {i}")
        elif i in seen:
            problems.append(f"judged twice: {i}")
        elif a.get("answers") not in ("yes", "partly", "no"):
            problems.append(f"bad verdict for {i}: {a.get('answers')!r}")
        elif a["answers"] != "no" and not any(quote_holds(a.get("quote", ""), b) for b in blocks_of[i]):
            problems.append(f"{i}: the quote isn't inside one block of the window (heading lines don't count)")
        seen.add(i)
    return problems + [f"missing {i}" for i in expected if i not in seen]


def cmd_pilot_merge(manifest_path: Path, pool_path: Path, s_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pool_grades = json.loads(pool_path.read_text(encoding="utf-8"))   # {batch label: [grades]}
    s_grades = json.loads(s_path.read_text(encoding="utf-8"))         # {batch label: [verdicts]}
    problems = []
    labels: dict[str, dict[str, int]] = {}
    for b in manifest["pool"]:
        if sha256_of(Path(b["path"])) != b["sha256"]:
            problems.append(f"{b['label']}: the worksheet changed after it was written")
        expected = {(qid, loc) for qid in b["questions"] for loc in manifest["pool_items"][qid]}
        got = pool_grades.get(b["label"])
        bad = ["no grades returned"] if got is None else check_pool_batch(expected, got)
        problems += [f"{b['label']}: {p}" for p in bad]
        for g in got or ():
            labels.setdefault(g["question"], {})[g["location"]] = g["grade"]
    sufficiency = {}
    for b in manifest["sufficiency"]:
        if sha256_of(Path(b["path"])) != b["sha256"]:
            problems.append(f"{b['label']}: the worksheet changed after it was written")
        got = s_grades.get(b["label"])
        bad = ["no verdicts returned"] if got is None else check_s_batch(b["items"], got, manifest["blocks_of"])
        problems += [f"{b['label']}: {p}" for p in bad]
        for a in got or ():
            qid = a["id"].split("|", 1)[0]
            sufficiency.setdefault(qid, {})[manifest["window_of"][a["id"]]] = {"answers": a["answers"],
                                                                                "quote": a.get("quote", "")}
    if problems:
        raise AnnotationError("not merged; judge these batches again:\n  " + "\n  ".join(problems))
    refuse_if_frozen("pilot", "pilot/labels.json", "pilot/sufficiency.json")
    data = load_pilot()
    for q in data["questions"]:
        if q.get("target"):
            labels.setdefault(q["id"], {})[q["target"]] = 2  # the section each question was written from
    provenance = {"judge_model": JUDGE_MODEL, "prompts": {n: sha256_of(PROMPTS / n) for n in
                                                          ("v2-pool-judge.md", "v3-sufficiency.md")},
                  "worksheets": {b["label"]: b["sha256"] for b in manifest["pool"] + manifest["sufficiency"]},
                  "plan_sha256": sha256_of(STAGE / "PLAN.md")}
    (PILOT / "labels.json").write_text(json.dumps({"provenance": provenance, "labels": labels}, indent=1,
                                                  sort_keys=True) + "\n", encoding="utf-8")
    (PILOT / "sufficiency.json").write_text(json.dumps({"provenance": provenance, "windows": sufficiency}, indent=1,
                                                       sort_keys=True) + "\n", encoding="utf-8")
    print(f"pilot labels for {len(labels)} questions and S for {sum(len(v) for v in sufficiency.values())} windows")


# ---------------------------------------------------------------------------------------------------- keys


def delivered_shares(spans_by_window, answering, index) -> dict[str, tuple[int, float]]:
    """For each answering section: how many of the given windows deliver it, and the largest share of its
    text any of them holds (Stage 3's coverage_fractions)."""
    from raglab.metrics import coverage_fractions

    out: dict[str, tuple[int, float]] = {}
    for loc in answering:
        ref = index.get(loc)
        shares = [coverage_fractions(spans, [ref], index)[0] for spans in spans_by_window]
        out[loc] = (sum(1 for x in shares if x > 0), max(shares, default=0.0))
    return out


def reference_for(labels: dict[str, int], target: str | None, delivered: dict[str, tuple[int, float]], by_id,
                  index, trim: int = 0) -> tuple[list[dict], list[dict]]:
    """PLAN.md's rule. Which sections are kept, and the order they are shown in, are separate:
    - kept, in priority order while they fit under the cap: the target always; then the sections the chain's
      windows deliver, by the largest share of the section any window holds (so a section touched only by a
      3% fragment counts last), then by how many windows deliver it; then the rest, in document order;
    - shown in document order, so a section's position says nothing about whether it is the target.
    `trim` is the key rule's fallback: when no fact holds in every section, the last `trim` kept sections in
    priority order are dropped (never the target), and the trim is logged.
    Returns the kept sections and the sections left out: by the cap (delivered ones, with their shares) or by
    the trim."""
    answering = [loc for loc, g in labels.items() if g == 2]

    def doc_order(loc: str):
        ref = index.get(loc)
        return (ref.doc_id, ref.start)

    def priority(loc: str):
        count, share = delivered.get(loc, (0, 0.0))
        return (loc != target, -share, -count, doc_order(loc))

    def whole(loc: str) -> dict:
        ref = index.get(loc)
        doc = by_id[ref.doc_id]
        section = next(s for s in doc.sections if s.start <= ref.start < s.end)
        return {"location": loc, "heading": " > ".join(ref.heading_path),
                "text": doc.text[section.start:ref.end].strip()}  # the heading line and the body, whole

    kept, removed, used = [], [], 0
    for loc in sorted(answering, key=priority):
        sec = whole(loc)
        if loc != target and used + len(sec["text"]) > params.REFERENCE_CAP_CHARS:
            if delivered.get(loc, (0, 0.0))[0]:
                removed.append({"location": loc, "windows": delivered[loc][0], "largest_share": delivered[loc][1]})
            continue
        used += len(sec["text"])
        kept.append(sec)
    if trim:
        droppable = [sec for sec in kept if sec["location"] != target]
        if trim > len(droppable):
            raise AnnotationError(f"can't trim {trim} sections: only {len(droppable)} besides the target")
        for sec in droppable[len(droppable) - trim:]:
            kept.remove(sec)
            removed.append({"location": sec["location"], "trimmed": True})
    kept.sort(key=lambda sec: doc_order(sec["location"]))
    return kept, removed


def check_key(entry: dict, reference: list[dict]) -> list[str]:
    """The v3 key rules, applied by code (PLAN.md, "Keys and references")."""
    problems = []
    nuggets = entry.get("nuggets") or []
    k = params.KEYS
    if not k["min_nuggets"] <= len(nuggets) <= k["max_nuggets"]:
        problems.append(f"{len(nuggets)} nuggets, not {k['min_nuggets']}-{k['max_nuggets']}")
    essential = [n for n in nuggets if n.get("essential")]
    if not k["min_essential"] <= len(essential) <= k["max_essential"]:
        problems.append(f"{len(essential)} essential nuggets, not {k['min_essential']}-{k['max_essential']}")
    sections = {f"R{i}": s["text"] for i, s in enumerate(reference, start=1)}
    for n, nugget in enumerate(nuggets, start=1):
        quoted = set()
        for q in nugget.get("quotes") or ():
            sec = q.get("section")
            if sec not in sections:
                problems.append(f"nugget {n}: quote names unknown section {sec!r}")
            elif not quote_holds(q.get("quote", ""), sections[sec]):
                problems.append(f"nugget {n}: a quote isn't in {sec}")
            else:
                quoted.add(sec)
        if not quoted:
            problems.append(f"nugget {n}: no quote that holds")
        if nugget.get("essential") and quoted != set(sections):
            problems.append(f"essential nugget {n} isn't quoted from every section: missing "
                            + ", ".join(sorted(set(sections) - quoted)))
    return problems


def cmd_pilot_keys(out: Path, trims: dict[str, int] | None = None) -> None:
    trims = trims or {}
    out = outside_project(out)
    data = load_pilot()
    labels = json.loads((PILOT / "labels.json").read_text(encoding="utf-8"))["labels"]
    _, docs, by_id, index = context()
    windows = pilot_windows(data["questions"], docs, index)
    entries, refs = [], {}
    removed_all = {}
    for q in data["questions"]:
        grades = labels.get(q["id"], {})
        answering = [loc for loc, g in grades.items() if g == 2]
        delivered = delivered_shares([windows[(q["id"], c)] for c in ("hhr-4.8k-med", "base-4.8k-med")], answering,
                                     index)
        ref, removed = reference_for(grades, q.get("target"), delivered, by_id, index, trims.get(q["id"], 0))
        refs[q["id"]], removed_all[q["id"]] = ref, removed
        if ref:  # a question no section answers has no reference and no key
            entries.append({"id": q["id"], "question": q["question"],
                            "reference": [{"id": f"R{i}", "heading": s["heading"], "text": s["text"]}
                                          for i, s in enumerate(ref, start=1)]})
    info = write_worksheet(out / "keys-01", entries)
    (out / "keys-manifest.json").write_text(json.dumps({"keys": info, "references": refs, "removed_by_cap": removed_all,
                                                        "trims": trims}, indent=1) + "\n", encoding="utf-8")
    print(f"a key worksheet for {len(entries)} questions in {out / 'keys-01'}")


def cmd_pilot_merge_keys(manifest_path: Path, keys_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    keys = json.loads(keys_path.read_text(encoding="utf-8"))  # a list of entries
    refs = manifest["references"]
    problems, out = [], {}
    by_id = {e.get("id"): e for e in keys}
    expected = [qid for qid, ref in refs.items() if ref]
    for qid in expected:
        if qid not in by_id:
            problems.append(f"{qid}: no key")
            continue
        bad = check_key(by_id[qid], refs[qid])
        problems += [f"{qid}: {p}" for p in bad]
        out[qid] = {"nuggets": [{"id": f"N{i}", "text": n["text"], "essential": bool(n["essential"]),
                                 "alternatives": list(n.get("alternatives") or []), "quotes": n.get("quotes") or []}
                                for i, n in enumerate(by_id[qid]["nuggets"], start=1)],
                    "reference": [s["location"] for s in refs[qid]], "trimmed": manifest.get("trims", {}).get(qid, 0)}
    problems += [f"unexpected key {qid}" for qid in by_id if qid not in expected]
    if problems:
        raise AnnotationError("not merged; write these keys again:\n  " + "\n  ".join(problems))
    refuse_if_frozen("pilot", "pilot/keys.json")
    provenance = {"judge_model": JUDGE_MODEL, "prompt": sha256_of(PROMPTS / "v3-keys.md"),
                  "worksheet": manifest["keys"]["sha256"], "plan_sha256": sha256_of(STAGE / "PLAN.md"),
                  "trims": manifest.get("trims", {})}
    (PILOT / "keys.json").write_text(json.dumps({"provenance": provenance, "keys": out}, indent=1, sort_keys=True)
                                     + "\n", encoding="utf-8")
    print(f"keys for {len(out)} pilot questions")


# ---------------------------------------------------------------------------------------------------- swaps


def swap_entries(candidates) -> tuple[list[dict], dict[str, dict]]:
    """Blind worksheet entries for every candidate that needs confirming, and the id map kept beside them.

    An entry shows a claim and a passage, nothing else: not the kind, the arm or
    what answer is expected. Ids are opaque and entries are in sha256 order.
    """
    entries, key_of = [], {}
    for c in candidates:
        if not c.needs_confirmation:
            continue
        eid = "c" + rank("swap-check", c.answered, c.name)[:10]
        entries.append({"id": eid, "claim": c.claim, "passage": "\n\n".join(c.texts),
                        "other_passages": list(c.context)})
        key_of[eid] = {"candidate": f"{c.answered}:{c.name}", "kind": c.kind}
    entries.sort(key=lambda e: rank("swap-order", e["id"]))
    return entries, key_of


def check_swaps(entries: list[dict], answers: list[dict]) -> list[str]:
    """Every entry answered once, "yes" with a quote that holds in its passage, or "no" with none."""
    problems = []
    passage = {e["id"]: e["passage"] for e in entries}
    got = [a.get("id") for a in answers]
    if sorted(got) != sorted(passage) or len(set(got)) != len(got):
        problems.append(f"ids don't match: missing {sorted(set(passage) - set(got))}, "
                        f"unexpected {sorted(set(got) - set(passage))}")
        return problems
    for a in answers:
        if a.get("others") not in ("yes", "no"):
            problems.append(f"{a['id']}: others must be yes or no")
        if a.get("states") not in ("yes", "no"):
            problems.append(f"{a['id']}: states must be yes or no")
        elif a["states"] == "yes" and not quote_holds(a.get("quote", ""), passage[a["id"]]):
            problems.append(f"{a['id']}: a yes whose quote isn't in the passage")
        elif a["states"] == "no" and (a.get("quote") or "").strip():
            problems.append(f"{a['id']}: a no with a quote")
    return problems


def cmd_pilot_swaps(out: Path) -> None:
    from raglab import cli4_judge

    out = outside_project(out)
    candidates = cli4_judge._candidates(cli4_judge.pilot_world())
    entries, key_of = swap_entries(candidates)
    info = write_worksheet(out / "swaps-01", entries)
    (out / "swaps-manifest.json").write_text(json.dumps({"swaps": info, "key_of": key_of}, indent=1) + "\n",
                                             encoding="utf-8")
    print(f"a swap-check worksheet of {len(entries)} entries in {out / 'swaps-01'}")


def cmd_pilot_merge_swaps(manifest_path: Path, answers_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = json.loads(Path(manifest["swaps"]["path"]).read_text(encoding="utf-8"))
    if sha256_of(Path(manifest["swaps"]["path"])) != manifest["swaps"]["sha256"]:
        raise AnnotationError("the worksheet changed after it was written")
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    problems = check_swaps(entries, answers)
    if problems:
        raise AnnotationError("not merged; judge this worksheet again:\n  " + "\n  ".join(problems))
    refuse_if_frozen("pilot-judging", "pilot/checks.json")
    import hashlib

    passage = {e["id"]: e["passage"] for e in entries}
    confirmed, cross_unit, passage_sha = {}, {}, {}
    for a in answers:
        meta = manifest["key_of"][a["id"]]
        passage_sha[meta["candidate"]] = hashlib.sha256(passage[a["id"]].encode("utf-8")).hexdigest()
        # A swap is confirmed when its block does NOT state the claim; a cross-section plant when it does.
        confirmed[meta["candidate"]] = (a["states"] == "no") if meta["kind"].startswith("swap") else (a["states"] == "yes")
        if meta["kind"].startswith("swap"):
            cross_unit[meta["candidate"]] = a["others"] == "yes"  # another unit's excerpts state the claim
    provenance = {"judge_model": JUDGE_MODEL, "prompt": sha256_of(PROMPTS / "v3-swap-check.md"),
                  "worksheet": manifest["swaps"]["sha256"], "plan_sha256": sha256_of(STAGE / "PLAN.md")}
    (PILOT / "checks.json").write_text(json.dumps({"provenance": provenance, "confirmed": confirmed,
                                                   "cross_unit": cross_unit, "passage_sha256": passage_sha},
                                                  indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{sum(confirmed.values())} of {len(confirmed)} candidates confirmed")


# ---------------------------------------------------------------------------------------------------- golden: labels
#
# PLAN.md, "Section labels" (PLAN.md:437-443): before generation, every section v2 left unjudged in the windows
# generation sends is judged blind to arm and rank by v2's pool judge, word for word, and merged into
# golden/v3.yaml (v2 plus the new grades; v1 and v2 are never rewritten). The masked and oracle windows are built
# on the labels, and golden requests are planned on v3's labels, never v2's (PLAN.md:1380-1382), so a new answer
# can bring new sections into them. The plan doesn't say which labels these windows are pooled on: the pool runs
# in rounds on the merged labels until a round finds nothing new, so every window generation sends is labelled.
# golden/v3-provenance.json records each round's sections, the windows that delivered them and the worksheets
# that judged them; v3.yaml holds their grades.

GOLDEN = PROMPTS.parent
POOL_PROMPT = "v2-pool-judge.md"
# The windows whose unjudged sections are labelled before generation. The effort and thinking arms send hhr's
# 4.8k window; the baseline's windows are left to S; closed-book sends none.
POOL_CONDITIONS = ("hhr-4.8k-med", "bm25-4.8k-med", "hybrid-4.8k-med", "hhr-2.4k-med", "hhr-9.6k-med",
                   "masked-4.8k-med", "oracle-4.8k-med")
FP2_LABEL_FILES = ("../golden/v3.yaml", "../golden/v3-provenance.json")
RUN_KEYS = ("label", "agent_id", "model", "prompt_sha256", "graded")  # one returned worksheet run
_MANIFEST_KEYS = ("round", "base_labels_sha256", "corpus_fingerprint", "judge_model", "prompt", "items", "worksheets")
_SHOWN = 5  # a first run's problems by its merge's check kept in a re-judge's log, then how many more
# A run's problem with its agent (settle_runs), last in a re-judge's log and never cut: it names the worksheet that
# agent judged before it, whose run was then recorded (saw) or judged again (again).
_AGENT_PROBLEM = re.compile(r"judged by the agent (?:that judged (?P<saw>.+)|whose first run of (?P<again>.+) was "
                            r"judged again); each worksheet gets its own agent")
_SHEET_RECORD_KEYS = ("label", "sha256", "entries", "prompt_sha256", "agent_id", "run_sha256",
                      "run")  # a worksheet's record in v3-provenance.json: `run` is the run its merge took, whole


@dataclass(frozen=True)
class PoolCorpus:
    """What a pool round is drawn from: the pinned corpus, its sections and every pipeline's rankings."""

    lock: CorpusLock
    by_id: Mapping[str, Document]
    index: SectionIndex
    windows: Windows


def pool_corpus() -> PoolCorpus:
    lock, docs, by_id, index = context()
    return PoolCorpus(lock, by_id, index, Windows(docs, index))


def golden_pool(questions: Sequence[Question], labels: Mapping[str, Mapping[str, int]], windows: Windows,
                index: SectionIndex) -> list[dict]:
    """Every section a pool window delivers that `labels` leaves unjudged, with the windows that deliver it.

    A window delivers a section when one of its chunks retrieves it (Stage 3's hit rule, by which v2's pool
    counted window slots). Each window is built as generation builds it, the masked and oracle windows on the
    grade-2 sections of `labels`. Questions in id order, then locations in order; nothing here reads a grade
    beyond which sections answer.
    """
    items = []
    for q in sorted(questions, key=lambda q: q.id):
        judged = labels.get(q.id, {})
        answering = frozenset(loc for loc, g in judged.items() if g == 2)
        found: dict[str, list[str]] = {}
        for name in POOL_CONDITIONS:
            spans = windows.window(CONDITIONS[name], q.text, answering, q.target) or ()  # None: nothing to mask
            for loc in sorted({ref.location for span in spans for ref, _ in index.retrieved_by(*span)}):
                if loc not in judged:
                    found.setdefault(loc, []).append(name)
        items += [{"question": q.id, "location": loc, "windows": names} for loc, names in sorted(found.items())]
    return items


def whole_batches(sizes: Mapping[str, int], close_at: int) -> list[list[str]]:
    """Whole questions in id order; a batch closes once its questions' sizes add up to at least `close_at` (v2's
    rule)."""
    out, current, size = [], [], 0
    for qid in sorted(sizes):
        current.append(qid)
        size += sizes[qid]
        if size >= close_at:
            out.append(current)
            current, size = [], 0
    if current:
        out.append(current)
    return out


def pool_batches(items: Sequence[Mapping]) -> list[list[str]]:
    """Whole questions in id order; a batch closes once it holds at least POOL_BATCH_ITEMS items (v2's rule)."""
    sizes: dict[str, int] = {}
    for it in items:
        sizes[it["question"]] = sizes.get(it["question"], 0) + 1
    return whole_batches(sizes, POOL_BATCH_ITEMS)


def pool_entry(q: Question, judged: Mapping[str, int], locations: Sequence[str], by_id, index) -> dict:
    """One question as a pool worksheet shows it, as v2's did: the question, every section already confirmed to
    answer it, in full (only to show what it asks), and each candidate's location, heading path and full text,
    sorted by location. Nothing says which window found a candidate, how many did, at what rank, or in which
    round."""
    answers = sorted(loc for loc, g in judged.items() if g == 2)
    return {"id": q.id, "question": q.text,
            "answers": {loc: section_text(by_id, index, loc) for loc in answers},
            "candidates": [{"location": loc, "heading_path": " > ".join(index.get(loc).heading_path),
                            "text": section_text(by_id, index, loc)} for loc in sorted(locations)]}


def pool_sheets(questions: Sequence[Question], labels: Mapping[str, Mapping[str, int]], items: Sequence[Mapping],
                by_id, index, first: int = 1) -> list[dict]:
    """A round's worksheets as [{label, questions, entries}]. Labels go on from earlier rounds' (`first`), so
    each is unique in v3-provenance.json."""
    by_q = {q.id: q for q in questions}
    locations: dict[str, list[str]] = {}
    for it in items:
        locations.setdefault(it["question"], []).append(it["location"])
    return [{"label": f"pool-{k:02d}", "questions": qids,
             "entries": [pool_entry(by_q[qid], labels.get(qid, {}), locations[qid], by_id, index) for qid in qids]}
            for k, qids in enumerate(pool_batches(items), start=first)]


def worksheet_sha256(entries: list) -> str:
    """The SHA-256 of the file write_worksheet writes for `entries`, without writing it (for `annotate verify`)."""
    return hashlib.sha256((json.dumps(entries, indent=1, ensure_ascii=False) + "\n").encode("utf-8")).hexdigest()


def instruction(prompt: str, worksheet: Path) -> str:
    """A worksheet run's instruction: the frozen prompt word for word, its {input} naming the worksheet file."""
    text = (PROMPTS / prompt).read_text(encoding="utf-8")
    if text.count("{input}") != 1:
        raise AnnotationError(f"golden/prompts/{prompt} must name its input once, as {{input}}; restore it from git")
    return text.replace("{input}", str(worksheet))


def labels_sha256(labels: Mapping[str, Mapping[str, int]]) -> str:
    """A label set's fingerprint, {question: {location: grade}} in the canonical JSON form."""
    text = json.dumps(labels, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pretty(obj: object) -> str:
    """The pretty JSON form of every new golden .json file: indent 1, sorted keys, UTF-8 left unescaped, no NaN and a
    final newline (written with LF line ends)."""
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def write_pretty(path: Path, obj: object, check: Callable[[Path], object] | None = None) -> None:
    """`obj` in the pretty form (pretty), through <name>.tmp and os.replace. `check`, the file's reader in
    raglab/annotations4.py, reads <name>.tmp first: a file it refuses never replaces the one in place, and no
    <name>.tmp is left behind, whatever stops the write."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(pretty(obj), encoding="utf-8", newline="\n")
        if check is not None:
            try:
                check(tmp)
            except AnnotationFileError as e:
                raise AnnotationError(f"{path.name} not written: its reader refuses what this merge built, which is "
                                      f"a bug to fix in analysis/v3_annotations.py first:\n{e}") from None
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read_json(path: Path, what: str):
    try:
        return strict_json(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise AnnotationError(f"can't read {what} {path}: {e}") from None
    except (UnicodeDecodeError, ValueError, RecursionError) as e:  # bad JSON, a key given twice, or nested too deep
        raise AnnotationError(f"{what} {path} isn't valid JSON ({e})") from None


def _load(path: Path) -> GoldenSet:
    try:
        return load_golden(path)
    except GoldenError as e:
        raise AnnotationError(f"{e}\nRestore golden/{path.name} from origin/main") from None


def read_provenance(golden: Path) -> dict:
    """golden/v3-provenance.json, or {} before the first merge. Each merge keeps the parts it doesn't write. Each
    worksheet's record is exactly {label, sha256, entries, prompt_sha256, agent_id, run_sha256, run}, as every
    merge writes it (runs_recorded), and the file is in the form every merge writes (pretty), byte for byte."""
    path = golden / "v3-provenance.json"
    if not path.exists():
        return {}
    data = _read_json(path, "the provenance file")
    ok = isinstance(data, dict) and isinstance(data.get("prompts", {}), dict) and all(
        isinstance(data.get(key, []), list) and all(isinstance(e, dict) and isinstance(e.get(field), str)
                                                    for e in data.get(key, []))
        for key, field in (("worksheets", "label"), ("rejudged", "batch"))) and all(
        set(w) == set(_SHEET_RECORD_KEYS) for w in data.get("worksheets", []))
    try:  # the form every merge writes (pretty): no other layout, and no NaN, Infinity or lone surrogate
        ok = ok and path.read_bytes() == pretty(data).encode("utf-8")
    except ValueError:  # NaN or Infinity, or a lone surrogate (UnicodeEncodeError is a ValueError)
        ok = False
    if not ok:
        raise AnnotationError(f"{path.name} is malformed: restore it from origin/main")
    return data


def pool_rounds(provenance: Mapping) -> list[dict]:
    """The pool rounds merged so far, in order: [{round, items: [{question, location, windows}], worksheets}], the
    pool's whole part of v3-provenance.json."""
    pool = provenance.get("pool", {"rounds": []})
    rounds = pool.get("rounds") if isinstance(pool, dict) and set(pool) == {"rounds"} else None
    ok = isinstance(rounds, list) and all(
        isinstance(r, dict) and set(r) == {"round", "items", "worksheets"} and r["round"] == n
        and type(r["round"]) is int and isinstance(r["worksheets"], list) and isinstance(r["items"], list)
        and all(isinstance(it, dict) and isinstance(it.get("question"), str) and isinstance(it.get("location"), str)
                for it in r["items"])
        for n, r in enumerate(rounds or (), start=1))
    if not ok:
        raise AnnotationError("v3-provenance.json's pool rounds are malformed: restore it from origin/main")
    return rounds


def pool_state(v2: GoldenSet, golden: Path) -> tuple[list[dict], dict[str, dict[str, int]]]:
    """The rounds merged so far and the labels they leave: v2's plus every round's grades.

    Refused unless golden/v3.yaml is exactly that: v2's questions and grades unchanged, plus a grade for each
    section the recorded rounds pooled and for nothing else. The two files are written together.
    """
    rounds = pool_rounds(read_provenance(golden))
    labels = {q.id: dict(q.judgments) for q in v2.questions}
    if not rounds:
        if (golden / "v3.yaml").exists():
            raise AnnotationError("golden/v3.yaml exists but v3-provenance.json records no pool round; they are "
                                  "written together, so a merge of round 1 stopped between them: merge round 1 "
                                  "again (golden-merge-pool with its manifest and runs), or restore both from "
                                  "origin/main (delete v3.yaml if origin/main has none)")
        return rounds, labels
    v3 = _load(golden / "v3.yaml")
    pooled = {(it["question"], it["location"]) for r in rounds for it in r["items"]}
    problems = []
    if v3.version != 3 or questions_fingerprint(v3.questions) != questions_fingerprint(v2.questions):
        problems.append("it isn't version 3 of v2's questions")
    old = {q.id: q.judgments for q in v2.questions}
    for q in v3.questions:
        changed = sorted(loc for loc, g in old.get(q.id, {}).items() if q.judgments.get(loc) != g)
        problems += [f"{q.id}: v2's label on {loc} changed" for loc in changed]
    added = {(q.id, loc) for q in v3.questions for loc in q.judgments if loc not in old.get(q.id, {})}
    problems += [f"{qid}: {loc} is graded but no recorded round pooled it" for qid, loc in sorted(added - pooled)]
    problems += [f"{qid}: {loc} was pooled but isn't graded" for qid, loc in sorted(pooled - added)]
    if problems:
        raise AnnotationError("golden/v3.yaml isn't v2 plus the recorded pool rounds' grades:\n  "
                              + "\n  ".join(problems[:25]) + "\nMerge the last round again (golden-merge-pool), "
                              "or restore v3.yaml and v3-provenance.json from origin/main")
    return rounds, {q.id: dict(q.judgments) for q in v3.questions}


def cmd_golden_pool(out: Path, golden: Path | None = None, corpus: PoolCorpus | None = None) -> dict:
    """Write the next pool round's worksheets and its manifest into `out`, an empty folder outside the project."""
    golden = golden or GOLDEN
    out = outside_project(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise AnnotationError(f"{out} isn't an empty folder: give each round's worksheets a new one")
    refuse_if_frozen("generation", "../golden/v3.yaml")
    v2 = _load(golden / "v2.yaml")
    rounds, labels = pool_state(v2, golden)
    if rounds and not rounds[-1]["items"]:
        raise AnnotationError(f"the pool is closed: round {len(rounds)} found nothing new on v3's labels, so "
                              "golden/v3.yaml is final. Next: the S and key worksheets")
    corpus = corpus or pool_corpus()
    mismatch = check_against_corpus(v2, corpus.lock, corpus.index)
    if mismatch:
        raise AnnotationError("golden/v2.yaml doesn't match the pinned corpus:\n  " + "\n  ".join(mismatch[:25]))
    items = golden_pool(v2.questions, labels, corpus.windows, corpus.index)
    first = 1 + sum(len(r["worksheets"]) for r in rounds)
    sheets = pool_sheets(v2.questions, labels, items, corpus.by_id, corpus.index, first)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for s in sheets:
        info = write_worksheet(out / s["label"], s["entries"])  # alone in its folder
        written.append(info | {"questions": s["questions"], "items": sum(len(e["candidates"]) for e in s["entries"]),
                               "instruction": instruction(POOL_PROMPT, Path(info["path"]))})
    manifest = {"round": len(rounds) + 1, "base_labels_sha256": labels_sha256(labels),
                "corpus_fingerprint": corpus.lock.fingerprint, "judge_model": JUDGE_MODEL,
                "prompt": {"name": POOL_PROMPT, "sha256": sha256_of(PROMPTS / POOL_PROMPT)},
                "items": items, "worksheets": written}  # which windows delivered each item stays here, unseen
    write_pretty(out / "pool-manifest.json", manifest)
    if not items:
        print(f"round {manifest['round']}: nothing new on the merged labels. Record it, which closes the pool:\n"
              f"  golden-merge-pool --manifest {out / 'pool-manifest.json'}")
    else:
        print(f"round {manifest['round']}: {len(items)} section(s) for {len({i['question'] for i in items})} "
              f"question(s) in {len(written)} worksheet(s) in {out}. Judge each with its instruction "
              f"(pool-manifest.json) by {JUDGE_MODEL}, then:\n  golden-merge-pool --manifest "
              f"{out / 'pool-manifest.json'} --graded <runs>")
    return manifest


# ---------------------------------------------------------------------------------------------------- golden: merge


def run_envelope(run: object, keys: Sequence[str], prompt: str, prompt_sha256: str) -> list[str]:
    """Problems with a returned worksheet run's record: exactly `keys`, naming the agent the launcher ran, the
    judge model and the SHA-256 of the frozen prompt its instruction was built from. Every worksheet is judged by
    claude-opus-5-5 in Claude Code with its frozen prompt word for word (PLAN.md:124-126, 427-431); the pilot
    checked that against each agent's transcript, and each golden run carries it in its own record."""
    if not isinstance(run, dict):
        return [f"not a run: expected {{{', '.join(keys)}}}"]
    problems = []
    if set(run) != set(keys):
        problems.append(f"a run has exactly the keys {', '.join(keys)}")
    if not isinstance(run.get("agent_id"), str) or not run["agent_id"].strip():
        problems.append("no agent id: the launcher records each run's agent")
    if run.get("model") != JUDGE_MODEL:
        problems.append(f"judged by {run.get('model')!r}, not {JUDGE_MODEL}")
    if run.get("prompt_sha256") != prompt_sha256:
        problems.append(f"its instruction wasn't built from the frozen {prompt}")
    return problems


def check_pool_run(run: object, expected: set[tuple[str, str]], prompt_sha256: str) -> list[str]:
    """Problems with one returned pool worksheet. The run's record names its agent, the judge model and the
    frozen prompt its instruction was built from; every candidate is graded exactly once, 0, 1 or 2 (a whole
    number: true or 2.0 is not a grade)."""
    problems = run_envelope(run, RUN_KEYS, POOL_PROMPT, prompt_sha256)
    if not isinstance(run, dict):
        return problems
    graded = run.get("graded")
    if not isinstance(graded, list):
        return problems + ["graded must be a list of {question, location, grade}"]
    seen: set[tuple[str, str]] = set()
    for n, g in enumerate(graded, start=1):
        if not isinstance(g, dict) or set(g) != {"question", "location", "grade"} or not isinstance(
                g["question"], str) or not isinstance(g["location"], str):
            problems.append(f"grade #{n} isn't {{question, location, grade}} with text for question and location")
            continue
        key = (g["question"], g["location"])
        if key not in expected:
            problems.append(f"unexpected item {key}")
        elif key in seen:
            problems.append(f"graded twice: {key}")
        elif type(g.get("grade")) is not int or g["grade"] not in GRADES:
            problems.append(f"bad grade for {key}: {g.get('grade')!r}")
        seen.add(key)
    return problems + [f"missing {key}" for key in sorted(expected - seen)]


def _runs(path: Path, what: str, keys: Sequence[str] = RUN_KEYS) -> list:
    runs = _read_json(path, what)
    if not isinstance(runs, list):
        raise AnnotationError(f"{what} {path} must hold a list of runs, each {{{', '.join(keys)}}}")
    try:  # a run that fails validation is logged whole in v3-provenance.json, which holds only UTF-8 JSON
        json.dumps(runs, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except ValueError:  # NaN or Infinity, or a lone surrogate (UnicodeEncodeError is a ValueError)
        raise AnnotationError(f"{what} {path} holds NaN, Infinity or a lone surrogate (\\ud800-\\udfff), which UTF-8 "
                              "JSON can't hold: save each run as its agent returned it") from None
    return runs


def _run_sha256(run: object) -> str:
    text = json.dumps(run, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _agent(run: object) -> str | None:
    """The agent a run or a worksheet's record names, whitespace aside; None for none (run_envelope reports that)."""
    agent = run.get("agent_id") if isinstance(run, dict) else None
    return agent.strip() if isinstance(agent, str) and agent.strip() else None


def agents_taken(provenance: Mapping, drop: Collection[str]) -> dict[str, str]:
    """{agent: what it judged} for every agent v3-provenance.json records outside the worksheets in `drop` (a merge's
    own, and those it replaces): each worksheet's agent, and the agent of each first run a re-judge replaced. No
    worksheet of a later merge may be judged by one of them."""
    taken: dict[str, str] = {}
    for w in provenance.get("worksheets", []):
        if w["label"] not in drop and (agent := _agent(w)):
            taken.setdefault(agent, f"judged by the agent that judged {w['label']}")
    for r in provenance.get("rejudged", []):
        if r["batch"] not in drop and (agent := _agent(r.get("first_run"))):
            taken.setdefault(agent, f"judged by the agent whose first run of {r['batch']} was judged again")
    return taken


def settle_runs(labels: Sequence[str], graded: Sequence, rejudged: Sequence[Sequence],
                check: Callable[[str, object], list[str]], scope: str, flag: str,
                strict: Callable[[str, object], list[str]] | None = None, taken: Mapping[str, str] | None = None
                ) -> tuple[dict[str, dict], list[dict], list[str]]:
    """Each worksheet's run, and the problems that stop the merge. Returns (run by label, re-judge log, problems).

    `check(label, run)` lists a run's problems. Each worksheet sits alone (PLAN.md:429) and is judged by its own
    agent, so no judgment carries what its agent saw in another worksheet (S's repeats measure consistency only
    between independent judgments). Runs count as judged in this order: every worksheet those other merges
    recorded; then this merge's first runs, in `labels`' order; then each re-judge as it is applied, after every
    first run of this merge, as it answers a first run that failed. So a run fails as well if its agent judged
    another worksheet before it: one of `taken` ({agent: what it judged}, agents_taken), or another of `labels` in
    an earlier run, kept or judged again. A batch's own agent may judge it again: it saw no other worksheet. A
    whole batch judged again replaces its first run only if that run failed, and is logged with that first run
    whole (PLAN.md:431-432, "logged with the first output"), its SHA-256 and its problems: the first _SHOWN its
    check lists, how many more, then the one with its agent, never cut, as it names what that agent judged first.
    Each re-judge file is applied in order, so a re-judge that fails in turn is logged as the first run of the next.
    `strict`, when given, lists every problem of a run, also those `check` lets through (a key the trim fallback
    sets aside): the log lists them all, and a run failing only those may be judged again once per batch, not again
    and again. `scope` names the worksheets in messages, `flag` the option that takes first runs.
    """
    wanted = set(labels)
    taken = taken or {}
    by_label: dict[str, object] = {}
    problems: list[str] = []
    log: list[dict] = []
    judged: list[tuple[str, str | None]] = []  # (worksheet, agent) of each run applied, in the order judged
    at: dict[str, int] = {}  # where each worksheet's kept run stands in `judged`

    def shared(label: str) -> list[str]:
        agent = _agent(by_label[label])
        if agent is None:
            return []
        earlier = [(n, other) for n, (other, a) in enumerate(judged[:at[label]]) if other != label and a == agent]
        kept = [other for n, other in earlier if at[other] == n]
        if agent in taken:
            why = taken[agent]
        elif kept:
            why = f"judged by the agent that judged {kept[0]}"
        elif earlier:
            why = f"judged by the agent whose first run of {earlier[0][1]} was judged again"
        else:
            return []
        return [f"{why}; each worksheet gets its own agent"]

    def failed(label: str, every: bool = False) -> list[str]:
        return ((strict or check) if every else check)(label, by_label[label]) + shared(label)

    for run in graded:
        label = run.get("label") if isinstance(run, dict) else None
        if not isinstance(label, str) or label not in wanted:
            problems.append(f"a run for no worksheet of {scope}: {label!r}")
        elif label in by_label:
            problems.append(f"{label}: returned twice")
        else:
            by_label[label] = run
    for label in labels:
        if label in by_label:
            at[label] = len(judged)
            judged.append((label, _agent(by_label[label])))
    leeway: set[str] = set()  # batches judged again once already on `strict`'s problems alone
    for batch in rejudged:
        for run in batch:
            label = run.get("label") if isinstance(run, dict) else None
            if not isinstance(label, str) or label not in wanted:
                problems.append(f"a re-judged run for no worksheet of {scope}: {label!r}")
                continue
            if label not in by_label:
                problems.append(f"{label}: judged again but has no first run; put its first run in {flag}")
                continue
            found, agent = (strict or check)(label, by_label[label]), shared(label)
            if not failed(label):
                if not found or label in leeway:
                    problems.append(f"{label}: passed validation; only a batch that failed is judged again")
                    continue
                leeway.add(label)
            more = [f"... and {len(found) - _SHOWN} more"] if len(found) > _SHOWN else []
            log.append({"batch": label, "first_run": by_label[label], "first_run_sha256": _run_sha256(by_label[label]),
                        "first_run_problems": found[:_SHOWN] + more + agent})
            by_label[label] = run
            at[label] = len(judged)
            judged.append((label, _agent(run)))
    for label in labels:
        if label not in by_label:
            problems.append(f"{label}: no run returned")
        else:
            problems += [f"{label}: {p}" for p in failed(label)]
    return by_label, log, problems


def settle_pool_runs(expected: Mapping[str, set[tuple[str, str]]], graded: Sequence, rejudged: Sequence[Sequence],
                     prompt_sha256: str, taken: Mapping[str, str] | None = None
                     ) -> tuple[dict[str, dict], list[dict], list[str]]:
    """A pool round's runs, settled by settle_runs with check_pool_run."""
    return settle_runs(list(expected), graded, rejudged,
                       lambda label, run: check_pool_run(run, expected[label], prompt_sha256), "this round", "--graded",
                       taken=taken)


def _check_manifest(manifest: object, path: Path) -> list[str]:
    """Problems with a round's manifest, as golden-pool wrote it."""
    if not isinstance(manifest, dict) or set(manifest) != set(_MANIFEST_KEYS):
        return [f"{path} isn't a pool manifest; build the round with golden-pool"]
    problems = []
    if type(manifest["round"]) is not int or manifest["round"] < 1:
        problems.append("round must be a whole number, 1 or more")
    items, sheets = manifest["items"], manifest["worksheets"]
    if not isinstance(items, list) or not all(
            isinstance(i, dict) and set(i) == {"question", "location", "windows"} and isinstance(i["question"], str)
            and isinstance(i["location"], str) and isinstance(i["windows"], list)
            and all(isinstance(w, str) for w in i["windows"]) for i in items):
        return problems + ["items must be [{question, location, windows}]"]
    if not isinstance(sheets, list) or not all(
            isinstance(s, dict) and {"label", "path", "sha256", "entries", "questions"} <= set(s)
            and all(isinstance(s[key], str) for key in ("label", "path", "sha256")) and type(s["entries"]) is int
            and isinstance(s["questions"], list) and all(isinstance(q, str) for q in s["questions"])
            for s in sheets):
        return problems + ["worksheets must be [{label, path, sha256, entries, questions, ...}]"]
    keys = [(i["question"], i["location"]) for i in items]
    if len(set(keys)) != len(keys):
        problems.append("an item is listed twice")
    asked = [qid for s in sheets for qid in s["questions"]]
    if len(set(asked)) != len(asked) or set(asked) != {qid for qid, _ in keys}:
        problems.append("each item's question must sit in exactly one worksheet")
    if len({s["label"] for s in sheets}) != len(sheets):
        problems.append("a worksheet label is used twice")
    return problems


def _round_record(manifest: Mapping) -> dict:
    return {"round": manifest["round"], "worksheets": [s["label"] for s in manifest["worksheets"]],
            "items": [{"question": i["question"], "location": i["location"], "windows": list(i["windows"])}
                      for i in manifest["items"]]}


def pool_provenance(provenance: Mapping, rounds: list[dict], replaced: Sequence[str], sheets: Sequence[Mapping],
                    runs: Mapping[str, Mapping], log: Sequence[dict], corpus_fingerprint: str,
                    prompt_sha256: str) -> dict:
    """v3-provenance.json, the record of every draw and model run (PLAN.md:416), with the pool's part rewritten:
    the rounds, each pool worksheet's SHA-256, prompt SHA-256, agent and run (runs_recorded), and the re-judge log.
    Every other part is kept as it was; worksheets and re-judges of `replaced` (the round merged again) are dropped
    first."""
    out = dict(provenance)
    out.update({"plan_sha256": sha256_of(STAGE / "PLAN.md"), "annotations_sha256": sha256_of(Path(__file__).resolve()),
                "corpus_fingerprint": corpus_fingerprint, "judge_model": JUDGE_MODEL,
                "prompts": {**provenance.get("prompts", {}), POOL_PROMPT: prompt_sha256},
                "pool": {"rounds": rounds}})
    out["worksheets"], out["rejudged"] = runs_recorded(provenance, replaced, sheets, runs, log, prompt_sha256)
    return out


def runs_recorded(provenance: Mapping, replaced: Iterable[str], sheets: Sequence[Mapping], runs: Mapping[str, Mapping],
                  log: Sequence[dict], prompt_sha256: str) -> tuple[list[dict], list[dict]]:
    """v3-provenance.json's worksheets and re-judge log with `sheets`' runs recorded: each worksheet's SHA-256,
    prompt SHA-256 and agent, which show the run used its frozen prompt word for word (PLAN.md:124-126,
    427-431), the run the merge took, whole, as returned, and its SHA-256 (the canonical JSON form, as a re-judge's
    first_run and first_run_sha256), and each re-judge. With every run recorded, no run file needs keeping
    elsewhere: `annotate verify` validates each again and rebuilds the merged files from them. Entries of the
    `replaced` worksheets (an earlier merge of the same part) and of `sheets` are dropped first, so a merge done
    again replaces its own."""
    drop = set(replaced) | {s["label"] for s in sheets}
    worksheets = [w for w in provenance.get("worksheets", []) if w["label"] not in drop]
    worksheets += [{"label": s["label"], "sha256": s["sha256"], "entries": s["entries"],
                    "prompt_sha256": prompt_sha256, "agent_id": runs[s["label"]]["agent_id"],
                    "run_sha256": _run_sha256(runs[s["label"]]), "run": runs[s["label"]]} for s in sheets]
    rejudged = [r for r in provenance.get("rejudged", []) if r["batch"] not in drop] + list(log)
    # sorted() is stable: a batch's re-judges keep their order
    return sorted(worksheets, key=lambda w: w["label"]), sorted(rejudged, key=lambda r: r["batch"])


def pooled(v2: GoldenSet, additions: Mapping[str, Mapping[str, int]]) -> tuple[dict, int]:
    """golden/v3.yaml's data and how many grades it adds to v2's: v2's labels plus `additions`, the pool's grades
    ({question: {location: grade}}), by `golden.merge_judgments(v2.raw, additions)` at version 3, so no v2 label
    can change."""
    try:
        data, added, _ = merge_judgments(v2.raw, additions)
    except GoldenError as e:
        raise AnnotationError(str(e)) from None
    data["version"] = 3
    return data, added


def golden_text(data: Mapping) -> str:
    """The text `golden.dump_golden` writes for `data`, kept in memory: `annotate verify` compares it with v3.yaml
    and writes nothing. dump_golden (raglab/golden.py, frozen) writes <path>.tmp, then moves it over <path>; here
    both are one target that keeps the text."""
    kept: list[str] = []

    class InMemory:
        def with_suffix(self, suffix: str) -> InMemory:
            return self

        def write_text(self, text: str, **_: str) -> None:
            kept.append(text)

        def replace(self, target: object) -> None:
            return None

    dump_golden(data, InMemory())  # type: ignore[arg-type]  # a Path's three methods dump_golden calls
    return kept[0]


def cmd_golden_merge_pool(manifest_path: Path, graded_path: Path | None = None, rejudged_paths: Sequence[Path] = (),
                          golden: Path | None = None) -> dict:
    """Check a round's returned worksheets, then write golden/v3.yaml and the pool's part of v3-provenance.json.

    v3.yaml is always rebuilt from v2: v2's labels plus every merged round's grades (pooled, written by
    `golden.dump_golden`), so no v2 label and no earlier round's grade can change. Rounds merge in order; the last
    one may be merged again, which replaces it. A round that found nothing new is merged without runs and closes
    the pool.
    """
    golden = golden or GOLDEN
    manifest = _read_json(manifest_path, "the manifest")
    problems = _check_manifest(manifest, manifest_path)
    if problems:
        raise AnnotationError("not merged: " + "; ".join(problems))
    v2 = _load(golden / "v2.yaml")
    provenance = read_provenance(golden)
    rounds = pool_rounds(provenance)
    k = manifest["round"]
    if k == len(rounds) + 1:
        before = rounds
    elif k == len(rounds):
        before = rounds[:-1]  # merged again: replaces the last round
    else:
        raise AnnotationError(f"this is round {k}'s manifest, but {len(rounds)} rounds are merged. Rounds merge in "
                              "order, and only the last can be merged again: build the next round with golden-pool")
    if before and not before[-1]["items"]:
        raise AnnotationError(f"the pool closed at round {len(before)}, which found nothing new; nothing follows it")
    # The labels the round was drawn on: v2's, plus the earlier rounds' grades as v3.yaml holds them.
    base = {q.id: dict(q.judgments) for q in v2.questions}
    earlier = [(it["question"], it["location"]) for r in before for it in r["items"]]
    if earlier:
        held = {q.id: q.judgments for q in _load(golden / "v3.yaml").questions}
        lost = [key for key in earlier if key[0] not in base or key[1] not in held.get(key[0], {})]
        if lost:
            raise AnnotationError(f"golden/v3.yaml lacks grades of the rounds v3-provenance.json records ({lost[0]}, "
                                  f"and {len(lost) - 1} more): restore both from origin/main")
        for qid, loc in earlier:
            base[qid][loc] = held[qid][loc]
    if manifest["base_labels_sha256"] != labels_sha256(base):
        raise AnnotationError("these worksheets were drawn on other labels than v2 plus the merged rounds: build "
                              f"round {k} again with golden-pool")
    if manifest["corpus_fingerprint"] != v2.corpus_fingerprint:
        raise AnnotationError("these worksheets were drawn on another corpus than golden/v2.yaml was labelled on")
    prompt_sha = sha256_of(PROMPTS / POOL_PROMPT)
    if manifest["judge_model"] != JUDGE_MODEL or manifest["prompt"] != {"name": POOL_PROMPT, "sha256": prompt_sha}:
        raise AnnotationError(f"these worksheets weren't built for {JUDGE_MODEL} with the frozen {POOL_PROMPT}: "
                              "restore the prompt from git and build the round again")
    judged = [(qid, loc) for qid, loc in ((it["question"], it["location"]) for it in manifest["items"])
              if qid not in base or loc in base[qid]]
    if judged:
        raise AnnotationError(f"{judged[0]} is already judged or isn't a golden question: build round {k} again")
    expected = {s["label"]: {(it["question"], it["location"]) for it in manifest["items"]
                             if it["question"] in set(s["questions"])} for s in manifest["worksheets"]}
    problems = []
    for s in manifest["worksheets"]:
        path = Path(s["path"])
        if not path.is_file() or sha256_of(path) != s["sha256"]:
            problems.append(f"{s['label']}: the worksheet is missing or changed after it was written")
    graded = _runs(graded_path, "the returned runs") if graded_path is not None else []
    again = [_runs(p, "the re-judged runs") for p in rejudged_paths]
    replaced = rounds[-1]["worksheets"] if len(before) < len(rounds) else []
    runs, log, bad = settle_pool_runs(expected, graded, again, prompt_sha,
                                      agents_taken(provenance, {*replaced, *expected}))
    problems += bad
    if problems:
        raise AnnotationError("not merged; judge these batches again (whole) and pass them with --rejudged:\n  "
                              + "\n  ".join(problems))
    refuse_fp2_change(*FP2_LABEL_FILES)
    additions: dict[str, dict[str, int]] = {}
    for qid, loc in earlier:
        additions.setdefault(qid, {})[loc] = base[qid][loc]
    for label in expected:
        for g in runs[label]["graded"]:
            additions.setdefault(g["question"], {})[g["location"]] = g["grade"]
    data, added = pooled(v2, additions)
    dump_golden(data, golden / "v3.yaml")
    new_rounds = before + [_round_record(manifest)]
    write_pretty(golden / "v3-provenance.json",
                 pool_provenance(provenance, new_rounds, replaced, manifest["worksheets"], runs, log,
                                 manifest["corpus_fingerprint"], prompt_sha))
    counts = {g: sum(1 for qid, loc in ((i["question"], i["location"]) for i in manifest["items"])
                     if additions[qid][loc] == g) for g in GRADES}
    if manifest["items"]:
        print(f"round {k} merged: {len(manifest['items'])} section(s) graded ({counts[2]} answer, {counts[1]} related, "
              f"{counts[0]} not relevant); golden/v3.yaml holds v2 plus {added} pool grades. Next: golden-pool "
              f"--out <a new folder> for round {k + 1}")
    else:
        print(f"round {k} found nothing new: the pool is closed, and golden/v3.yaml holds v2 plus {added} pool grades")
    return {"round": k, "added": added, "grades": counts, "rejudged": [r["batch"] for r in log]}


def refuse_fp2_change(*rels: str) -> None:
    """Freeze point 2's annotation files never change after any golden answer exists (PLAN.md:418): they are
    pushed before generation is authorized (PLAN.md:1371-1385), and a merge rewrites them only while they are
    drafts. Never once generation is authorized, nor once freeze point 3, the answers (PLAN.md:1386-1391), has
    begun here or on origin/main."""
    from raglab import freeze

    refuse_if_frozen("generation", *rels)
    try:
        freeze.forbid(3, f"merging {', '.join(rels)}", STAGE)
    except freeze.FreezeError as e:
        raise AnnotationError(str(e)) from None


# ---------------------------------------------------------------------------------------------------- golden: S
#
# PLAN.md, "S, the sufficiency audit" (PLAN.md:466-494): every window generation sends is judged by
# golden/prompts/v3-sufficiency.md, word for word, as the generator sees it (the question and the titled documents
# in rank order), never with an answer or its arm: yes, partly or no, a yes or partly with a quote inside one block
# of the window, never a title or a heading line. S judges one condition per kind of window
# (annotations4.S_CONDITIONS: the effort, thinking and untitled arms send those windows, PLAN.md:489-490) on
# golden/v3.yaml's final labels, so the pool closes first. Where the plan leaves the rule open: identical windows
# of two of those conditions are still judged separately, each under its own id; the 20 windows judged twice
# (PLAN.md:487) are the first S_REPEATS window ids by sha256("s-repeat:" + id), each judged again under a fresh
# opaque id in another worksheet than its first judgment; and the first verdict counts.
# golden/v3-sufficiency.json holds the verdicts; v3-provenance.json holds which window each opaque id is. The
# pilot's windows, also in S's scope (PLAN.md:486), were judged at freeze point 1 into pilot/sufficiency.json
# (PLAN.md:124-133): they are neither judged again nor copied, and v3-provenance.json names that file by its SHA-256.

S_PROMPT = "v3-sufficiency.md"
S_REPEATS = 20  # windows judged twice, to measure consistency (PLAN.md:487)
S_RUN_KEYS = ("label", "agent_id", "model", "prompt_sha256", "verdicts")  # one returned S worksheet run
S_VERDICT_KEYS = ("id", "answers", "quote")  # one window's verdict, as the prompt asks for it
FP2_S_FILES = ("../golden/v3-sufficiency.json", "../golden/v3-provenance.json")
PILOT_S = "pilot/sufficiency.json"  # the pilot's S (freeze point 1), as v3-provenance.json names it
_S_MANIFEST_KEYS = ("base_labels_sha256", "corpus_fingerprint", "judge_model", "prompt", "items", "repeats",
                    "blocks_of", "worksheets")
_S_PART_KEYS = ("items", "repeats", "worksheets", "pilot")  # S's part of v3-provenance.json (PLAN.md:416)
_ENTRY_KEYS = ("id", "question", "documents")  # an S worksheet entry, as the prompt describes it


def closed_labels(v2: GoldenSet, golden: Path) -> dict[str, dict[str, int]]:
    """golden/v3.yaml's labels once the pool is closed. S and the keys are built on the labels generation uses:
    the masked and oracle windows and the references depend on them."""
    rounds, labels = pool_state(v2, golden)
    if not rounds or rounds[-1]["items"]:
        raise AnnotationError("S and the keys are built on golden/v3.yaml's final labels, and the pool isn't closed: "
                              "run golden-pool and golden-merge-pool until a round finds nothing new")
    return labels


def s_window_id(question: str, condition: str) -> str:
    """A window's opaque id, the id it is judged under first: it names neither the question nor the arm."""
    return "s" + rank("s-window", question, condition)[:10]


def s_again_id(window_id: str) -> str:
    """The fresh opaque id a repeated window is judged under the second time."""
    return "s" + rank("s-again", window_id)[:10]


def s_windows(questions: Sequence[Question], labels: Mapping[str, Mapping[str, int]], windows: Windows, by_id,
              index: SectionIndex) -> list[dict]:
    """Every window S judges, built as generation builds it on `labels`: [{id, question, condition, entry, blocks}],
    questions in id order, then S_CONDITIONS' order.

    A masked window exists only where hhr's 4.8k window holds a grade-2 section; every other window is judged, even
    an empty one or one identical to another window of the question (each arm's window has its own S). `entry` is
    what the worksheet shows, as the pilot's did: the question and the window's titled documents in rank order,
    nothing naming the arm. `blocks` is what a quote may come from (evidence_blocks), kept beside the worksheets.
    """
    out = []
    for q in sorted(questions, key=lambda q: q.id):
        answering = frozenset(loc for loc, g in labels.get(q.id, {}).items() if g == 2)
        for condition in S_CONDITIONS:
            spans = windows.window(CONDITIONS[condition], q.text, answering, q.target)
            if spans is None:
                continue  # a masked window with nothing to mask
            wdocs = window_documents(spans, by_id, index)
            wid = s_window_id(q.id, condition)
            documents = [{"title": d.title, "text": "\n\n".join(b.text for b in d.blocks)} for d in wdocs]
            out.append({"id": wid, "question": q.id, "condition": condition, "blocks": evidence_blocks(wdocs),
                        "entry": {"id": wid, "question": q.text, "documents": documents}})
    return out


def s_repeat_draw(ids: Sequence[str]) -> list[str]:
    """The windows judged twice, to measure consistency (PLAN.md:487). The plan doesn't say how they are drawn:
    the first S_REPEATS window ids by sha256("s-repeat:" + window id)."""
    return sorted(ids, key=lambda i: rank("s-repeat", i))[:S_REPEATS]


def s_batches(ids: Sequence[str], twin: Mapping[str, str]) -> list[list[str]]:
    """S's worksheets (PLAN.md, "S": batches mix arms and questions in sha256 order): every id, the repeats' among
    them, in sha256 order, WINDOW_BATCH to a worksheet. An id whose twin (its repeat, or the window it repeats) is
    already in the worksheet being filled waits for the next one, so no window is judged twice in one worksheet.
    Every worksheet stays in sha256 order, so nothing marks a repeat."""
    batches: list[list[str]] = []
    current: list[str] = []
    waiting: list[str] = []
    for i in sorted(ids, key=lambda i: rank("s-order", i)):
        (waiting if twin.get(i) in current else current).append(i)
        while len(current) == WINDOW_BATCH:  # full: what waited starts the next worksheet
            batches.append(current)
            current, waiting = waiting[:WINDOW_BATCH], waiting[WINDOW_BATCH:]
    return batches + [b for b in (current, waiting) if b]


def cmd_golden_sufficiency(out: Path, golden: Path | None = None, corpus: PoolCorpus | None = None) -> dict:
    """Write S's worksheets and their manifest into `out`, an empty folder outside the project."""
    golden = golden or GOLDEN
    out = outside_project(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise AnnotationError(f"{out} isn't an empty folder: give the S worksheets a new one")
    refuse_if_frozen("generation", FP2_S_FILES[0])
    v2 = _load(golden / "v2.yaml")
    labels = closed_labels(v2, golden)
    v3 = _load(golden / "v3.yaml")
    corpus = corpus or pool_corpus()
    mismatch = check_against_corpus(v3, corpus.lock, corpus.index)
    if mismatch:
        raise AnnotationError("golden/v3.yaml doesn't match the pinned corpus:\n  " + "\n  ".join(mismatch[:25]))
    found = s_windows(v3.questions, labels, corpus.windows, corpus.by_id, corpus.index)
    entries = {w["id"]: w["entry"] for w in found}
    repeats = {s_again_id(i): i for i in s_repeat_draw(list(entries))}
    if len(entries.keys() | repeats.keys()) != len(found) + len(repeats):
        raise AnnotationError("two windows got the same opaque id: lengthen the hash prefix in s_window_id and "
                              "s_again_id, then build the S worksheets again")
    entries |= {r: dict(entries[o], id=r) for r, o in repeats.items()}  # the same window, under its fresh id
    twin = repeats | {o: r for r, o in repeats.items()}
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for k, batch in enumerate(s_batches(list(entries), twin), start=1):
        info = write_worksheet(out / f"sufficiency-{k:03d}", [entries[i] for i in batch])  # alone in its folder
        written.append(info | {"items": batch, "instruction": instruction(S_PROMPT, Path(info["path"]))})
    manifest = {"base_labels_sha256": labels_sha256(labels), "corpus_fingerprint": corpus.lock.fingerprint,
                "judge_model": JUDGE_MODEL, "prompt": {"name": S_PROMPT, "sha256": sha256_of(PROMPTS / S_PROMPT)},
                "items": {w["id"]: {"question": w["question"], "condition": w["condition"]} for w in found},
                "repeats": repeats, "blocks_of": {w["id"]: w["blocks"] for w in found},
                "worksheets": written}  # which window and arm each id is stays here, never shown to a judge
    write_pretty(out / "sufficiency-manifest.json", manifest)
    masked = sum(1 for w in found if w["condition"] == MASKED)
    print(f"S: {len(found)} window(s) ({masked} masked) and {len(repeats)} repeat(s) in {len(written)} worksheet(s) "
          f"in {out}. Judge each with its instruction (sufficiency-manifest.json) by {JUDGE_MODEL}, then:\n"
          f"  golden-merge-sufficiency --manifest {out / 'sufficiency-manifest.json'} --verdicts <runs>")
    return manifest


def check_s_run(run: object, expected: Sequence[str], blocks_of: Mapping[str, Sequence[str]],
                prompt_sha256: str) -> list[str]:
    """Problems with one returned S worksheet. The pilot's rules (check_s_batch, which stays as frozen): every
    window judged exactly once, yes, partly or no, a yes or partly with a quote inside one block of its window,
    never a title or a heading line (PLAN.md:476-480). And two rules of the frozen prompt that check lets through
    (golden/prompts/v3-sufficiency.md:10): a "no" carries no quote (""), and no quote runs over QUOTE_MAX_CHARS
    characters."""
    problems = run_envelope(run, S_RUN_KEYS, S_PROMPT, prompt_sha256)
    if not isinstance(run, dict):
        return problems
    verdicts = run.get("verdicts")
    if not isinstance(verdicts, list):
        return problems + ["verdicts must be a list of {id, answers, quote}"]
    wanted, seen = set(expected), set()
    for n, v in enumerate(verdicts, start=1):
        if not isinstance(v, dict) or set(v) != set(S_VERDICT_KEYS) or not isinstance(v["id"], str) \
                or not isinstance(v["quote"], str):
            problems.append(f"verdict #{n} isn't {{id, answers, quote}} with text for id and quote")
            continue
        i, answers, quote = v["id"], v["answers"], v["quote"]
        if i not in wanted:
            problems.append(f"unexpected item {i}")
        elif i in seen:
            problems.append(f"judged twice: {i}")
        elif answers not in S_VERDICTS:
            problems.append(f"bad verdict for {i}: {answers!r}")
        elif answers == "no":
            if quote:
                problems.append(f"{i}: a 'no' with a quote; with no, quote is an empty string")
        elif len(quote) > params.QUOTE_MAX_CHARS:
            problems.append(f"{i}: the quote runs to {len(quote)} characters; the limit is {params.QUOTE_MAX_CHARS}")
        elif not any(quote_holds(quote, b) for b in blocks_of[i]):
            problems.append(f"{i}: the quote isn't inside one block of the window (heading lines don't count)")
        seen.add(i)
    return problems + [f"missing {i}" for i in expected if i not in seen]


def _check_s_manifest(manifest: object, path: Path) -> list[str]:
    """Problems with S's manifest, as golden-sufficiency wrote it."""
    if not isinstance(manifest, dict) or set(manifest) != set(_S_MANIFEST_KEYS):
        return [f"{path} isn't an S manifest; build the S worksheets with golden-sufficiency"]
    items, repeats, blocks, sheets = (manifest[key] for key in ("items", "repeats", "blocks_of", "worksheets"))
    if not isinstance(items, dict) or not all(
            isinstance(v, dict) and set(v) == {"question", "condition"} and isinstance(v["question"], str)
            and v["condition"] in S_CONDITIONS for v in items.values()):
        return ["items must be {id: {question, condition}}, each condition one S judges"]
    if not isinstance(repeats, dict) or not all(isinstance(o, str) and o in items and r not in items
                                                for r, o in repeats.items()):
        return ["repeats must map each fresh id to the window it repeats"]
    if not isinstance(blocks, dict) or set(blocks) != set(items) or not all(
            isinstance(b, list) and all(isinstance(t, str) for t in b) for b in blocks.values()):
        return ["blocks_of must give each window's evidence blocks"]
    if not isinstance(sheets, list) or not all(
            isinstance(s, dict) and {"label", "path", "sha256", "entries", "items"} <= set(s)
            and all(isinstance(s[key], str) for key in ("label", "path", "sha256")) and type(s["entries"]) is int
            and isinstance(s["items"], list) and all(isinstance(i, str) for i in s["items"]) for s in sheets):
        return ["worksheets must be [{label, path, sha256, entries, items, ...}]"]
    problems = []
    if len({(v["question"], v["condition"]) for v in items.values()}) != len(items):
        problems.append("a window is listed twice")
    if len(set(repeats.values())) != len(repeats):
        problems.append("a window is repeated twice")
    placed = [i for s in sheets for i in s["items"]]
    if len(placed) != len(set(placed)) or set(placed) != items.keys() | repeats.keys():
        problems.append("each window and each repeat must sit in exactly one worksheet")
    if len({s["label"] for s in sheets}) != len(sheets):
        problems.append("a worksheet label is used twice")
    twin = repeats | {o: r for r, o in repeats.items()}
    problems += [f"{s['label']} holds a window and its repeat" for s in sheets
                 if any(twin.get(i) in s["items"] for i in s["items"])]
    problems += [f"{s['label']}: entries must count its items" for s in sheets if s["entries"] != len(s["items"])]
    return problems


def _s_scope(items: Mapping[str, Mapping[str, str]], questions: Sequence[Question]) -> list[str]:
    """Problems with which windows the manifest holds: each golden question has a window in every S condition but
    the masked one, which exists only where hhr's 4.8k window holds a grade-2 section, and nothing else does."""
    have = {(v["question"], v["condition"]) for v in items.values()}
    ids = {q.id for q in questions}
    problems = [f"{qid}: no {c} window" for qid in sorted(ids) for c in S_CONDITIONS
                if c != MASKED and (qid, c) not in have]
    return problems + [f"{qid}: not a golden question" for qid in sorted({qid for qid, _ in have} - ids)]


def _entry_ok(entry: object) -> bool:
    return isinstance(entry, dict) and set(entry) == set(_ENTRY_KEYS) and isinstance(entry["documents"], list) and all(
        isinstance(d, dict) and set(d) == {"title", "text"} and all(isinstance(x, str) for x in d.values())
        for d in entry["documents"])


def _s_sheet_problems(manifest: Mapping, texts: Mapping[str, str]) -> list[str]:
    """Problems with the worksheets on disk: each unchanged since it was written, holding the manifest's ids in
    order, each asking its window's question, and each repeat showing its window exactly as the first time."""
    problems, shown = [], {}
    for s in manifest["worksheets"]:
        path = Path(s["path"])
        if not path.is_file() or sha256_of(path) != s["sha256"]:
            problems.append(f"{s['label']}: the worksheet is missing or changed after it was written")
            continue
        entries = _read_json(path, "the worksheet")
        if not isinstance(entries, list) or not all(_entry_ok(e) for e in entries) \
                or [e["id"] for e in entries] != s["items"]:
            problems.append(f"{s['label']}: its entries aren't the manifest's windows")
            continue
        shown |= {e["id"]: e for e in entries}
    for i, e in shown.items():
        first = manifest["repeats"].get(i, i)
        if e["question"] != texts.get(manifest["items"][first]["question"]):
            problems.append(f"{i}: the worksheet asks another question than its window's")
        elif first != i and first in shown and dict(e, id=first) != shown[first]:
            problems.append(f"{i}: a repeat must show its window exactly as the first time")
    return problems


def s_part(provenance: Mapping) -> dict:
    """S's part of v3-provenance.json, {items, repeats, worksheets, pilot}, or {} before S is merged."""
    part = provenance.get("sufficiency", {})
    if part == {}:
        return {}
    if not isinstance(part, dict) or set(part) != set(_S_PART_KEYS) or not all(
            isinstance(part[key], dict) for key in _S_PART_KEYS):
        raise AnnotationError("v3-provenance.json's sufficiency part is malformed: restore it from origin/main")
    return part


def sufficiency_data(manifest: Mapping, runs: Mapping[str, Mapping], prompt_sha256: str) -> dict:
    """golden/v3-sufficiency.json, the sufficiency audit (PLAN.md:414, 466-494): each window's first verdict, under
    its question and condition; each repeat's second verdict only in `repeats`, beside the first; and how often
    the two agree."""
    got = {v["id"]: v for run in runs.values() for v in run["verdicts"]}
    items = manifest["items"]
    windows: dict[str, dict[str, dict]] = {}
    for wid, item in items.items():
        windows.setdefault(item["question"], {})[item["condition"]] = {"answers": got[wid]["answers"],
                                                                       "quote": got[wid]["quote"]}
    repeats = sorted(({"question": items[o]["question"], "condition": items[o]["condition"], "first": got[o]["answers"],
                       "second": got[r]["answers"]} for r, o in manifest["repeats"].items()),
                     key=lambda x: (x["question"], x["condition"]))
    return {"provenance": {"judge_model": JUDGE_MODEL, "plan_sha256": sha256_of(STAGE / "PLAN.md"),
                           "prompt": prompt_sha256},
            "windows": windows, "repeats": repeats,
            "consistency": {"n": len(repeats), "agree": sum(1 for x in repeats if x["first"] == x["second"])}}


def pilot_s_named() -> dict[str, str]:
    """The pilot's windows, in S's scope (PLAN.md:486): pilot/sufficiency.json, judged at freeze point 1
    (PLAN.md:124-133), by its SHA-256. They are neither judged again nor copied into v3-sufficiency.json."""
    path = PILOT / "sufficiency.json"
    if not path.is_file():
        raise AnnotationError(f"{PILOT_S} is missing: S names the pilot's windows by it (freeze point 1). Restore it "
                              "from origin/main, then merge S")
    return {PILOT_S: sha256_of(path)}


def sufficiency_provenance(provenance: Mapping, manifest: Mapping, runs: Mapping[str, Mapping], log: Sequence[dict],
                           prompt_sha256: str, pilot: Mapping[str, str]) -> dict:
    """v3-provenance.json (PLAN.md:416) with S's part rewritten: which window each opaque id is, which ids
    repeat which windows, each worksheet's ids, SHA-256, prompt SHA-256 and agent, the re-judge log, and `pilot`,
    the pilot's S by SHA-256 (pilot_s_named). Every other part is kept as it was; an earlier S merge's worksheets
    and re-judges are replaced."""
    earlier = s_part(provenance).get("worksheets", {})
    out = dict(provenance)
    out.update({"plan_sha256": sha256_of(STAGE / "PLAN.md"), "annotations_sha256": sha256_of(Path(__file__).resolve()),
                "corpus_fingerprint": manifest["corpus_fingerprint"], "judge_model": JUDGE_MODEL,
                "prompts": {**provenance.get("prompts", {}), S_PROMPT: prompt_sha256},
                "sufficiency": {"items": manifest["items"], "repeats": manifest["repeats"],
                                "worksheets": {s["label"]: s["items"] for s in manifest["worksheets"]},
                                "pilot": dict(pilot)}})
    out["worksheets"], out["rejudged"] = runs_recorded(provenance, earlier, manifest["worksheets"], runs, log,
                                                       prompt_sha256)
    return out


def cmd_golden_merge_sufficiency(manifest_path: Path, verdicts_path: Path, rejudged_paths: Sequence[Path] = (),
                                 golden: Path | None = None) -> dict:
    """Check S's returned worksheets, then write golden/v3-sufficiency.json and S's part of v3-provenance.json.

    Each window's first verdict is the one that counts; a repeat's appears only beside it. The merge reads nothing
    it wrote before, so merging again (after a re-judge, or a merge stopped between its two writes) replaces both.
    """
    golden = golden or GOLDEN
    manifest = _read_json(manifest_path, "the manifest")
    problems = _check_s_manifest(manifest, manifest_path)
    if problems:
        raise AnnotationError("not merged: " + "; ".join(problems))
    v2 = _load(golden / "v2.yaml")
    labels = closed_labels(v2, golden)
    provenance = read_provenance(golden)
    s_part(provenance)
    if manifest["base_labels_sha256"] != labels_sha256(labels):
        raise AnnotationError("these windows were built on other labels than golden/v3.yaml's: build the S worksheets "
                              "again with golden-sufficiency")
    if manifest["corpus_fingerprint"] != v2.corpus_fingerprint:
        raise AnnotationError("these windows were built on another corpus than golden/v2.yaml was labelled on")
    prompt_sha = sha256_of(PROMPTS / S_PROMPT)
    if manifest["judge_model"] != JUDGE_MODEL or manifest["prompt"] != {"name": S_PROMPT, "sha256": prompt_sha}:
        raise AnnotationError(f"these worksheets weren't built for {JUDGE_MODEL} with the frozen {S_PROMPT}: restore "
                              "the prompt from git and build the S worksheets again")
    scope = _s_scope(manifest["items"], v2.questions)
    if scope:
        raise AnnotationError("not merged: the manifest doesn't hold S's windows; build the S worksheets again with "
                              "golden-sufficiency:\n  " + "\n  ".join(scope[:25]))
    problems = _s_sheet_problems(manifest, {q.id: q.text for q in v2.questions})
    sheets = {s["label"]: s["items"] for s in manifest["worksheets"]}
    blocks = manifest["blocks_of"] | {r: manifest["blocks_of"][o] for r, o in manifest["repeats"].items()}
    returned = _runs(verdicts_path, "the returned runs", S_RUN_KEYS)
    again = [_runs(p, "the re-judged runs", S_RUN_KEYS) for p in rejudged_paths]
    runs, log, bad = settle_runs(list(sheets), returned, again,
                                 lambda label, run: check_s_run(run, sheets[label], blocks, prompt_sha),
                                 "this manifest", "--verdicts",
                                 taken=agents_taken(provenance, {*s_part(provenance).get("worksheets", {}), *sheets}))
    problems += bad
    if problems:
        raise AnnotationError("not merged; judge these batches again (whole) and pass them with --rejudged:\n  "
                              + "\n  ".join(problems))
    pilot = pilot_s_named()  # before anything is written
    refuse_fp2_change(*FP2_S_FILES)
    data = sufficiency_data(manifest, runs, prompt_sha)
    write_pretty(golden / "v3-sufficiency.json", data, check=load_sufficiency)
    write_pretty(golden / "v3-provenance.json",
                 sufficiency_provenance(provenance, manifest, runs, log, prompt_sha, pilot))
    counts = {a: sum(1 for by_condition in data["windows"].values() for v in by_condition.values() if v["answers"] == a)
              for a in S_VERDICTS}
    agreed = data["consistency"]
    print(f"S merged: {len(manifest['items'])} window(s) judged ({counts['yes']} yes, {counts['partly']} partly, "
          f"{counts['no']} no); {agreed['agree']} of {agreed['n']} repeat(s) agree with the first verdict. "
          "golden/v3-sufficiency.json is written")
    return {"windows": len(manifest["items"]), "verdicts": counts, "consistency": agreed,
            "rejudged": [r["batch"] for r in log]}


# ---------------------------------------------------------------------------------------------------- golden: keys
#
# PLAN.md, "Keys and references" (PLAN.md:496-538): a golden question's reference is its grade-2 sections on
# golden/v3.yaml's final labels, by the pilot's rule (reference_for, which stays as frozen): kept in priority order
# while they fit under 20,000 characters (the target; then the sections the chain's 4.8k windows,
# annotations4.CHAIN_WINDOWS, deliver, by the largest share one holds, then by how many deliver it; then the rest
# in document order), and shown in document order. Its key is written by golden/prompts/v3-keys.md, word for word,
# from the question and the reference alone, and checked by the pilot's key rules (check_key). The keys come last
# of freeze point 2's inputs, in the plan's order (PLAN.md:413-416, 1378-1379), as the pilot's keys followed its
# merged labels and S (PLAN.md:124-136): golden-keys and golden-merge-keys refuse until the pool is closed and S
# is merged. Where the plan leaves the rule open: a key batch holds whole questions in id order and closes at
# KEY_BATCH_CHARS characters of reference; the cap's list names every section the cap removes (PLAN.md:514-515),
# those no chain window delivers too, at 0 and 0.0, after the delivered ones and in document order, where the
# rule's priority puts them; and the trim fallback (PLAN.md:525-530) puts a question whose batch, judged again,
# still finds no fact in every section, alone into a worksheet of its own at each trim from 1 up to its --trim,
# while its batch-mates keep their keys. The key at the question's own trim counts; one at a lower trim is set
# aside, held to every other key rule, and allowed only while no fact holds in every section of that reference.

KEY_PROMPT = "v3-keys.md"
KEY_BATCH_CHARS = 60_000  # a key batch closes once its references hold at least this many characters
KEY_RUN_KEYS = ("label", "agent_id", "model", "prompt_sha256", "nuggets")  # one returned key worksheet run
KEY_ENTRY_KEYS = ("id", "nuggets")  # one question's key, as the prompt asks for it
NUGGET_KEYS = ("text", "essential", "alternatives", "quotes")  # one nugget, as the prompt asks for it
FP2_KEY_FILES = ("../golden/v3-keys.json", "../golden/v3-provenance.json")
_K_MANIFEST_KEYS = ("base_labels_sha256", "corpus_fingerprint", "judge_model", "prompt", "trims", "references",
                    "worksheets")
_K_PART_KEYS = ("worksheets", "references", "trims")  # the keys' part of v3-provenance.json (PLAN.md:416)
_REFERENCE_KEYS = ("kept", "removed_by_cap", "trim_dropped")  # a question's reference, as the manifest holds it
_SHEET_KEYS = ("id", "question", "reference")  # a key worksheet entry, as the prompt describes it
_SECTION_KEYS = ("id", "heading", "text")  # one reference section of an entry
_ESSENTIAL_GAP = re.compile(r"essential nugget \d+ isn't quoted from every section: ")  # check_key's message


def s_merged(provenance: Mapping, golden: Path) -> None:
    """The keys come after S, in the plan's order (PLAN.md:413-416): refused until v3-provenance.json records S.
    The S merge writes golden/v3-sufficiency.json first, then v3-provenance.json."""
    if s_part(provenance):
        return
    if (golden / "v3-sufficiency.json").exists():
        raise AnnotationError("golden/v3-sufficiency.json is written but v3-provenance.json records no S: the S merge "
                              "stopped between its two writes. Merge S again (golden-merge-sufficiency with the same "
                              "manifest and runs); its worksheets need no new run")
    raise AnnotationError("the keys come after S, in the plan's order: build and merge S first "
                          "(golden-sufficiency, then golden-merge-sufficiency)")


def chain_shares(q: Question, labels: Mapping[str, int], windows: Windows,
                 index: SectionIndex) -> dict[str, tuple[int, float]]:
    """For each grade-2 section of `q`: how many of the chain's 4.8k windows (CHAIN_WINDOWS) deliver any of it, and
    the largest share of it one holds (delivered_shares, the pilot's measure). Each window is built as generation
    builds it; none of the three depends on the labels."""
    answering = sorted(loc for loc, g in labels.items() if g == 2)
    return delivered_shares([windows.window(CONDITIONS[c], q.text) for c in CHAIN_WINDOWS], answering, index)


def shown_share(windows: int, share: float) -> float:
    """A share as the files show it: rounded to 6 places (evaluate._rounded), and never below 0.000001 for a
    section a window delivers, so `windows` is 0 exactly when `largest_share` is 0.0."""
    return max(_rounded(share), 1e-6) if windows else 0.0


def golden_reference(q: Question, labels: Mapping[str, int], shares: Mapping[str, tuple[int, float]], by_id,
                     index: SectionIndex, trim: int = 0) -> tuple[list[dict], dict]:
    """`q`'s reference at `trim`: the sections reference_for keeps, in document order, and the record the manifest
    holds, {kept, removed_by_cap, trim_dropped}.

    reference_for lists only the delivered sections the cap removes; `removed_by_cap` lists every one, in the
    priority order the rule considered them: the delivered ones as reference_for lists them, then the ones no chain
    window delivers, at 0 and 0.0, in document order (their share and count are 0, so the priority puts them
    last). `trim_dropped` holds what the trim fallback dropped, in priority order, which the cap's list leaves out.
    """
    try:
        kept, removed = reference_for(dict(labels), q.target, dict(shares), by_id, index, trim)
    except AnnotationError as e:
        raise AnnotationError(f"{q.id}: {e}") from None
    dropped = [r["location"] for r in removed if r.get("trimmed")]
    capped = [r["location"] for r in removed if not r.get("trimmed")]
    held = {sec["location"] for sec in kept} | set(dropped) | set(capped)
    unseen = sorted((loc for loc, g in labels.items() if g == 2 and loc not in held),
                    key=lambda loc: (index.get(loc).doc_id, index.get(loc).start))
    counted = {loc: shares.get(loc, (0, 0.0)) for loc in capped + unseen}
    return kept, {"kept": [sec["location"] for sec in kept], "trim_dropped": dropped,
                  "removed_by_cap": [{"location": loc, "windows": n, "largest_share": shown_share(n, share)}
                                     for loc, (n, share) in counted.items()]}


def key_entry(q: Question, kept: Sequence[Mapping]) -> dict:
    """One question as a key worksheet shows it, as the pilot's did (golden/prompts/v3-keys.md:4): its id, the
    question, and its reference sections R1, R2, ... in document order, each with its heading path and whole text.
    Nothing says which section is the target, what the cap removed, or whether the reference was trimmed."""
    return {"id": q.id, "question": q.text,
            "reference": [{"id": f"R{i}", "heading": sec["heading"], "text": sec["text"]}
                          for i, sec in enumerate(kept, start=1)]}


def key_sheets(questions: Sequence[Question], labels: Mapping[str, Mapping[str, int]], windows: Windows, by_id,
               index: SectionIndex, trims: Mapping[str, int]) -> tuple[list[dict], dict[str, dict]]:
    """The key worksheets as [{label, questions, trim, entries}], and each question's reference record at its own
    trim. Every question sits in a batch at trim 0 (whole questions in id order, a batch closing once its references
    hold KEY_BATCH_CHARS characters); a trimmed one also sits alone in a worksheet at each trim from 1 to its own,
    after the batches, by trim and then question. Where the plan leaves the labels open: the batches are numbered
    from 1, and the worksheet of the n-th question (in id order) at trim t is number B + (t - 1) * Q + n, B batches
    and Q questions, whether or not the others are trimmed. So a worksheet keeps its label, and a run judged for it
    stays its run, whatever trims a later golden-keys adds."""
    shown: dict[tuple[str, int], list[dict]] = {}
    final: dict[str, dict] = {}
    for q in sorted(questions, key=lambda q: q.id):
        judged = labels.get(q.id, {})
        shares = chain_shares(q, judged, windows, index)
        for t in range(trims.get(q.id, 0) + 1):
            shown[(q.id, t)], final[q.id] = golden_reference(q, judged, shares, by_id, index, t)
    by_q = {q.id: q for q in questions}
    sizes = {qid: sum(len(sec["text"]) for sec in kept) for (qid, t), kept in shown.items() if t == 0}
    batches = whole_batches(sizes, KEY_BATCH_CHARS)
    place = {qid: n for n, qid in enumerate(sorted(by_q), start=1)}
    plan = [(k, qids, 0) for k, qids in enumerate(batches, start=1)]
    plan += [(len(batches) + (t - 1) * len(by_q) + place[qid], [qid], t)
             for t, qid in sorted((t, qid) for qid, t in shown if t)]
    return [{"label": f"keys-{k:02d}", "questions": qids, "trim": t,
             "entries": [key_entry(by_q[qid], shown[(qid, t)]) for qid in qids]} for k, qids, t in plan], final


def parse_trims(values: Sequence[str]) -> dict[str, int]:
    """--trim QID=N, once per question: QID's reference drops the last N kept sections of its priority order."""
    trims: dict[str, int] = {}
    for value in values:
        qid, _, n = value.partition("=")
        if not re.fullmatch(r"[1-9][0-9]*", n):
            raise AnnotationError(f"--trim takes QID=N with N 1 or more, such as q017=1, not {value!r}")
        if qid in trims:
            raise AnnotationError(f"--trim gives {qid} twice: give each question its trim once")
        trims[qid] = int(n)
    return trims


def cmd_golden_keys(out: Path, trims: Mapping[str, int] | None = None, golden: Path | None = None,
                    corpus: PoolCorpus | None = None) -> dict:
    """Write the key worksheets and their manifest into `out`, an empty folder outside the project."""
    golden = golden or GOLDEN
    trims = dict(trims or {})
    out = outside_project(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise AnnotationError(f"{out} isn't an empty folder: give the key worksheets a new one")
    refuse_if_frozen("generation", FP2_KEY_FILES[0])
    v2 = _load(golden / "v2.yaml")
    labels = closed_labels(v2, golden)
    s_merged(read_provenance(golden), golden)
    v3 = _load(golden / "v3.yaml")
    ids = {q.id for q in v3.questions}
    bad = [f"{qid}={n!r}" for qid, n in sorted(trims.items()) if qid not in ids or type(n) is not int or n < 1]
    if bad:
        raise AnnotationError(f"--trim takes a golden question and a trim of 1 or more, not {', '.join(bad)}")
    corpus = corpus or pool_corpus()
    mismatch = check_against_corpus(v3, corpus.lock, corpus.index)
    if mismatch:
        raise AnnotationError("golden/v3.yaml doesn't match the pinned corpus:\n  " + "\n  ".join(mismatch[:25]))
    sheets, references = key_sheets(v3.questions, labels, corpus.windows, corpus.by_id, corpus.index, trims)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for s in sheets:
        info = write_worksheet(out / s["label"], s["entries"])  # alone in its folder
        written.append(info | {"questions": s["questions"], "trim": s["trim"],
                               "instruction": instruction(KEY_PROMPT, Path(info["path"]))})
    manifest = {"base_labels_sha256": labels_sha256(labels), "corpus_fingerprint": corpus.lock.fingerprint,
                "judge_model": JUDGE_MODEL, "prompt": {"name": KEY_PROMPT, "sha256": sha256_of(PROMPTS / KEY_PROMPT)},
                "trims": dict(sorted(trims.items())), "references": references,
                "worksheets": written}  # what the cap removed and each worksheet's trim stay here, never shown
    write_pretty(out / "keys-manifest.json", manifest)
    capped = sum(1 for r in references.values() if r["removed_by_cap"])
    print(f"keys: {len(references)} question(s) ({capped} cut by the cap, {len(trims)} trimmed) in {len(written)} "
          f"worksheet(s) in {out}. Judge each with its instruction (keys-manifest.json) by {JUDGE_MODEL}, then:\n"
          f"  golden-merge-keys --manifest {out / 'keys-manifest.json'} --nuggets <runs>")
    return manifest


def _key_shape(key: Mapping) -> list[str]:
    """Problems with a key's form, as the prompt asks for it (golden/prompts/v3-keys.md:9): a list of nuggets, each
    a text, essential true or false, alternatives (non-empty texts, [] for none) and quotes, each {section, quote}
    in text. check_key reads a key only in this form."""
    nuggets = key["nuggets"]
    if not isinstance(nuggets, list):
        return ["nuggets must be a list of {text, essential, alternatives, quotes}"]
    problems = []
    for n, nugget in enumerate(nuggets, start=1):
        if not isinstance(nugget, dict) or set(nugget) != set(NUGGET_KEYS):
            problems.append(f"nugget {n} isn't {{text, essential, alternatives, quotes}}")
            continue
        if not isinstance(nugget["text"], str) or not nugget["text"].strip():
            problems.append(f"nugget {n}: its text must be non-empty text")
        if not isinstance(nugget["essential"], bool):
            problems.append(f"nugget {n}: essential must be true or false")
        alternatives = nugget["alternatives"]
        if not isinstance(alternatives, list) or not all(isinstance(a, str) and a.strip() for a in alternatives):
            problems.append(f"nugget {n}: alternatives must be a list of non-empty texts ([] for none)")
        quotes = nugget["quotes"]
        if not isinstance(quotes, list) or not all(isinstance(x, dict) and set(x) == {"section", "quote"}
                                                   and all(isinstance(v, str) for v in x.values()) for x in quotes):
            problems.append(f"nugget {n}: quotes must be a list of {{section, quote}} in text")
    return problems


def _same_nuggets(key: Mapping) -> list[str]:
    """Nuggets that repeat an earlier nugget of the key: a key holds 2-5 nuggets, the facts an answer should convey
    (PLAN.md:519, golden/prompts/v3-keys.md:6), so no two share their text, whitespace and case aside."""
    texts = [" ".join(n["text"].split()).casefold() for n in key["nuggets"]]
    return [f"nugget {j}: the same text as nugget {texts.index(t) + 1}" for j, t in enumerate(texts, start=1)
            if texts.index(t) + 1 < j]


def _everywhere(key: Mapping, reference: Sequence[Mapping]) -> int | None:
    """The first nugget with a quote holding in every section of `reference` (an alternative's wording counts), or
    None: a fact stated in every section, so the reference needs no trim (PLAN.md:525-530)."""
    texts = {f"R{i}": sec["text"] for i, sec in enumerate(reference, start=1)}
    for n, nugget in enumerate(key["nuggets"], start=1):
        if {x["section"] for x in nugget["quotes"]
                if x["section"] in texts and quote_holds(x["quote"], texts[x["section"]])} == set(texts):
            return n
    return None


def check_key_run(run: object, shown: Mapping[str, Sequence[Mapping]], trim: int, aside: Collection[str],
                  prompt_sha256: str, every: bool = False) -> list[str]:
    """Problems with one returned key worksheet, whose entries showed `shown` ({question: reference}) at `trim`.

    The run's record names its agent, the judge model and the frozen prompt its instruction was built from; every
    question gets one key, in the prompt's form (_key_shape), that passes the pilot's key rules (check_key, which
    stays as frozen: 2-5 nuggets, 1-3 of them essential, each nugget quoted, every quote holding in the section it
    names, an essential nugget quoted from every section) and has no two nuggets alike (_same_nuggets). A key quote
    may run to any length: check_key doesn't cap one, and neither does this check nor verify.

    A key in `aside` is set aside: a later worksheet holds its question at a higher trim, and that key counts. It is
    let off the one rule the trim answers, an essential nugget quoted from every section, and fails if any nugget
    holds in every section: that reference needs no trim. With `every`, it is held to every rule all the same: the
    run's problems in full, as settle_runs's `strict` lists them.
    """
    problems = run_envelope(run, KEY_RUN_KEYS, KEY_PROMPT, prompt_sha256)
    if not isinstance(run, dict):
        return problems
    keys = run.get("nuggets")
    if not isinstance(keys, list):
        return problems + ["nuggets must be a list of keys, each {id, nuggets}"]
    seen: set[str] = set()
    for n, key in enumerate(keys, start=1):
        if not isinstance(key, dict) or set(key) != set(KEY_ENTRY_KEYS) or not isinstance(key["id"], str):
            problems.append(f"key #{n} isn't {{id, nuggets}} with text for id")
            continue
        qid = key["id"]
        if qid not in shown:
            problems.append(f"unexpected key {qid}")
        elif qid in seen:
            problems.append(f"two keys for {qid}")
        elif form := _key_shape(key):
            problems += [f"{qid}: {p}" for p in form]
        else:
            found = check_key(key, list(shown[qid])) + _same_nuggets(key)
            if qid in aside and not every:
                found = [p for p in found if not _ESSENTIAL_GAP.match(p)]
            if qid in aside and (fact := _everywhere(key, shown[qid])) is not None:
                again = f"with --trim {qid}={trim}" if trim else f"without --trim {qid}"
                found.append(f"nugget {fact} holds in every section, so this reference needs no trim: build the key "
                             f"worksheets again {again}")
            problems += [f"{qid}: {p}" for p in found]
        seen.add(qid)
    return problems + [f"{qid}: no key" for qid in shown if qid not in seen]


def _removed_ok(r: object) -> bool:
    """One entry of the cap's list: a location, how many chain windows deliver it, and the largest share, rounded,
    0 exactly when the count is."""
    return (isinstance(r, dict) and set(r) == {"location", "windows", "largest_share"}
            and isinstance(r["location"], str) and type(r["windows"]) is int and 0 <= r["windows"] <= len(CHAIN_WINDOWS)
            and type(r["largest_share"]) in (int, float) and 0 <= r["largest_share"] <= 1
            and round(r["largest_share"], 6) == r["largest_share"] and (r["windows"] == 0) == (r["largest_share"] == 0))


def _reference_ok(r: object) -> bool:
    return (isinstance(r, dict) and set(r) == set(_REFERENCE_KEYS) and isinstance(r["kept"], list) and bool(r["kept"])
            and isinstance(r["trim_dropped"], list) and all(isinstance(x, str) for x in r["kept"] + r["trim_dropped"])
            and isinstance(r["removed_by_cap"], list) and all(_removed_ok(x) for x in r["removed_by_cap"]))


def _check_keys_manifest(manifest: object, path: Path) -> list[str]:
    """Problems with the keys' manifest, as golden-keys wrote it."""
    if not isinstance(manifest, dict) or set(manifest) != set(_K_MANIFEST_KEYS):
        return [f"{path} isn't a key manifest; build the key worksheets with golden-keys"]
    trims, refs, sheets = manifest["trims"], manifest["references"], manifest["worksheets"]
    if not isinstance(trims, dict) or not all(type(n) is int and n >= 1 for n in trims.values()):
        return ["trims must map questions to a trim of 1 or more"]
    if not isinstance(refs, dict) or not all(_reference_ok(r) for r in refs.values()):
        return ["references must be {question: {kept, removed_by_cap: [{location, windows, largest_share}], "
                "trim_dropped}}, each share rounded and 0 exactly when no window delivers the section"]
    if not isinstance(sheets, list) or not all(
            isinstance(s, dict) and {"label", "path", "sha256", "entries", "questions", "trim"} <= set(s)
            and all(isinstance(s[key], str) for key in ("label", "path", "sha256")) and type(s["entries"]) is int
            and type(s["trim"]) is int and s["trim"] >= 0
            and isinstance(s["questions"], list) and all(isinstance(q, str) for q in s["questions"]) for s in sheets):
        return ["worksheets must be [{label, path, sha256, entries, questions, trim, ...}]"]
    problems = []
    if not set(trims) <= set(refs):
        problems.append("trims names a question with no reference")
    problems += [f"{qid}: trim_dropped must list the {trims.get(qid, 0)} section(s) its trim drops"
                 for qid, r in sorted(refs.items()) if len(r["trim_dropped"]) != trims.get(qid, 0)]
    placed = [(qid, s["trim"]) for s in sheets for qid in s["questions"]]
    if len(placed) != len(set(placed)) or set(placed) != {(q, t) for q in refs for t in range(trims.get(q, 0) + 1)}:
        problems.append("each question must sit in one worksheet at trim 0, and a trimmed one in one more at each "
                        "trim up to its own")
    problems += [f"{s['label']}: a trim worksheet holds one question alone" for s in sheets
                 if s["trim"] and len(s["questions"]) != 1]
    if len({s["label"] for s in sheets}) != len(sheets):
        problems.append("a worksheet label is used twice")
    problems += [f"{s['label']}: entries must count its questions" for s in sheets
                 if s["entries"] != len(s["questions"])]
    return problems


def _keys_scope(refs: Mapping[str, Mapping], questions: Sequence[Question],
                labels: Mapping[str, Mapping[str, int]]) -> list[str]:
    """Problems with which references the manifest holds: one for each golden question and nothing else, keeping
    its target, and parting its grade-2 sections on golden/v3.yaml into kept, removed by the cap and dropped by
    the trim, each once."""
    ids = {q.id for q in questions}
    problems = [f"{qid}: no reference" for qid in sorted(ids - set(refs))]
    problems += [f"{qid}: not a golden question" for qid in sorted(set(refs) - ids)]
    for q in sorted(questions, key=lambda q: q.id):
        r = refs.get(q.id)
        if r is None:
            continue
        listed = [*r["kept"], *(x["location"] for x in r["removed_by_cap"]), *r["trim_dropped"]]
        if q.target not in r["kept"]:
            problems.append(f"{q.id}: the reference must keep the target, {q.target}")
        if sorted(listed) != sorted(loc for loc, g in labels.get(q.id, {}).items() if g == 2):
            problems.append(f"{q.id}: kept, removed_by_cap and trim_dropped must part its grade-2 sections, each once")
    return problems


def _sheet_entry_ok(entry: object) -> bool:
    return (isinstance(entry, dict) and set(entry) == set(_SHEET_KEYS) and isinstance(entry["id"], str)
            and isinstance(entry["question"], str) and isinstance(entry["reference"], list)
            and all(isinstance(sec, dict) and set(sec) == set(_SECTION_KEYS)
                    and all(isinstance(v, str) for v in sec.values()) and sec["id"] == f"R{i}"
                    for i, sec in enumerate(entry["reference"], start=1)))


def _keys_sheet_problems(manifest: Mapping, texts: Mapping[str, str]
                         ) -> tuple[list[str], dict[str, dict[str, list[dict]]]]:
    """Problems with the worksheets on disk: each unchanged since it was written, holding the manifest's questions
    in order, each asking its question with as many reference sections as its trim leaves. Returns the problems
    and what each worksheet showed, {label: {question: reference}}."""
    problems: list[str] = []
    shown: dict[str, dict[str, list[dict]]] = {}
    refs, trims = manifest["references"], manifest["trims"]
    for s in manifest["worksheets"]:
        path = Path(s["path"])
        if not path.is_file() or sha256_of(path) != s["sha256"]:
            problems.append(f"{s['label']}: the worksheet is missing or changed after it was written")
            continue
        entries = _read_json(path, "the worksheet")
        if not isinstance(entries, list) or not all(_sheet_entry_ok(e) for e in entries) \
                or [e["id"] for e in entries] != s["questions"]:
            problems.append(f"{s['label']}: its entries aren't the manifest's questions")
            continue
        for e in entries:
            size = len(refs[e["id"]]["kept"]) + trims.get(e["id"], 0) - s["trim"]
            if e["question"] != texts.get(e["id"]):
                problems.append(f"{s['label']}: {e['id']} asks another question than golden/v3.yaml's")
            elif len(e["reference"]) != size:
                problems.append(f"{s['label']}: {e['id']}'s reference isn't the {size} section(s) its trim leaves")
        shown[s["label"]] = {e["id"]: e["reference"] for e in entries}
    return problems, shown


def k_part(provenance: Mapping) -> dict:
    """The keys' part of v3-provenance.json, {worksheets, references, trims}, or {} before the keys are merged."""
    part = provenance.get("keys", {})
    if part == {}:
        return {}
    if not isinstance(part, dict) or set(part) != set(_K_PART_KEYS) or not all(
            isinstance(part[key], dict) for key in _K_PART_KEYS):
        raise AnnotationError("v3-provenance.json's keys part is malformed: restore it from origin/main")
    return part


def keys_data(manifest: Mapping, runs: Mapping[str, Mapping], prompt_sha256: str) -> dict:
    """golden/v3-keys.json, the answer keys and their reference lists (PLAN.md:415, 496-538): each question's key
    from the worksheet that holds it at its own trim, its nuggets numbered N1, N2, ... in order; its reference's
    locations in document order (R<i> is a section's position); its trim; and what the cap removed. Then the
    questions whose essential nuggets rest on alternatives and those whose reference was trimmed (PLAN.md:536-537)."""
    trims = manifest["trims"]
    keys = {}
    for s in manifest["worksheets"]:
        for key in runs[s["label"]]["nuggets"]:
            qid = key["id"]
            if s["trim"] != trims.get(qid, 0):
                continue  # set aside: another worksheet holds the question at its own trim
            ref = manifest["references"][qid]
            keys[qid] = {"nuggets": [{"id": f"N{i}", "text": n["text"], "essential": n["essential"],
                                      "alternatives": list(n["alternatives"]),
                                      "quotes": [{"section": x["section"], "quote": x["quote"]} for x in n["quotes"]]}
                                     for i, n in enumerate(key["nuggets"], start=1)],
                         "reference": list(ref["kept"]), "trimmed": trims.get(qid, 0),
                         "removed_by_cap": [dict(r) for r in ref["removed_by_cap"]]}
    rest = sorted(qid for qid, k in keys.items() if any(n["essential"] and n["alternatives"] for n in k["nuggets"]))
    return {"provenance": {"judge_model": JUDGE_MODEL, "plan_sha256": sha256_of(STAGE / "PLAN.md"),
                           "prompt": prompt_sha256, "worksheets": [s["label"] for s in manifest["worksheets"]],
                           "trims": dict(trims)},
            "keys": keys, "rest_on_alternatives": rest, "trimmed": sorted(trims)}


def keys_provenance(provenance: Mapping, manifest: Mapping, runs: Mapping[str, Mapping], log: Sequence[dict],
                    prompt_sha256: str) -> dict:
    """v3-provenance.json (PLAN.md:416) with the keys' part rewritten: each worksheet's questions; each question's
    reference, the sections kept, those the cap removed and those the trim dropped; the trims; each worksheet's
    SHA-256, prompt SHA-256 and agent; and the re-judge log. Every other part is kept as it was; an earlier keys
    merge's worksheets and re-judges are replaced."""
    earlier = k_part(provenance).get("worksheets", {})
    out = dict(provenance)
    out.update({"plan_sha256": sha256_of(STAGE / "PLAN.md"), "annotations_sha256": sha256_of(Path(__file__).resolve()),
                "corpus_fingerprint": manifest["corpus_fingerprint"], "judge_model": JUDGE_MODEL,
                "prompts": {**provenance.get("prompts", {}), KEY_PROMPT: prompt_sha256},
                "keys": {"worksheets": {s["label"]: list(s["questions"]) for s in manifest["worksheets"]},
                         "references": {qid: {"kept": list(r["kept"]),
                                              "removed": [x["location"] for x in r["removed_by_cap"]],
                                              "trim_dropped": list(r["trim_dropped"])}
                                        for qid, r in manifest["references"].items()},
                         "trims": dict(manifest["trims"])}})
    out["worksheets"], out["rejudged"] = runs_recorded(provenance, earlier, manifest["worksheets"], runs, log,
                                                       prompt_sha256)
    return out


def _untried_trims(sheets: Mapping[str, Mapping], trims: Mapping[str, int], log: Sequence[Mapping],
                   check: Callable[[str, object, bool], list[str]]) -> list[str]:
    """The trim fallback comes only after its batch was judged again (PLAN.md:525-530): each trimmed question's
    batch at trim 0 was judged again, whole, after a run (a first run the log holds) whose key for that question
    left an essential nugget unquoted in some section. `check(label, run, every)` validates a batch's run."""
    problems = []
    for qid in sorted(trims):
        batch = next((label for label, s in sheets.items() if s["trim"] == 0 and qid in s["questions"]), None)
        if batch is not None and not any(
                r["batch"] == batch and any(p.startswith(f"{qid}: essential nugget ")
                                            for p in check(batch, r["first_run"], True)) for r in log):
            problems.append(f"{qid} is trimmed, but {batch} wasn't judged again (whole) after a run whose key for "
                            f"{qid} found no fact in every section: judge it again once, pass it with --rejudged, and "
                            "trim only a key that still finds none")
    return problems


def cmd_golden_merge_keys(manifest_path: Path, nuggets_path: Path, rejudged_paths: Sequence[Path] = (),
                          golden: Path | None = None) -> dict:
    """Check the key worksheets' returned runs, then write golden/v3-keys.json and the keys' part of
    v3-provenance.json.

    Each question's key comes from the worksheet that holds it at its own trim. The merge reads nothing it wrote
    before, so merging again (after a re-judge, a new trim, or a merge stopped between its two writes) replaces both.
    """
    golden = golden or GOLDEN
    manifest = _read_json(manifest_path, "the manifest")
    problems = _check_keys_manifest(manifest, manifest_path)
    if problems:
        raise AnnotationError("not merged: " + "; ".join(problems))
    v2 = _load(golden / "v2.yaml")
    labels = closed_labels(v2, golden)
    provenance = read_provenance(golden)
    s_merged(provenance, golden)
    k_part(provenance)
    if manifest["base_labels_sha256"] != labels_sha256(labels):
        raise AnnotationError("these references were built on other labels than golden/v3.yaml's: build the key "
                              "worksheets again with golden-keys")
    if manifest["corpus_fingerprint"] != v2.corpus_fingerprint:
        raise AnnotationError("these references were built on another corpus than golden/v2.yaml was labelled on")
    prompt_sha = sha256_of(PROMPTS / KEY_PROMPT)
    if manifest["judge_model"] != JUDGE_MODEL or manifest["prompt"] != {"name": KEY_PROMPT, "sha256": prompt_sha}:
        raise AnnotationError(f"these worksheets weren't built for {JUDGE_MODEL} with the frozen {KEY_PROMPT}: restore "
                              "the prompt from git and build the key worksheets again")
    problems = _keys_scope(manifest["references"], v2.questions, labels)
    if problems:
        raise AnnotationError("not merged: the manifest doesn't hold the golden references; build the key worksheets "
                              "again with golden-keys:\n  " + "\n  ".join(problems[:25]))
    problems, shown = _keys_sheet_problems(manifest, {q.id: q.text for q in v2.questions})
    if problems:
        raise AnnotationError("not merged: the worksheets aren't the ones the manifest names; build them again with "
                              "golden-keys, which writes the same ones:\n  " + "\n  ".join(problems))
    sheets = {s["label"]: s for s in manifest["worksheets"]}
    trims = manifest["trims"]
    aside = {label: {qid for qid in s["questions"] if s["trim"] < trims.get(qid, 0)} for label, s in sheets.items()}

    def check(label: str, run: object, every: bool = False) -> list[str]:
        return check_key_run(run, shown[label], sheets[label]["trim"], aside[label], prompt_sha, every)

    returned = _runs(nuggets_path, "the returned runs", KEY_RUN_KEYS)
    again = [_runs(p, "the re-judged runs", KEY_RUN_KEYS) for p in rejudged_paths]
    runs, log, problems = settle_runs(list(sheets), returned, again, check, "this manifest", "--nuggets",
                                      strict=lambda label, run: check(label, run, every=True),
                                      taken=agents_taken(provenance, {*k_part(provenance).get("worksheets", {}),
                                                                      *sheets}))
    problems = problems or _untried_trims(sheets, trims, log, check)
    if problems:
        raise AnnotationError("not merged; judge these batches again (whole) and pass them with --rejudged; where a "
                              "batch judged again still finds no fact in every section of a reference, build the key "
                              "worksheets again with --trim:\n  " + "\n  ".join(problems))
    refuse_fp2_change(*FP2_KEY_FILES)
    data = keys_data(manifest, runs, prompt_sha)
    write_pretty(golden / "v3-keys.json", data, check=load_keys)
    write_pretty(golden / "v3-provenance.json", keys_provenance(provenance, manifest, runs, log, prompt_sha))
    capped = sum(1 for k in data["keys"].values() if k["removed_by_cap"])
    print(f"keys merged: {len(data['keys'])} question(s), {len(data['rest_on_alternatives'])} resting on "
          f"alternatives, {len(data['trimmed'])} trimmed and {capped} cut by the cap. golden/v3-keys.json is written")
    return {"keys": len(data["keys"]), "rest_on_alternatives": data["rest_on_alternatives"],
            "trimmed": data["trimmed"], "rejudged": [r["batch"] for r in log]}


# ---------------------------------------------------------------------------------------------------- golden: verify
#
# PLAN.md:433: `annotate verify` "recomputes every draw and checks every committed file", and the files written after
# the answers are each checked by it too (PLAN.md:418-425). It reads no key, calls no model and writes nothing. On the
# pinned corpus and golden/v2.yaml it rebuilds what each merge recorded and compares: every pool round, the rule's draw
# on the labels before it, so the empty last round shows the pool closed (PLAN.md:437-443); S's windows on v3.yaml's
# labels, the masked ones exactly where they exist, the 20 repeats and the consistency figure, with every quote inside
# one block of its recomputed window (PLAN.md:466-494); each reference by the cap rule at its trim, what the cap
# removed, and every key by the pilot's key rules, check_key (PLAN.md:496-538). Every worksheet is rebuilt in memory and
# its SHA-256 compared with the one v3-provenance.json records, which also names the frozen plan, this module, the
# prompts and the corpus, one agent per worksheet, and each re-judge's first run, whole (PLAN.md:124-126, 427-432).
# v3-provenance.json is the record of every model run (PLAN.md:416): each worksheet's record holds the run its merge
# took, whole, which verify holds to the record (its SHA-256, label, agent and prompt, and the judge model) and to its
# merge's own check, rebuilt; from those runs it rebuilds v3.yaml's pool grades, v3-sufficiency.json and v3-keys.json
# with the merges' own builders, and each must match byte for byte. The pilot's annotation files are freeze point 1's
# (PLAN.md:124-143): as at its commit, which pilot/REPORT.json records (PLAN.md:1372-1375), and as on origin/main, read
# once the local origin/main is checked against GitHub (PLAN.md:1414-1420); v2.yaml stays as origin/main holds it
# (PLAN.md:411). Freeze point 4's files, which no command here writes yet, are checked once they exist, on what needs no
# sealed store: their readers and provenance, each keeping what origin/main holds, the top-up labelling only sections
# v3.yaml hasn't judged, and the reference check's file beside it.

FP1_ANNOTATIONS = ("pilot/questions.yaml", "pilot/labels.json", "pilot/sufficiency.json", "pilot/keys.json")
LATER_FILES = ("v3-cited.yaml", "v3-checks.json", "v3-rekeys.json")  # freeze point 4's golden files (PLAN.md:418-425)
SWAP_PROMPT = "v3-swap-check.md"
_PROVENANCE_KEYS = ("plan_sha256", "annotations_sha256", "corpus_fingerprint", "judge_model", "prompts", "pool",
                    "sufficiency", "keys", "worksheets", "rejudged")  # v3-provenance.json once every part is merged
_REJUDGED_KEYS = ("batch", "first_run", "first_run_sha256", "first_run_problems")  # a re-judge's record there
_PROMPT_OF = {"pool": POOL_PROMPT, "sufficiency": S_PROMPT, "keys": KEY_PROMPT}  # by a worksheet label's prefix
_CHECK_MAPS = ("confirmed", "cross_unit", "passage_sha256", "quotes")  # v3-checks.json's maps, keyed by candidate
_LISTED = 25  # problems a failed verify shows, as golden.load_golden shows them
_GONE = object()
_MERGE_ORDER = {"pool": 0, "sufficiency": 1, "keys": 2}  # the golden merges' order (PLAN.md:413-416)


class SheetRule(NamedTuple):
    """A worksheet as verify rebuilds it: the SHA-256 and the entries of the file its golden-* command writes, and
    its merge's check of a run returned for it, check(run, every) (`every` as check_key_run takes it)."""

    sha256: str
    entries: int
    check: Callable[[object, bool], list[str]]


Rebuilt = dict[str, "dict[str, SheetRule | None] | None"]  # kind -> {label: its rule}; None: unchecked
Rebuild = Callable[[Mapping[str, Mapping]], list[str]]  # a merged file against what its merge builds from {label: run}


@dataclass(frozen=True)
class GitFiles:
    """What verify reads from git, each path relative to Stage 4 ("../golden/..." for the golden set): a file's
    SHA-256 on origin/main (freeze.origin_sha256), and its bytes at a commit or ref; None where it isn't there.
    Tests pass their own, so they need neither git nor the network."""

    origin_sha256: Callable[[str], str | None]
    shown: Callable[[str, str], bytes | None]
    last_commit: Callable[[str], str | None]  # the last commit on origin/main that changed the file
    history: Callable[[str], list[str]]  # every commit on origin/main that changed the file, the last first


def git_files(stage: Path = STAGE) -> GitFiles:
    """The repository's. origin/main is read only once it is checked against GitHub (freeze.check_remote, which
    raises freeze.FreezeError when it can't be): the repository lives in iCloud Drive, where refs have been lost
    before (PLAN.md:1418-1420). A git that can't run at all is refused the same way."""
    import subprocess

    from raglab import freeze

    checked: list[bool] = []

    def remote() -> None:
        if not checked:
            try:
                freeze.check_remote(stage)
            except (OSError, subprocess.SubprocessError) as e:
                raise freeze.FreezeError(f"git couldn't run ({e}); check that git works here, then try again") from e
            checked.append(True)

    def origin_sha256(rel: str) -> str | None:
        remote()
        return freeze.origin_sha256(stage, rel)

    def shown(ref: str, rel: str) -> bytes | None:
        if ref.startswith("origin/"):
            remote()
        out = freeze._git(stage, "show", f"{ref}:{freeze._repo_path(stage, rel)}", text=False)
        return out.stdout if out.returncode == 0 else None

    def pathspec(rel: str) -> str:
        # git log reads a plain pathspec from its working directory, Stage 4; _repo_path's is the repository root's
        return ":(top)" + freeze._repo_path(stage, rel)

    def last_commit(rel: str) -> str | None:
        remote()
        out = freeze._git(stage, "log", "-1", "--format=%H", "origin/main", "--", pathspec(rel))
        commit = out.stdout.strip() if out.returncode == 0 else ""
        return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None

    def history(rel: str) -> list[str]:
        remote()
        out = freeze._git(stage, "log", "--format=%H", "origin/main", "--", pathspec(rel))
        return [c for c in out.stdout.split() if re.fullmatch(r"[0-9a-f]{40}", c)] if out.returncode == 0 else []

    return GitFiles(origin_sha256, shown, last_commit, history)


def recorded_fp1_commit() -> str:
    """Freeze point 1's commit, as pilot/REPORT.json records it (PLAN.md:1372-1375)."""
    report = _read_json(PILOT / "REPORT.json", "the pilot report")
    commit = report.get("fp1_commit") if isinstance(report, dict) else None
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise AnnotationError("pilot/REPORT.json records no freeze point 1 commit (fp1_commit, 40 hex digits): "
                              "restore it from origin/main")
    return commit


def _reading(read: Callable[[], object], problems: list[str]):
    """What `read` returns, or None with its refusal listed in `problems`: verify goes on with every other check."""
    try:
        return read()
    except (AnnotationError, AnnotationFileError, FileNotFoundError) as e:
        problems.append(str(e))
        return None


def _differ(rule: Iterable[object], recorded: Iterable[object]) -> str:
    """How a recorded list differs from the one the rule gives: how many of the rule's entries it lacks and how
    many it holds that the rule doesn't give, the first of each shown."""
    want = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in rule]
    have = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in recorded]
    lacks, extra = [x for x in want if x not in set(have)], [x for x in have if x not in set(want)]
    said = ([f"{len(lacks)} missing, such as {lacks[0]}"] if lacks else []) + (
        [f"{len(extra)} the rule doesn't give, such as {extra[0]}"] if extra else [])
    return "; ".join(said) or "the same entries in another order"


def _made_under(where: str, found: Mapping, prompt: str, plan: bool = True) -> list[str]:
    """The judge and frozen files a file's provenance names: claude-opus-5-5, the judge of every annotation worksheet
    (PLAN.md:430), and the SHA-256s of PLAN.md and of golden/prompts/<prompt>, its worksheets' prompt."""
    problems = []
    if found.get("judge_model") != JUDGE_MODEL:
        problems.append(f"{where}: judge_model isn't {JUDGE_MODEL}, the judge of every annotation worksheet")
    if plan and found.get("plan_sha256") != sha256_of(STAGE / "PLAN.md"):
        problems.append(f"{where}: plan_sha256 isn't PLAN.md's SHA-256: restore PLAN.md from origin/main (it is "
                        "frozen), or merge the file again")
    if found.get("prompt") != sha256_of(PROMPTS / prompt):
        problems.append(f"{where}: prompt isn't the SHA-256 of golden/prompts/{prompt}: restore the prompt from "
                        "origin/main (it is frozen), or merge the file again")
    return problems


def _rejudge_problems(where: str, logged: object, labels: Collection[str]) -> list[str]:
    """A re-judge log (PLAN.md:431-432): each entry a batch of `labels` judged again, with its first run whole, that
    run's SHA-256 (in the canonical JSON form) and the problems that failed it."""
    if not isinstance(logged, list):
        return [f"{where}: rejudged must be a list of {{{', '.join(_REJUDGED_KEYS)}}}"]
    problems = []
    for n, r in enumerate(logged, start=1):
        if not isinstance(r, dict) or set(r) != set(_REJUDGED_KEYS):
            problems.append(f"{where}: re-judge #{n} isn't {{{', '.join(_REJUDGED_KEYS)}}}")
            continue
        batch = r["batch"]
        if not isinstance(batch, str) or batch not in labels:
            problems.append(f"{where}: re-judge #{n} names {batch!r}, no worksheet it records")
        if not isinstance(r["first_run"], dict) or r["first_run"].get("label") != batch:
            problems.append(f"{where}: re-judge #{n} ({batch}) must log that batch's first run, whole")
        elif _run_sha256(r["first_run"]) != r["first_run_sha256"]:
            problems.append(f"{where}: re-judge #{n} ({batch}): first_run_sha256 isn't the SHA-256 of the first run it "
                            "logs, so the log changed after the merge: restore the file from origin/main")
        found = r["first_run_problems"]
        if not isinstance(found, list) or not found or not all(isinstance(p, str) for p in found):
            problems.append(f"{where}: re-judge #{n} ({batch}) lists no problem of its first run; only a batch that "
                            "failed is judged again")
    return problems


def _logged_runs(logged: object) -> list[dict]:
    """The re-judge log's entries that name a batch and log a run (_rejudge_problems lists any other)."""
    return [r for r in logged if isinstance(r, dict) and isinstance(r.get("batch"), str)
            and isinstance(r.get("first_run"), dict)] if isinstance(logged, list) else []


def _pool_rule(entries: list[dict], prompt_sha256: str) -> SheetRule:
    """A rebuilt pool worksheet: its file, and check_pool_run on the candidates it shows."""
    expected = {(e["id"], c["location"]) for e in entries for c in e["candidates"]}
    return SheetRule(worksheet_sha256(entries), len(entries),
                     lambda run, every: check_pool_run(run, expected, prompt_sha256))


def _s_rule(entries: list[dict], blocks: Mapping[str, Sequence[str]], prompt_sha256: str) -> SheetRule:
    """A rebuilt S worksheet: its file, and check_s_run on its windows' blocks (a repeat's are its window's)."""
    ids = [e["id"] for e in entries]
    return SheetRule(worksheet_sha256(entries), len(entries),
                     lambda run, every: check_s_run(run, ids, blocks, prompt_sha256))


def _key_rule(sheet: Mapping, trims: Mapping[str, int], prompt_sha256: str) -> SheetRule:
    """A rebuilt key worksheet: its file, and check_key_run on the references it shows at its trim, a question that
    another worksheet holds at a higher trim set aside, as golden-merge-keys checks it."""
    shown = {e["id"]: e["reference"] for e in sheet["entries"]}
    aside = {qid for qid in sheet["questions"] if sheet["trim"] < trims.get(qid, 0)}
    return SheetRule(worksheet_sha256(sheet["entries"]), len(sheet["entries"]),
                     lambda run, every: check_key_run(run, shown, sheet["trim"], aside, prompt_sha256, every))


def _run_problems(w: Mapping, rule: SheetRule | None) -> list[str]:
    """A worksheet's record against the run it holds, whole: run_sha256 the run's SHA-256 (the canonical JSON form),
    the run naming the record's label, agent and prompt, and the run passing its merge's own check, rebuilt (`rule`;
    None: not rebuilt, and why is listed already), which also holds it to claude-opus-5-5, the judge_model
    (run_envelope)."""
    label, run = w["label"], w["run"]
    problems = []
    if w["run_sha256"] != _run_sha256(run):
        problems.append(f"{label}'s run_sha256 isn't the SHA-256 of the run it records, so the record changed after "
                        "its merge")
    named = run if isinstance(run, dict) else {}
    differ = [key for key in ("label", "agent_id", "prompt_sha256") if named.get(key) != w[key]]
    if differ:
        problems.append(f"{label}'s run names another {' and '.join(differ)} than its record")
    if rule is not None:
        problems += [f"{label}'s run fails its merge's check: {p}" for p in rule.check(run, False)]
    return [f"v3-provenance.json: {p}" for p in problems]


def _as_built(name: str, merge: str, text: str, path: Path, built: Mapping[str, object],
              held: Mapping[str, object]) -> list[str]:
    """A merged file (`path`) against `text`, what its merge writes from the runs v3-provenance.json records, byte for
    byte. A mismatch names the first question whose part differs (`built`, `held`: {question: its part} in each), or
    says that none does."""
    if path.read_bytes() == text.encode("utf-8"):
        return []
    first = next((qid for qid in sorted(built.keys() | held.keys()) if built.get(qid, _GONE) != held.get(qid, _GONE)),
                 None)
    if first is None:
        return [f"{name} isn't byte for byte what {merge} writes from the runs v3-provenance.json records, though no "
                "question's part differs"]
    return [f"{name} isn't what {merge} writes from the runs v3-provenance.json records: {first} is the first question "
            "that differs"]


def _pool_built(v2: GoldenSet, v3: GoldenSet, golden: Path, runs: Mapping[str, Mapping]) -> list[str]:
    """golden/v3.yaml against what golden-merge-pool writes from every pool round's recorded runs: v2's labels plus
    each run's grades (pooled), in dump_golden's form (golden_text)."""
    additions: dict[str, dict[str, int]] = {}
    for run in runs.values():
        for g in run["graded"]:
            additions.setdefault(g["question"], {})[g["location"]] = g["grade"]
    data, _ = pooled(v2, additions)
    return _as_built("golden/v3.yaml", "golden-merge-pool", golden_text(data), golden / "v3.yaml",
                     {q["id"]: q for q in data["questions"]}, {q["id"]: q for q in v3.raw["questions"]})


def _s_by_question(suff: Mapping) -> dict[str, object]:
    """S's file by question: the verdicts on its windows and its repeats."""
    qids = set(suff["windows"]) | {r["question"] for r in suff["repeats"]}
    return {qid: (suff["windows"].get(qid), [r for r in suff["repeats"] if r["question"] == qid]) for qid in qids}


def _verify_built(files: Mapping[str, Rebuild], rebuilt: Rebuilt, runs: Mapping[str, Mapping]) -> list[str]:
    """Each merged file against what its merge writes from the runs v3-provenance.json records (`files`, by part),
    once every worksheet of its part records a run that holds (`runs`, _verify_provenance's, which holds only runs
    whose worksheet's rule was rebuilt): no file is rebuilt from a run that doesn't, whose problems are listed
    already."""
    problems: list[str] = []
    for kind, build in files.items():
        rules = rebuilt.get(kind)
        if rules is not None and rules.keys() <= runs.keys():
            problems += build({label: runs[label] for label in rules})
    return problems


def _verify_pool(v2: GoldenSet, v3: GoldenSet, golden: Path, corpus: PoolCorpus, rebuilt: Rebuilt,
                 files: dict[str, Rebuild]) -> tuple[list[str], dict]:
    """golden/v3.yaml (PLAN.md:413, 437-443): v2.yaml plus the recorded pool rounds' grades and nothing else; each
    round the rule's draw on the labels before it, its worksheets rebuilt into `rebuilt["pool"]`; the last round
    empty, which closed the pool; and the file what golden-merge-pool writes from the recorded runs
    (`files["pool"]`, _pool_built)."""
    try:
        rounds, _ = pool_state(v2, golden)
    except AnnotationError as e:
        rebuilt["pool"] = None  # no round can be drawn again on labels that aren't v2 plus the rounds
        return [str(e)], {}
    problems = []
    if not rounds or rounds[-1]["items"]:
        problems.append("golden/v3.yaml: the pool isn't closed: run golden-pool and golden-merge-pool until a round "
                        "finds nothing new, then build and merge S and the keys again")
    held = {q.id: dict(q.judgments) for q in v3.questions}
    additions: dict[str, dict[str, int]] = {}
    for r in rounds:
        for it in r["items"]:
            additions.setdefault(it["question"], {})[it["location"]] = held[it["question"]][it["location"]]
    data, added = pooled(v2, additions)
    if v3.raw != data:
        problems.append("golden/v3.yaml isn't v2.yaml plus the pool's grades: something besides the labels changed "
                        "(a question, the rubric, the corpus or another field). Merge the last round again "
                        "(golden-merge-pool), or restore it from origin/main")
    labels = {q.id: dict(q.judgments) for q in v2.questions}
    sheets: dict[str, SheetRule | None] = {}
    prompt = sha256_of(PROMPTS / POOL_PROMPT)
    first = 1
    for r in rounds:
        items = golden_pool(v2.questions, labels, corpus.windows, corpus.index)
        if items != r["items"]:
            problems.append(f"v3-provenance.json: pool round {r['round']} isn't the rule's draw on the labels before "
                            f"it ({_differ(items, r['items'])}): pool again from that round")
            sheets |= {label: None for label in r["worksheets"] if isinstance(label, str)}
        else:
            built = pool_sheets(v2.questions, labels, items, corpus.by_id, corpus.index, first)
            if [s["label"] for s in built] != r["worksheets"]:
                problems.append(f"v3-provenance.json: pool round {r['round']} names the worksheets {r['worksheets']}, "
                                f"but its items fill {[s['label'] for s in built]}")
            sheets |= {s["label"]: _pool_rule(s["entries"], prompt) for s in built}
        first += len(r["worksheets"])
        for it in r["items"]:
            labels[it["question"]][it["location"]] = held[it["question"]][it["location"]]
    rebuilt["pool"] = sheets
    files["pool"] = lambda runs: _pool_built(v2, v3, golden, runs)
    return problems, {"rounds": len(rounds), "grades": added}


def _s_file_problems(suff: Mapping, found: Sequence[Mapping], items: Mapping[str, Mapping[str, str]],
                     repeats: Mapping[str, str], questions: Collection[str]) -> list[str]:
    """v3-sufficiency.json on S's recomputed windows (`found`, s_windows): a verdict on each window and on nothing
    else, each yes or partly with its quote inside one block of the window (PLAN.md:476-480; the reader has checked
    the rest of each verdict), the repeats the drawn windows, and the consistency figure theirs."""
    problems = []
    windows = suff["windows"]
    pairs = {(w["question"], w["condition"]): w for w in found}
    for (qid, condition), w in pairs.items():
        verdict = windows.get(qid, {}).get(condition)
        if verdict is None:
            exists = ", which exists: hhr's 4.8k window holds a grade-2 section" if condition == MASKED else ""
            problems.append(f"v3-sufficiency.json: no verdict on {qid}'s {condition} window{exists}")
        elif verdict["answers"] != "no" and not any(quote_holds(verdict["quote"], b) for b in w["blocks"]):
            problems.append(f"v3-sufficiency.json: {qid} {condition}: the quote isn't inside one block of the window "
                            "the corpus gives (titles and heading lines don't count)")
    for qid in sorted(windows):
        if qid not in questions:
            problems.append(f"v3-sufficiency.json: {qid} isn't a question of golden/v3.yaml")
            continue
        problems += [f"v3-sufficiency.json: a verdict on {qid}'s {c} window, which doesn't exist: hhr's 4.8k window "
                     "holds no grade-2 section" for c in sorted(windows[qid]) if (qid, c) not in pairs]
    drawn = sorted((items[o]["question"], items[o]["condition"]) for o in repeats.values())
    listed = [(r["question"], r["condition"]) for r in suff["repeats"]]
    if listed != drawn:
        problems.append(f"v3-sufficiency.json: repeats must be the {len(drawn)} windows drawn by "
                        f"sha256(\"s-repeat:\" + window id), by question and condition ({_differ(drawn, listed)})")
    agree = sum(1 for r in suff["repeats"] if r["first"] == r["second"])
    if suff["consistency"] != {"n": len(drawn), "agree": agree}:
        problems.append(f"v3-sufficiency.json: consistency must be {{\"n\": {len(drawn)}, \"agree\": {agree}}}, the "
                        "windows judged twice and how many agree with their first verdict")
    return problems + _made_under("v3-sufficiency.json's provenance", suff["provenance"], S_PROMPT)


def _verify_s(v3: GoldenSet, suff: Mapping | None, part: Mapping, corpus: PoolCorpus, golden: Path, rebuilt: Rebuilt,
              files: dict[str, Rebuild]) -> tuple[list[str], dict]:
    """S (PLAN.md:414, 466-494), recomputed on v3.yaml's labels: its windows and their opaque ids, the masked ones
    only where hhr's 4.8k window holds a grade-2 section, the repeats and the worksheets, rebuilt into
    `rebuilt["sufficiency"]`, against S's part of v3-provenance.json; then v3-sufficiency.json on them, and the file
    what golden-merge-sufficiency writes from the recorded runs on those windows (`files["sufficiency"]`)."""
    labels = {q.id: dict(q.judgments) for q in v3.questions}
    found = s_windows(v3.questions, labels, corpus.windows, corpus.by_id, corpus.index)
    entries = {w["id"]: w["entry"] for w in found}
    items = {w["id"]: {"question": w["question"], "condition": w["condition"]} for w in found}
    repeats = {s_again_id(i): i for i in s_repeat_draw(list(entries))}
    if len(entries.keys() | repeats.keys()) != len(found) + len(repeats):
        rebuilt["sufficiency"] = None
        return ["S: two windows get the same opaque id on v3.yaml's labels, so no S could be built on them: lengthen "
                "the hash prefix in s_window_id and s_again_id, then build and merge S again"], {}
    entries |= {r: dict(entries[o], id=r) for r, o in repeats.items()}
    twin = repeats | {o: r for r, o in repeats.items()}
    batches = {f"sufficiency-{k:03d}": ids for k, ids in enumerate(s_batches(list(entries), twin), start=1)}
    blocks = {w["id"]: w["blocks"] for w in found}
    blocks |= {r: blocks[o] for r, o in repeats.items()}
    prompt = sha256_of(PROMPTS / S_PROMPT)
    rebuilt["sufficiency"] = {label: _s_rule([entries[i] for i in ids], blocks, prompt)
                              for label, ids in batches.items()}
    problems = []
    if not part:
        problems.append("v3-provenance.json records no S: merge it with golden-merge-sufficiency")
    for name, rule in (("items", items), ("repeats", repeats), ("worksheets", batches)) if part else ():
        if part[name] != rule:
            problems.append(f"v3-provenance.json: S's {name} aren't the ones the corpus gives on v3.yaml's labels "
                            f"({_differ(sorted(rule.items()), sorted(part[name].items()))}): build and merge S again")
    if suff is not None:
        problems += _s_file_problems(suff, found, items, repeats, {q.id for q in v3.questions})

        def built(runs: Mapping[str, Mapping]) -> list[str]:
            data = sufficiency_data({"items": items, "repeats": repeats}, runs, prompt)
            return _as_built("v3-sufficiency.json", "golden-merge-sufficiency", pretty(data),
                             golden / "v3-sufficiency.json", _s_by_question(data), _s_by_question(suff))

        files["sufficiency"] = built
    agree = sum(1 for r in suff["repeats"] if r["first"] == r["second"]) if suff is not None else None
    return problems, {"windows": len(found), "masked": sum(1 for w in found if w["condition"] == MASKED),
                      "worksheets": len(batches), "repeats": len(repeats), "agree": agree}


def _verify_keys(v3: GoldenSet, keys: Mapping | None, part: Mapping, corpus: PoolCorpus, golden: Path,
                 rebuilt: Rebuilt, files: dict[str, Rebuild], logged: object) -> tuple[list[str], dict]:
    """The keys (PLAN.md:415, 496-538), recomputed on v3.yaml's labels at the recorded trims: each reference by the
    cap rule, what the cap removed and what the trim dropped, and the key worksheets, rebuilt into `rebuilt["keys"]`,
    against the keys' part of v3-provenance.json, each trim coming after its batch was judged again (`logged`, the
    re-judge log, _untried_trims). Then v3-keys.json on them: a key for every golden question, its
    reference and lists the rule's, every key passing the pilot's key rules (check_key: every quote holds in its
    section, an essential nugget quoted from every one) and no two of its nuggets alike, on its reference as C sees
    it, and the two lists PLAN.md:536-537 asks for; and the file what golden-merge-keys writes from the recorded runs
    on those worksheets and references (`files["keys"]`)."""
    from raglab import judgeplan

    problems = []
    ids = {q.id for q in v3.questions}
    if not part:
        problems.append("v3-provenance.json records no keys: merge them with golden-merge-keys")
    trims = dict(part["trims"] if part else keys["provenance"]["trims"] if keys is not None else {})
    bad = sorted(str(qid) for qid, n in trims.items() if qid not in ids or type(n) is not int or n < 1)
    if bad:
        problems.append(f"v3-provenance.json: the keys' trims name {', '.join(bad)}: each must be a golden question "
                        "with a trim of 1 or more")
        trims = {qid: n for qid, n in trims.items() if str(qid) not in bad}
    labels = {q.id: dict(q.judgments) for q in v3.questions}
    try:
        sheets, references = key_sheets(v3.questions, labels, corpus.windows, corpus.by_id, corpus.index, trims)
    except AnnotationError as e:
        rebuilt["keys"] = None
        return problems + [f"v3-provenance.json: a trim doesn't fit its reference: {e}"], {}
    prompt = sha256_of(PROMPTS / KEY_PROMPT)
    rules = {s["label"]: _key_rule(s, trims, prompt) for s in sheets}
    rebuilt["keys"] = dict(rules)
    if keys is not None:
        merged_from = {"trims": trims, "worksheets": sheets, "references": references}  # as golden-keys writes them

        def built(runs: Mapping[str, Mapping]) -> list[str]:
            data = keys_data(merged_from, runs, prompt)
            return _as_built("v3-keys.json", "golden-merge-keys", pretty(data), golden / "v3-keys.json", data["keys"],
                             keys["keys"])

        files["keys"] = built
    if part:
        problems += [f"v3-provenance.json: {p}" for p in _untried_trims(
            {s["label"]: s for s in sheets}, trims, _logged_runs(logged),
            lambda label, run, every: rules[label].check(run, every))]
        layout = {s["label"]: s["questions"] for s in sheets}
        if part["worksheets"] != layout:
            problems.append(f"v3-provenance.json: the key worksheets aren't the rule's "
                            f"({_differ(sorted(layout.items()), sorted(part['worksheets'].items()))})")
        record = {qid: {"kept": r["kept"], "removed": [x["location"] for x in r["removed_by_cap"]],
                        "trim_dropped": r["trim_dropped"]} for qid, r in references.items()}
        for qid in sorted(part["references"].keys() | record.keys()):
            if qid not in record:
                problems.append(f"v3-provenance.json: the keys' references name {qid}, not a golden question")
            elif part["references"].get(qid) != record[qid]:
                problems.append(f"v3-provenance.json: the keys' record of {qid}'s reference isn't the rule's, "
                                f"{record[qid]}")
    if keys is None:
        return problems, {}
    given = keys["keys"]
    problems += [f"v3-keys.json: {qid} has no key; every golden question has one" for qid in sorted(ids - set(given))]
    problems += [f"v3-keys.json: {qid} isn't a question of golden/v3.yaml" for qid in sorted(set(given) - ids)]
    for qid in sorted(ids & set(given)):
        entry, rule = given[qid], references[qid]
        if entry["reference"] != rule["kept"]:
            problems.append(f"v3-keys.json: {qid}'s reference isn't the rule's on v3.yaml's labels: it lists "
                            f"{entry['reference']}, the rule keeps {rule['kept']}")
        if entry["removed_by_cap"] != rule["removed_by_cap"]:
            problems.append(f"v3-keys.json: {qid}'s removed_by_cap isn't what the cap removes, "
                            f"{rule['removed_by_cap']}")
        if entry["trimmed"] != trims.get(qid, 0):
            problems.append(f"v3-keys.json: {qid} is trimmed by {entry['trimmed']}, but v3-provenance.json records "
                            f"{trims.get(qid, 0)}")
        try:
            shown = judgeplan.reference_sections(entry["reference"], corpus.by_id, corpus.index)
        except ValueError as e:
            problems.append(f"v3-keys.json: {qid}: {e}")
            continue
        problems += [f"v3-keys.json: {qid}: {p}"
                     for p in check_key(entry, [{"text": s.text} for s in shown]) + _same_nuggets(entry)]
    rests = sorted(qid for qid, k in given.items() if any(n["essential"] and n["alternatives"] for n in k["nuggets"]))
    if keys["rest_on_alternatives"] != rests:
        problems.append(f"v3-keys.json: rest_on_alternatives must list every key whose essential nugget has "
                        f"alternatives, {rests}")
    problems += _made_under("v3-keys.json's provenance", keys["provenance"], KEY_PROMPT)
    if keys["provenance"]["worksheets"] != [s["label"] for s in sheets]:
        problems.append(f"v3-keys.json's provenance: worksheets must be the key worksheets, "
                        f"{[s['label'] for s in sheets]}")
    if keys["provenance"]["trims"] != trims:
        problems.append(f"v3-keys.json's provenance: trims must be v3-provenance.json's, {trims}")
    return problems, {"keys": len(given), "capped": sum(1 for k in given.values() if k["removed_by_cap"]),
                      "trimmed": keys["trimmed"], "rest_on_alternatives": rests, "worksheets": len(sheets)}


def _merge_place(label: str) -> tuple[int, int, str]:
    """Where a worksheet stands in the order the golden merges judge them (_MERGE_ORDER): the pool's rounds, then S,
    then the keys, each part by its worksheets' numbers. settle_runs takes worksheets as judged in this order."""
    kind, _, n = label.rpartition("-")
    return _MERGE_ORDER.get(kind, len(_MERGE_ORDER)), int(n) if n.isascii() and n.isdigit() else 0, label


def _merge_of(prov: Mapping) -> Callable[[str], tuple[str, object]]:
    """The merge that judged a worksheet: its kind, and a pool worksheet's round (S and the keys are merged once
    each). A re-judge comes after every first run of its merge."""
    try:
        rounds = {w: r["round"] for r in pool_rounds(prov) for w in r["worksheets"] if isinstance(w, str)}
    except AnnotationError:
        rounds = {}  # _verify_pool lists why
    return lambda label: (label.rsplit("-", 1)[0], rounds.get(label))


def _as_logged(problems: Sequence[str], logged: object) -> bool:
    """Whether a re-judge's first_run_problems are what settle_runs logged for its first run: the first _SHOWN of
    `problems` (that run's problems by its merge's check, in full), how many more, then at most one about its agent
    judging another worksheet (_AGENT_PROBLEM)."""
    if not isinstance(logged, list):
        return False
    shown = list(problems[:_SHOWN]) + ([f"... and {len(problems) - _SHOWN} more"] if len(problems) > _SHOWN else [])
    return logged == shown or len(logged) == len(shown) + 1 and logged[:-1] == shown and isinstance(
        logged[-1], str) and _AGENT_PROBLEM.fullmatch(logged[-1]) is not None


def _agent_named(problems: object) -> list[tuple[str, bool]]:
    """What a logged run's problem with its agent (_AGENT_PROBLEM) names as judged by that agent before it: the
    worksheet, and whether its run was then the one recorded ("that judged X") rather than one judged again. A merge
    counts every run the other merges recorded as judged first, so this is how the log shows S merged again after
    the keys."""
    return [(m["saw"], True) if m["saw"] is not None else (m["again"], False)
            for p in (problems if isinstance(problems, list) else ())
            if isinstance(p, str) and (m := _AGENT_PROBLEM.fullmatch(p))]


def _first_runs_failed(logged: object, rebuilt: Rebuilt, records: Mapping[str, Mapping],
                       same_module: bool) -> list[str]:
    """A batch is judged again only once its run failed (PLAN.md:431-432), so each logged first run fails its
    merge's check, rebuilt: in full, or by an agent that judged another worksheet too, or (once per batch, as
    settle_runs lets it) only on a key the trim fallback sets aside. The record or the log holds that other
    worksheet's run by the agent, unless that worksheet's part was merged again after this one's (S after the keys,
    or the keys after S), replacing the run that the problem with its agent names. When this module made the last
    merge (`same_module`), each first run's logged problems are also those its merge lists (_as_logged), as they
    are while one module makes every merge; a later module may word its checks' problems otherwise."""
    seen: dict[str, set[str]] = {}  # agent: the worksheets it judged, recorded or as a logged first run
    for label, w in records.items():
        if agent := _agent(w):
            seen.setdefault(agent, set()).add(label)
    for r in _logged_runs(logged):
        if agent := _agent(r["first_run"]):
            seen.setdefault(agent, set()).add(r["batch"])
    problems: list[str] = []
    leeway: set[str] = set()
    for n, r in enumerate(logged if isinstance(logged, list) else (), start=1):
        if not _logged_runs([r]):
            continue  # _rejudge_problems lists it
        batch, run = r["batch"], r["first_run"]
        kind = batch.rsplit("-", 1)[0]
        rule = (rebuilt.get(kind) or {}).get(batch)
        if same_module and rule is not None and not _as_logged(rule.check(run, True), r.get("first_run_problems")):
            problems.append(f"v3-provenance.json: re-judge #{n} ({batch}): first_run_problems aren't its first run's "
                            "problems as its merge lists them: the log changed after the merge (restore the file "
                            "from origin/main), or analysis/v3_annotations.py lists a check's problems otherwise "
                            f"than when {batch} was merged (list them as it did then)")
        other = {"sufficiency": "keys", "keys": "sufficiency"}.get(kind)  # the part that may be merged after this one
        replaced = any(name.rsplit("-", 1)[0] == other for name, _ in _agent_named(r.get("first_run_problems")))
        if rule is None or rule.check(run, False) or seen.get(_agent(run) or "", set()) - {batch} or replaced:
            continue  # not rebuilt (why is listed already), or it failed
        if rule.check(run, True) and batch not in leeway:
            leeway.add(batch)
            continue
        problems.append(f"v3-provenance.json: re-judge #{n} ({batch}): its first run passes validation; only a batch "
                        "that failed is judged again, and one failing only on a key the trim sets aside only once")
    return problems


def _crossing_rejudges(logged: object, records: Mapping[str, Mapping],
                       merge_of: Callable[[str], tuple[str, object]]) -> list[str]:
    """Re-judges of one merge that fit no order of judging. Each worksheet's logged runs came before its recorded
    run, in the log's order, and a recorded re-judge came before every logged re-judge of another worksheet of its
    merge by its agent, or settle_runs would have failed it on that agent. So X's recorded run came before Y's when
    X's recorded re-judge shares its agent with a logged re-judge of Y, and a cycle of those has no first run. The
    log doesn't keep which of two batches was judged again first, so judged_before lets either come first."""
    chains: dict[str, list[str | None]] = {}  # batch: the agent of each logged run, in order, its first run first
    for r in _logged_runs(logged):
        chains.setdefault(r["batch"], []).append(_agent(r["first_run"]))
    after: dict[str, list[str]] = {}  # X: the worksheets whose recorded run came after X's recorded re-judge
    for x in sorted(chains):
        if x in records and (agent := _agent(records[x])):
            after[x] = sorted(y for y, agents in chains.items()
                              if y != x and merge_of(y) == merge_of(x) and agent in agents[1:])
    problems: list[str] = []
    done: set[str] = set()

    def walk(x: str, path: list[str]) -> None:
        if x in path:
            cycle = path[path.index(x):]
            problems.append(f"v3-provenance.json: the recorded re-judges of {', '.join(cycle)} were each judged by "
                            f"the agent of a logged re-judge of the next (the last, of {cycle[0]}), which no order "
                            "of judging allows; each worksheet gets its own agent, so the log changed after the "
                            "merge: restore the file from origin/main")
        elif x not in done:
            for y in after.get(x, ()):
                walk(y, [*path, x])
            done.add(x)

    for x in after:
        walk(x, [])
    return problems


def _verify_provenance(prov: Mapping, rebuilt: Rebuilt, lock: CorpusLock
                       ) -> tuple[list[str], dict, dict[str, dict]]:
    """v3-provenance.json (PLAN.md:416): the SHA-256s of the frozen plan and the three prompts, the corpus fingerprint
    and the judge model (the module that merged the files is _verify_module's, as it may need git); a record of
    exactly the worksheets the rules rebuild (read_provenance has checked each record's keys), each with its SHA-256,
    its entries, its prompt's SHA-256, its own agent (PLAN.md:124-126, 427-430) and the run its merge took, whole,
    which holds (_run_problems); and the re-judge log, each first run one its merge's check fails. Runs are taken as
    settle_runs takes them: the merges in order (_merge_place, _merge_of), S's after the keys' once S's log shows S
    merged again after them, and in each merge its first runs in their worksheets' order, then its re-judges in
    an order that fits them all. No two recorded runs share an agent, and none is by the agent of a logged run that
    came before it. Returns the problems, a summary, and {label: run} for every record whose run holds."""
    problems = [f"v3-provenance.json: no {key!r}" for key in _PROVENANCE_KEYS if key not in prov]
    problems += [f"v3-provenance.json: an unknown key {key!r}" for key in prov if key not in _PROVENANCE_KEYS]
    if "plan_sha256" in prov and prov["plan_sha256"] != sha256_of(STAGE / "PLAN.md"):
        problems.append("v3-provenance.json: plan_sha256 isn't PLAN.md's SHA-256: restore PLAN.md from origin/main (it "
                        "is frozen), or merge the files again")
    if "corpus_fingerprint" in prov and prov["corpus_fingerprint"] != lock.fingerprint:
        problems.append("v3-provenance.json: corpus_fingerprint isn't the pinned corpus's (corpus.lock.json)")
    if "judge_model" in prov and prov["judge_model"] != JUDGE_MODEL:
        problems.append(f"v3-provenance.json: judge_model isn't {JUDGE_MODEL}, the judge of every annotation worksheet")
    prompts = {name: sha256_of(PROMPTS / name) for name in _PROMPT_OF.values()}
    if "prompts" in prov and prov["prompts"] != prompts:
        problems.append(f"v3-provenance.json: prompts must name {', '.join(sorted(prompts))} by the SHA-256s of the "
                        "frozen golden/prompts/ files: restore them from origin/main, or merge again")
    by_label: dict[str, dict] = {}
    for w in prov.get("worksheets", []):
        if w["label"] in by_label:
            problems.append(f"v3-provenance.json: {w['label']} is recorded twice")
        by_label[w["label"]] = w
    for kind, built in rebuilt.items():
        if built is None:
            continue  # that part couldn't be rebuilt, and why is listed already
        mine = {label for label in by_label if label.rsplit("-", 1)[0] == kind}
        problems += [f"v3-provenance.json: no record of {label}, a worksheet the rule rebuilds"
                     for label in sorted(built.keys() - mine)]
        problems += [f"v3-provenance.json: {label} isn't a worksheet the rule rebuilds"
                     for label in sorted(mine - built.keys())]
        for label in sorted(mine & built.keys()):
            w, want = by_label[label], built[label]
            if want is not None and w["sha256"] != want.sha256:
                problems.append(f"v3-provenance.json: {label}'s SHA-256 isn't that of the worksheet rebuilt from the "
                                "corpus and the labels, so its judge saw something else")
            if want is not None and (type(w["entries"]) is not int or w["entries"] != want.entries):
                problems.append(f"v3-provenance.json: {label} records {w['entries']!r} entries; it holds "
                                f"{want.entries}")
    logged = prov.get("rejudged", [])
    # agent: each batch whose logged run it judged, and whether that was the batch's first run; `again`: the
    # worksheets whose recorded run is a re-judge; `keys_first`: S was merged again after the keys, as an S run logged
    # as judged by the agent that judged a keys worksheet shows while that worksheet's record still holds that agent
    # (a keys merge after that S merge refuses the agent, which S's log then holds)
    firsts: dict[str, list[tuple[str, bool]]] = {}
    again: set[str] = set()
    keys_first = False
    for r in _logged_runs(logged):
        if agent := _agent(r["first_run"]):
            firsts.setdefault(agent, []).append((r["batch"], r["batch"] not in again))
            keys_first = keys_first or r["batch"].rsplit("-", 1)[0] == "sufficiency" and any(
                recorded and name.rsplit("-", 1)[0] == "keys" and _agent(by_label.get(name)) == agent
                for name, recorded in _agent_named(r.get("first_run_problems")))
        again.add(r["batch"])
    merge_of = _merge_of(prov)

    def judged_before(batch: str, first: bool, label: str) -> bool:
        """Whether a logged run of `batch` (its first run, if `first`) came before `label`'s recorded run. The
        merges come in their order, S's after the keys' once S was merged again after them (`keys_first`). The log
        keeps each batch's runs in order, but not how re-judges of different batches interleave: a logged re-judge
        counts against no run of its own merge, as either may have come first (_crossing_rejudges checks that some
        order fits them all)."""
        if merge_of(batch) != merge_of(label):
            kinds = (batch.rsplit("-", 1)[0], label.rsplit("-", 1)[0])
            if keys_first and set(kinds) == {"sufficiency", "keys"}:
                return kinds[0] == "keys"
            return _merge_place(batch) < _merge_place(label)
        return first and (label in again or _merge_place(batch) < _merge_place(label))

    agents: dict[str, str] = {}
    runs: dict[str, dict] = {}  # label: the run its record holds, once that run holds
    for label, w in sorted(by_label.items(), key=lambda item: (
            _merge_place(item[0])[0], merge_of(item[0])[1] or 0, item[0] in again, _merge_place(item[0]))):
        kind = label.rsplit("-", 1)[0]
        if kind not in _PROMPT_OF:
            problems.append(f"v3-provenance.json: {label} isn't a golden worksheet (pool-, sufficiency- or keys-)")
        elif w["prompt_sha256"] != prompts[_PROMPT_OF[kind]]:
            problems.append(f"v3-provenance.json: {label}'s run wasn't given the frozen {_PROMPT_OF[kind]}")
        rule = (rebuilt.get(kind) or {}).get(label)
        found = _run_problems(w, rule)
        problems += found
        if rule is not None and not found:
            runs[label] = w["run"]
        agent = _agent(w)
        earlier = sorted((b for b, first in firsts.get(agent or "", ())
                          if b != label and judged_before(b, first, label)), key=_merge_place)
        if agent is None:
            problems.append(f"v3-provenance.json: {label} names no agent; the launcher records each run's")
        elif agent in agents:
            problems.append(f"v3-provenance.json: {label} was judged by the agent that judged {agents[agent]}; each "
                            "worksheet gets its own agent")
        elif earlier:
            problems.append(f"v3-provenance.json: {label} was judged by the agent whose first run of {earlier[0]} was "
                            "judged again; each worksheet gets its own agent")
        else:
            agents[agent] = label
    problems += _crossing_rejudges(logged, by_label, merge_of)
    problems += _rejudge_problems("v3-provenance.json", logged, by_label)
    problems += _first_runs_failed(logged, rebuilt, by_label,
                                   prov.get("annotations_sha256") == sha256_of(Path(__file__).resolve()))
    batches = [r["batch"] for r in logged if isinstance(r, dict) and "batch" in r] if isinstance(logged, list) else []
    return problems, {"worksheets": len(by_label), "rejudged": batches}, runs


def _held_on_origin(git: GitFiles, sha256: str) -> bool:
    """Whether a commit on origin/main that changed analysis/v3_annotations.py holds it with this SHA-256."""
    return any(hashlib.sha256(held).hexdigest() == sha256 for c in git.history("analysis/v3_annotations.py")
               if (held := git.shown(c, "analysis/v3_annotations.py")) is not None)


def _verify_module(golden: Path, prov: Mapping, git: GitFiles) -> list[str]:
    """annotations_sha256 names the module that merged the files. Once v3-provenance.json is pushed it is checked
    against the module as the commit that pushed it holds it, so the module may change after the push, or as any
    commit on origin/main that changed the module holds it, so the module may also be pushed after the files: merging
    them again writes the same bytes, so the commit that pushed them can't move. A draft, which no commit holds yet,
    is checked against the module here, or as any such commit holds it (_held_on_origin), so origin/main's module may
    move on before the drafts are pushed."""
    if "annotations_sha256" not in prov:
        return []  # _verify_provenance lists it
    if git.origin_sha256("../golden/v3-provenance.json") != sha256_of(golden / "v3-provenance.json"):
        if prov["annotations_sha256"] != sha256_of(Path(__file__).resolve()) and not _held_on_origin(
                git, prov["annotations_sha256"]):
            return ["v3-provenance.json: annotations_sha256 isn't the SHA-256 of analysis/v3_annotations.py: the "
                    "files were merged by other code, which neither this checkout nor any commit on origin/main "
                    "holds. Merge them again, or push the module that merged them"]
        return []
    commit = git.last_commit("../golden/v3-provenance.json")
    module = git.shown(commit, "analysis/v3_annotations.py") if commit else None
    if module is None:
        return [f"v3-provenance.json: analysis/v3_annotations.py can't be read at the commit that last pushed "
                f"v3-provenance.json ({commit[:8] if commit else 'none found'}): fetch from GitHub first"]
    if hashlib.sha256(module).hexdigest() != prov["annotations_sha256"] and not _held_on_origin(
            git, prov["annotations_sha256"]):
        return [f"v3-provenance.json: annotations_sha256 isn't the SHA-256 of analysis/v3_annotations.py at commit "
                f"{commit[:8]}, which pushed the file, so the files were merged by code no commit holds with them: "
                "push the module that merged them"]
    return []


def _verify_pushed(golden: Path, part: Mapping, git: GitFiles) -> tuple[list[str], str | None]:
    """What verify compares with git. The pilot's annotation files (FP1_ANNOTATIONS) are freeze point 1's, unchanged
    here since its commit and the same on origin/main; S names pilot/sufficiency.json, the pilot's windows in S's
    scope (PLAN.md:486), by origin/main's SHA-256; and v2.yaml is origin/main's (PLAN.md:411)."""
    problems: list[str] = []
    commit = _reading(recorded_fp1_commit, problems)
    for rel in FP1_ANNOTATIONS:
        path = PILOT / Path(rel).name
        if not path.is_file():
            problems.append(f"{rel} is missing: restore it from origin/main (freeze point 1)")
            continue
        here = sha256_of(path)
        if commit is not None:
            then = git.shown(commit, rel)
            if then is None:
                problems.append(f"{rel} can't be read at freeze point 1's commit {commit[:8]}: fetch from GitHub first")
            elif hashlib.sha256(then).hexdigest() != here:
                problems.append(f"{rel} changed since freeze point 1 (commit {commit[:8]}): restore it from that "
                                "commit; a change is a deviation, logged in the README first")
        if git.origin_sha256(rel) != here:
            problems.append(f"{rel} isn't as on origin/main: fetch from GitHub, or restore it from origin/main")
    if part and part.get("pilot") != {PILOT_S: git.origin_sha256(PILOT_S)}:
        problems.append("v3-provenance.json: S doesn't name pilot/sufficiency.json by origin/main's SHA-256 (the "
                        "pilot's windows are in S's scope): restore the pilot file from origin/main, then merge S "
                        "again")
    if git.origin_sha256("../golden/v2.yaml") != sha256_of(golden / "v2.yaml"):
        problems.append("golden/v2.yaml isn't as on origin/main: v2 stays frozen, so Stage 3 still reproduces. "
                        "Restore it from origin/main")
    return problems, commit


def _entries_of(name: str, data: object) -> dict[str, object] | None:
    """A freeze-point-4 file's entries by what names each: v3-cited.yaml's labels by question and section,
    v3-checks.json's four maps by map and candidate, v3-rekeys.json's entries by question. None for another shape."""
    if name == "v3-cited.yaml":
        labels = data.get("labels") if isinstance(data, dict) else None
        if not isinstance(labels, dict) or not all(isinstance(graded, dict) for graded in labels.values()):
            return None
        return {f"{qid} {loc}": grade for qid, graded in labels.items() for loc, grade in graded.items()}
    if name == "v3-checks.json":
        if not isinstance(data, dict) or not all(isinstance(data.get(m), dict) for m in _CHECK_MAPS):
            return None
        return {f"{m} {key}": value for m in _CHECK_MAPS for key, value in data[m].items()}
    if not isinstance(data, list) or not all(isinstance(e, dict) and isinstance(e.get("question"), str) for e in data):
        return None
    return {e["question"]: e for e in data}


def _kept_from_origin(name: str, data: object, git: GitFiles) -> list[str]:
    """Freeze point 4's golden files are append-only (PLAN.md:418-420): every entry origin/main's copy holds is here,
    unchanged."""
    pushed = git.shown("origin/main", f"../golden/{name}")
    if pushed is None:
        return []
    try:
        text = pushed.decode("utf-8")
        before = yaml.load(text, Loader=_StrictLoader) if name.endswith(".yaml") else strict_json(text)  # noqa: S506
    except (UnicodeDecodeError, ValueError, RecursionError, yaml.YAMLError):
        before = None
    then, now = _entries_of(name, before), _entries_of(name, data) or {}
    if then is None:
        return [f"{name}: origin/main's copy can't be read, so nothing shows it was only added to: fetch from GitHub"]
    return [f"{name}: {key} {'is gone' if key not in now else 'changed'} since origin/main; the file is append-only: "
            "restore what origin/main holds, then add to it" for key, value in then.items()
            if now.get(key, _GONE) != value]


def _rebuilt_reference(q: Question, labels: Mapping[str, int], key: Mapping, corpus: PoolCorpus) -> list[str]:
    """A rebuilt key's reference and cap list are the cap rule's (golden_reference) on `labels`, v3.yaml's plus the
    top-up labels, at the key's own trim."""
    trim = key["trimmed"]
    try:
        _, rule = golden_reference(q, labels, chain_shares(q, labels, corpus.windows, corpus.index), corpus.by_id,
                                   corpus.index, trim)
    except AnnotationError as e:
        return [f"v3-rekeys.json: {q.id}'s rebuilt reference can't be built at trim {trim}: {e}"]
    problems = []
    if key["reference"] != rule["kept"]:
        problems.append(f"v3-rekeys.json: {q.id}'s rebuilt reference isn't the rule's on v3.yaml plus the top-up "
                        f"labels at trim {trim}: it lists {key['reference']}, the rule keeps {rule['kept']}")
    if key["removed_by_cap"] != rule["removed_by_cap"]:
        problems.append(f"v3-rekeys.json: {q.id}'s rebuilt removed_by_cap isn't what the cap removes on v3.yaml plus "
                        f"the top-up labels, {rule['removed_by_cap']}")
    return problems


def _rekeys_problems(rekeys: Sequence[Mapping], cited: Mapping | None, keys: Mapping | None,
                     corpus: PoolCorpus, v3: GoldenSet | None = None,
                     grades: Mapping[str, Mapping[str, int]] | None = None) -> list[str]:
    """v3-rekeys.json beside the files it rests on (PLAN.md:451-461): each entry carries its question's
    freeze-point-2 key as v3-keys.json holds it; the questions rebuilt are exactly those whose top-up labels grade 2
    a section their freeze-point-2 reference lacks, each listing those sections; every rebuilt key's reference is
    the cap rule's on `grades` (v3.yaml's labels plus the top-up labels, cite_grades) at its trim, and the key passes
    the key rules (check_key) on it as C sees it, with no two nuggets alike, and names claude-opus-5-5 and the
    frozen key prompt."""
    from raglab import judgeplan

    problems = []
    fp2 = keys["keys"] if keys is not None else {}
    prompt = sha256_of(PROMPTS / KEY_PROMPT)
    asked = {q.id: q for q in v3.questions} if v3 is not None else {}
    for e in rekeys:
        qid = e["question"]
        if keys is not None and e["fp2_key"] != fp2.get(qid):
            problems.append(f"v3-rekeys.json: {qid}'s fp2_key isn't its key in v3-keys.json")
        if grades is not None and qid in asked:
            problems += _rebuilt_reference(asked[qid], grades[qid], e["key"], corpus)
        try:
            shown = judgeplan.reference_sections(e["key"]["reference"], corpus.by_id, corpus.index)
        except ValueError as err:
            problems.append(f"v3-rekeys.json: {qid}: {err}")
        else:
            problems += [f"v3-rekeys.json: {qid}'s rebuilt key: {p}"
                         for p in check_key(e["key"], [{"text": s.text} for s in shown]) + _same_nuggets(e["key"])]
        if e["provenance"]["judge_model"] != JUDGE_MODEL or e["provenance"]["prompt"] != prompt:
            problems.append(f"v3-rekeys.json: {qid}'s provenance must name {JUDGE_MODEL} and the SHA-256 of the frozen "
                            f"golden/prompts/{KEY_PROMPT}")
    if cited is not None and keys is not None:
        lacking = {qid: sorted(loc for loc, g in graded.items()
                               if g == 2 and loc not in fp2.get(qid, {}).get("reference", ()))
                   for qid, graded in cited["labels"].items()}
        want = {qid: locs for qid, locs in sorted(lacking.items()) if locs}
        if {e["question"]: e["triggered_by"] for e in rekeys} != want:
            problems.append(f"v3-rekeys.json must rebuild exactly the questions whose top-up labels grade 2 a section "
                            f"their reference lacks, each with those sections: {want}")
    return problems


def _verify_later(golden: Path, v3: GoldenSet, keys: Mapping | None, corpus: PoolCorpus,
                  git: GitFiles | None) -> tuple[list[str], list[str]]:
    """Freeze point 4's golden files, each checked once it exists (PLAN.md:418-425, 444-461): its reader; its
    provenance (the judge, the plan, the frozen prompt, the re-judge log); the top-up labelling only sections v3.yaml
    hasn't judged; v3-rekeys.json beside the top-up labels and v3-keys.json, each rebuilt reference by the cap rule
    on them; and each file keeping what origin/main holds. Not checked here, as each needs the sealed answers: that
    the top-up labels every cited section v3 hasn't judged, and which candidates v3-checks.json covers with which
    passages. That all three exist is freeze point 4's own check (freeze.FREEZE_POINTS). Returns the problems and
    the files present."""
    present = [name for name in LATER_FILES if (golden / name).exists()]
    readers = {"v3-cited.yaml": load_cited, "v3-checks.json": load_checks, "v3-rekeys.json": load_rekeys}
    problems: list[str] = []
    data = {name: _reading(lambda name=name: readers[name](golden / name), problems) for name in present}
    cited, checks, rekeys = (data.get(name) for name in LATER_FILES)
    grades = None
    if cited is not None:
        grades = _reading(lambda: cite_grades(v3, cited), problems)
        problems += _made_under("v3-cited.yaml's provenance", cited["provenance"], POOL_PROMPT)
        problems += _rejudge_problems("v3-cited.yaml's provenance", cited["provenance"]["rejudged"],
                                      cited["provenance"]["worksheets"])
    if checks is not None:
        problems += _made_under("v3-checks.json's provenance", checks["provenance"], SWAP_PROMPT)
    if rekeys is not None:
        if "v3-cited.yaml" not in present:
            problems.append("v3-rekeys.json rests on the top-up labels, but v3-cited.yaml is missing")
        problems += _rekeys_problems(rekeys, cited, keys, corpus, v3, grades)
    for name in present if git is not None else ():
        if data[name] is not None:
            problems += _kept_from_origin(name, data[name], git)
    return problems, present


def _not_ok(problems: Sequence[str]) -> str:
    shown = "\n  ".join(p.replace("\n", "\n    ") for p in problems[:_LISTED])
    more = f"\n  … and {len(problems) - _LISTED} more" if len(problems) > _LISTED else ""
    return (f"NOT OK: {len(problems)} problem(s) in the golden annotations. Each file is written by its merge: merge "
            f"it again, or restore it from origin/main; never edit one by hand:\n  {shown}{more}")


def cmd_verify(golden: Path | None = None, corpus: PoolCorpus | None = None, git: GitFiles | None = None) -> dict:
    """`annotate verify`: every check above, on the golden folder, the pinned corpus and git. Every problem found is
    listed in the AnnotationError it raises (the first 25 shown); with none, it prints a short summary and returns
    it."""
    from raglab import freeze

    golden = golden or GOLDEN
    if not (golden / "v3.yaml").exists():
        raise AnnotationError("NOT OK: golden/v3.yaml doesn't exist yet: pool the labels first (golden-pool, then "
                              "golden-merge-pool), then S and the keys")
    try:
        v2, v3 = _load(golden / "v2.yaml"), _load(golden / "v3.yaml")
    except AnnotationError as e:
        raise AnnotationError(f"NOT OK: {e}") from None
    problems: list[str] = []
    suff = _reading(lambda: load_sufficiency(golden / "v3-sufficiency.json"), problems)
    keys = _reading(lambda: load_keys(golden / "v3-keys.json"), problems)
    provenance = _reading(lambda: read_provenance(golden), problems) or {}
    if not (golden / "v3-provenance.json").exists():
        problems.append("v3-provenance.json doesn't exist yet: every golden merge writes its part")
    part_s = _reading(lambda: s_part(provenance), problems) or {}
    part_k = _reading(lambda: k_part(provenance), problems) or {}
    corpus = corpus or pool_corpus()
    mismatch = check_against_corpus(v3, corpus.lock, corpus.index)
    if mismatch:  # nothing can be recomputed on another corpus
        raise AnnotationError(_not_ok(problems + [f"golden/v3.yaml doesn't match the pinned corpus: {m}"
                                                  for m in mismatch]))
    rebuilt: Rebuilt = {}
    files: dict[str, Rebuild] = {}
    found, pool = _verify_pool(v2, v3, golden, corpus, rebuilt, files)
    problems += found
    found, s = _verify_s(v3, suff, part_s, corpus, golden, rebuilt, files)
    problems += found
    found, k = _verify_keys(v3, keys, part_k, corpus, golden, rebuilt, files, provenance.get("rejudged"))
    problems += found
    found, p, runs = _verify_provenance(provenance, rebuilt, corpus.lock) if provenance else ([], {}, {})
    problems += found + _verify_built(files, rebuilt, runs)
    git = git or git_files()
    commit = None
    try:
        git.origin_sha256(PILOT_S)  # the first read of origin/main checks it against GitHub
    except freeze.FreezeError as e:
        problems.append(f"origin/main can't be read, so nothing is compared with it: {e}")
        git = None
    if git is not None:
        found, commit = _verify_pushed(golden, part_s, git)
        problems += found + (_verify_module(golden, provenance, git) if provenance else [])
    found, later = _verify_later(golden, v3, keys, corpus, git)
    problems += found
    if problems:
        raise AnnotationError(_not_ok(problems))
    summary = {"pool": pool, "sufficiency": s, "keys": k, "provenance": p, "fp1_commit": commit, "later": later}
    print("annotate verify: OK\n"
          f"  golden/v3.yaml: v2 plus {pool['grades']} pool grade(s) from {pool['rounds']} round(s), the last finding "
          "nothing new\n"
          f"  S: {s['windows']} window(s) ({s['masked']} masked) in {s['worksheets']} worksheet(s); {s['repeats']} "
          f"judged twice, {s['agree']} agreeing\n"
          f"  keys: {k['keys']} ({k['capped']} cut by the cap, {len(k['trimmed'])} trimmed, "
          f"{len(k['rest_on_alternatives'])} resting on alternatives) in {k['worksheets']} worksheet(s)\n"
          f"  v3-provenance.json: {p['worksheets']} worksheet(s), each judged by its own agent; "
          f"{len(p['rejudged'])} batch(es) judged again\n"
          f"  pilot: freeze point 1's annotation files, unchanged since {commit[:8]}\n"
          f"  freeze point 4: {', '.join(later) + ' checked' if later else 'no golden file yet'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("pilot-worksheets")
    w.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("pilot-merge")
    m.add_argument("--manifest", type=Path, required=True)
    m.add_argument("--pool", type=Path, required=True)
    m.add_argument("--sufficiency", type=Path, required=True)
    k = sub.add_parser("pilot-keys")
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--trim", action="append", default=[], metavar="QID=N",
                   help="the key rule's fallback: drop the last N kept sections of QID's reference (logged)")
    mk = sub.add_parser("pilot-merge-keys")
    mk.add_argument("--manifest", type=Path, required=True)
    mk.add_argument("--keys", type=Path, required=True)
    sw = sub.add_parser("pilot-swaps")
    sw.add_argument("--out", type=Path, required=True)
    ms = sub.add_parser("pilot-merge-swaps")
    ms.add_argument("--manifest", type=Path, required=True)
    ms.add_argument("--answers", type=Path, required=True)
    gp = sub.add_parser("golden-pool")
    gp.add_argument("--out", type=Path, required=True, help="an empty folder outside the project, new each round")
    gm = sub.add_parser("golden-merge-pool")
    gm.add_argument("--manifest", type=Path, required=True, help="the round's pool-manifest.json")
    gm.add_argument("--graded", type=Path, help="the returned runs: [{label, agent_id, model, prompt_sha256, "
                                                "graded: [{question, location, grade}]}] (none for a round that "
                                                "found nothing new)")
    gm.add_argument("--rejudged", type=Path, action="append", default=[], metavar="RUNS",
                    help="runs of whole batches judged again after failing validation, in the same form; repeat "
                         "for more (each logged with its first run)")
    gs = sub.add_parser("golden-sufficiency")
    gs.add_argument("--out", type=Path, required=True, help="an empty folder outside the project")
    gms = sub.add_parser("golden-merge-sufficiency")
    gms.add_argument("--manifest", type=Path, required=True, help="the S worksheets' sufficiency-manifest.json")
    gms.add_argument("--verdicts", type=Path, required=True,
                     help="the returned runs: [{label, agent_id, model, prompt_sha256, verdicts: [{id, answers, "
                          "quote}]}]")
    gms.add_argument("--rejudged", type=Path, action="append", default=[], metavar="RUNS",
                     help="runs of whole batches judged again after failing validation, in the same form; repeat "
                          "for more (each logged with its first run)")
    gk = sub.add_parser("golden-keys")
    gk.add_argument("--out", type=Path, required=True, help="an empty folder outside the project")
    gk.add_argument("--trim", action="append", default=[], metavar="QID=N",
                    help="the key rule's fallback, for a question whose batch, judged again, still finds no fact in "
                         "every section: its reference drops the last N kept sections of its priority order, in a "
                         "worksheet of its own at each trim from 1 to N; repeat for more questions")
    gmk = sub.add_parser("golden-merge-keys")
    gmk.add_argument("--manifest", type=Path, required=True, help="the key worksheets' keys-manifest.json")
    gmk.add_argument("--nuggets", type=Path, required=True,
                     help="the returned runs: [{label, agent_id, model, prompt_sha256, nuggets: [{id, nuggets: "
                          "[{text, essential, alternatives, quotes: [{section, quote}]}]}]}]")
    gmk.add_argument("--rejudged", type=Path, action="append", default=[], metavar="RUNS",
                     help="runs of whole batches judged again after failing validation, in the same form; repeat "
                          "for more (each logged with its first run)")
    sub.add_parser("verify", help="recompute every draw and check every committed annotation file; reads no key and "
                                  "writes nothing")
    args = parser.parse_args()
    try:
        if args.command == "pilot-worksheets":
            cmd_pilot_worksheets(args.out)
        elif args.command == "pilot-merge":
            cmd_pilot_merge(args.manifest, args.pool, args.sufficiency)
        elif args.command == "pilot-keys":
            cmd_pilot_keys(args.out, {t.split("=")[0]: int(t.split("=")[1]) for t in args.trim})
        elif args.command == "pilot-merge-keys":
            cmd_pilot_merge_keys(args.manifest, args.keys)
        elif args.command == "pilot-swaps":
            cmd_pilot_swaps(args.out)
        elif args.command == "pilot-merge-swaps":
            cmd_pilot_merge_swaps(args.manifest, args.answers)
        elif args.command == "golden-pool":
            cmd_golden_pool(args.out)
        elif args.command == "golden-merge-pool":
            cmd_golden_merge_pool(args.manifest, args.graded, args.rejudged)
        elif args.command == "golden-sufficiency":
            cmd_golden_sufficiency(args.out)
        elif args.command == "golden-merge-sufficiency":
            cmd_golden_merge_sufficiency(args.manifest, args.verdicts, args.rejudged)
        elif args.command == "golden-keys":
            cmd_golden_keys(args.out, parse_trims(args.trim))
        elif args.command == "golden-merge-keys":
            cmd_golden_merge_keys(args.manifest, args.nuggets, args.rejudged)
        else:
            cmd_verify()
    except AnnotationError as e:
        sys.exit(str(e) if args.command == "verify" else f"Error: {e}")


if __name__ == "__main__":
    main()
