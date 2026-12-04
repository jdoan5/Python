"""The grading sheet and the dry run's command: what the grader sees, blinding, the policy, the export. No API.

The sheet's script is tested statically, from the template: node isn't part of
this toolchain, and the dry run is the end-to-end test (PLAN.md, "Dry run").
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from raglab import cli, cli4, cli4_human, human, params, sheet
from raglab.judge import SUPPORT_LEVELS, excerpts, is_heading, render_correctness
from raglab.llm import fake_message
from raglab.sets import PILOT_CONDITIONS
from raglab.store import canonical
from tests.sealed_toy import (
    ARMS, QUESTIONS, abstention, golden_world, toy_export, toy_lines, toy_world, truncated,
)

STAGE = Path(__file__).resolve().parents[1]
TEMPLATE = sheet.TEMPLATE.read_text(encoding="utf-8")
SCRIPT = sheet._block(TEMPLATE, "script")
runner = CliRunner()

EXPORT_KEYS = {"format", "payload_sha256", "sitting", "practice", "answers", "keys", "times"}
TIME_KEYS = {"started", "finished", "answers"}
ANSWER_TIME_KEYS = {"shown", "locked", "done"}
SUPPORT_KEYS, UNIT_KEYS = {"units", "guess"}, {"claim", "support"}
CORRECTNESS_KEYS = {"nuggets", "contradiction", "abstention", "resolves"}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def world():
    return toy_world()


def draw_args(world):
    questions, stored, graded, s_hhr = world
    return questions, [q.id for q in questions if graded[q.id].key is not None], s_hhr, stored


def golden(world, practice=("t01", "t03"), graded_ids=("t04", "t02")) -> dict:
    """A golden-kind payload on the toy: two practice questions, then two drawn ones, each with both arms' run-1
    requests (an errored one included: the store holds no answer for it)."""
    questions, stored, graded, _ = world
    by_id = {q.id: q for q in questions}
    requests = sheet.run_one_requests(toy_lines(QUESTIONS))

    def shown(qid):
        return sheet.sheet_question(by_id[qid], graded[qid], stored, [requests[(qid, a)] for a in ARMS])

    return sheet.build_payload("golden", [shown(q) for q in graded_ids], practice=[shown(q) for q in practice])


def nothing_world():
    """The toy with drawn answers that hold nothing to grade: t04's baseline truncated; t02's hhr errored (no answer
    stored) and its baseline empty, so neither of t02's answers can be graded."""
    return toy_world(replies={("t04", ARMS[1]): fake_message("Lanterns hum at dusk", stop_reason="max_tokens"),
                              ("t02", ARMS[1]): fake_message("  \n ")},
                     errored=[("t02", ARMS[0])])


def js_function(name: str) -> str:
    """One function of the sheet's script, by brace matching (no brace sits inside a string in these)."""
    start = SCRIPT.index(f"function {name}(")
    depth = 0
    for i in range(SCRIPT.index("{", start), len(SCRIPT)):
        depth += {"{": 1, "}": -1}.get(SCRIPT[i], 0)
        if depth == 0:
            return SCRIPT[start:i + 1]
    raise AssertionError(f"{name} doesn't close")


def quoted_keys(source: str) -> set[str]:
    return set(re.findall(r'"([a-z_0-9]+)":', source))


# ---------------------------------------------------------------------------------------------------- the payload


def test_tokens_and_the_payload_hash_are_fixed_and_reveal_no_custom_id() -> None:
    cid = "r" + "ab" * 28 + "s00"
    assert sheet.token(cid) == "A" + sha("sheet:" + cid)[:10] == sheet.token(cid)
    assert sheet.question_token("p03") == "Q" + sha("sheet:p03")[:10]
    assert sheet.token(cid) != sheet.token(cid[:-1] + "1")
    payload = {"format": sheet.FORMAT, "b": [1, "é"], "a": True}
    assert sheet.payload_sha256(payload) == hashlib.sha256(canonical(payload)).hexdigest()


def test_the_payload_and_the_sheet_are_byte_identical_whatever_order_the_inputs_come_in(world) -> None:
    questions, stored, graded, s_hhr = world
    first, picked = cli4_human.practice_payload(world)
    again, picked_again = cli4_human.practice_payload(
        (list(reversed(questions)), dict(reversed(list(stored.items()))), graded, s_hhr))
    assert picked == picked_again and canonical(first) == canonical(again)
    html = sheet.render(first)
    assert html == sheet.render(again) == sheet.render(json.loads(json.dumps(first)))
    assert sheet.sheet_sha256(first) == hashlib.sha256(html).hexdigest()
    assert not re.search(rb"\d{4}-\d{2}-\d{2}", html)  # no date, no clock: the toy's texts hold none either
    assert sheet.payload_from_html(html) == json.loads(canonical(first))


def test_the_payload_holds_only_what_the_grader_sees(world) -> None:
    p = golden(world)
    assert set(p) == {"format", "kind", "n_questions", "rubric", "choices", "questions", "answers", "sittings"}
    assert set(p["rubric"]) == {"F", "C"} and set(p["sittings"]) == {"1", "2"}
    for qt, q in p["questions"].items():
        assert re.fullmatch(r"Q[0-9a-f]{10}", qt) and set(q) == {"text", "key", "reference"}
        assert all(set(n) == {"id", "text", "essential", "alternatives"} for n in q["key"])
        assert all(set(r) == {"id", "heading", "text"} for r in q["reference"])
    for at, a in p["answers"].items():
        assert re.fullmatch(r"A[0-9a-f]{10}", at) and set(a) == {"question", "status", "text", "units"}
        assert a["status"] == sheet.OK and a["text"] and a["units"]
        for u in a["units"]:
            assert set(u) == {"id", "text", "heading", "excerpts"}
            assert all(set(x) == {"id", "text"} for x in u["excerpts"])


def test_sitting_one_shows_each_unit_with_the_excerpts_f_sees_and_no_title(world) -> None:
    questions, stored, _, _ = world
    payload, picked = cli4_human.practice_payload(world)
    text_of = {q.id: q.text for q in questions}
    kinds = set()
    for cid, qid, _ in picked:
        s = stored[cid]
        shown = payload["answers"][sheet.token(cid)]
        assert payload["questions"][shown["question"]]["text"] == text_of[qid]  # F sees the question too
        assert shown["text"] == s.answer.text
        ex = excerpts(s.answer, s.docs)
        assert [u["id"] for u in shown["units"]] == [u.id for u in s.answer.units]
        for u, unit in zip(shown["units"], s.answer.units):
            assert u["text"] == unit.text and u["heading"] == is_heading(unit.text)
            assert {x["id"]: x["text"] for x in u["excerpts"]} == {k: v for k, v in ex.items()
                                                                  if k.startswith(unit.id + ".")}
            kinds.add("heading" if u["heading"] else ("cited" if u["excerpts"] else "uncited"))
    assert kinds == {"heading", "cited", "uncited"}
    assert "Lanterns >" not in json.dumps(payload["answers"])  # the window's titles are never shown to F


def test_each_unit_shows_only_its_own_excerpts_past_nine_units() -> None:
    """U1 shows U1's excerpts, never U10's or U11's."""
    from tests.sealed_toy import _cite, corpus, window

    by_id, index = corpus()
    docs = window(by_id, index)
    content = []
    for n in range(11):
        content += [{"type": "text", "text": f"Point {n} is that the brass key turns twice.",
                     "citations": [_cite(docs, 0, 0)]}, {"type": "text", "text": "\n\n"}]
    _, stored, _, _ = toy_world(replies={("t01", ARMS[0]): fake_message(content=content)})
    s = stored[sheet.run_one(stored, "t01", ARMS[0])]
    assert len(s.answer.units) == 11
    shown = sheet._shown_answer("Q", s.answer, s.docs)
    assert [[x["id"] for x in u["excerpts"]] for u in shown["units"]] == [[f"U{i}.E1"] for i in range(1, 12)]


def test_sitting_two_shows_the_key_and_reference_as_c_sees_them(world) -> None:
    _, _, graded, _ = world
    payload, picked = cli4_human.practice_payload(world)
    for qid in dict.fromkeys(q for _, q, _ in picked):
        shown, g = payload["questions"][sheet.question_token(qid)], graded[qid]
        assert shown["key"] == [{"id": n.id, "text": n.text, "essential": n.essential,
                                 "alternatives": list(n.alternatives)} for n in g.key]
        assert shown["reference"] == [{"id": f"R{i}", "heading": s.heading, "text": s.text}
                                      for i, s in enumerate(g.reference, start=1)]
        c_view = render_correctness(shown["text"], g.key, g.reference, "")
        for n in shown["key"]:  # the script writes each nugget's line the way C's request does
            alt = f" Alternatives: {' | '.join(n['alternatives'])}" if n["alternatives"] else ""
            assert f"{n['id']} ({'essential' if n['essential'] else 'supporting'}): {n['text']}{alt}" in c_view
    assert '" Alternatives: "' in SCRIPT and '" | "' in SCRIPT
    assert any(n["alternatives"] for q in payload["questions"].values() for n in q["key"])


def test_answer_order_follows_the_sha256_rules_and_never_the_arm(world) -> None:
    payload, picked = cli4_human.practice_payload(world)
    cids = [cid for cid, _, _ in picked]
    by_sha = sorted(cids, key=lambda c: sha(f"sitting1:{c}"))
    assert payload["sittings"]["1"]["answers"] == [sheet.token(c) for c in by_sha]
    arm_of = {sheet.token(cid): arm for cid, _, arm in picked}
    first_arms = []
    for step, qid in zip(payload["sittings"]["2"]["answers"], dict.fromkeys(q for _, q, _ in picked), strict=True):
        mine = sorted(cid for cid, q, _ in picked if q == qid)
        if int(sha(f"sitting2:{qid}"), 16) % 2:
            mine.reverse()
        assert step == {"question": sheet.question_token(qid), "answers": [sheet.token(c) for c in mine]}
        first_arms.append(arm_of[step["answers"][0]])
    assert sorted(first_arms) == sorted(ARMS)  # in the toy, each arm comes first once
    assert payload["sittings"]["1"]["practice"] == [] and payload["sittings"]["2"]["practice"] == []


def test_sitting_two_reverses_a_questions_answers_when_its_hash_is_odd() -> None:
    parity = {q.id: int(sha(f"sitting2:{q.id}"), 16) % 2 for q in QUESTIONS}
    odd, even = (next(q for q, p in parity.items() if p == want) for want in (1, 0))
    assert sheet.sitting_two_order(odd, ["a", "b"]) == ["b", "a"] == sheet.sitting_two_order(odd, ["b", "a"])
    assert sheet.sitting_two_order(even, ["b", "a"]) == ["a", "b"] == sheet.sitting_two_order(even, ["a", "b"])


def test_a_golden_sheet_opens_each_sitting_with_the_practice_regrade_then_the_n_drawn_questions(world) -> None:
    _, stored, _, _ = world
    p = golden(world)
    tokens = {q: {sheet.token(sheet.run_one(stored, q, a)) for a in ARMS} for q in ("t01", "t02", "t03", "t04")}
    assert p["kind"] == "golden" and p["n_questions"] == 2
    s1, s2 = p["sittings"]["1"], p["sittings"]["2"]
    assert set(s1["practice"]) == tokens["t01"] | tokens["t03"] and set(s1["answers"]) == tokens["t04"] | tokens["t02"]
    assert [s["question"] for s in s2["practice"]] == [sheet.question_token(q) for q in ("t01", "t03")]
    assert [s["question"] for s in s2["answers"]] == [sheet.question_token(q) for q in ("t04", "t02")]  # draw order
    with pytest.raises(sheet.SheetError, match="re-grading"):
        sheet.build_payload("golden", [])
    with pytest.raises(sheet.SheetError, match="only the practice"):
        sheet.build_payload("practice", [object()], practice=[object()])
    with pytest.raises(sheet.SheetError, match="kind"):
        sheet.build_payload("pilot", [])


def test_the_payload_refuses_what_the_draw_or_sitting_two_cant_grade(world) -> None:
    questions, stored, graded, _ = world
    by_id = {q.id: q for q in questions}
    run1 = {(q, a): sheet.run_one(stored, q, a) for q in by_id for a in ARMS}
    with pytest.raises(sheet.SheetError, match="no key"):
        sheet.sheet_question(by_id["t05"], graded["t05"], stored, [run1[("t05", ARMS[0])]])
    ok = sheet.sheet_question(by_id["t01"], graded["t01"], stored, [run1[("t01", a)] for a in ARMS])
    with pytest.raises(sheet.SheetError, match="twice"):
        sheet.build_payload("practice", [ok, ok])
    with pytest.raises(sheet.SheetError, match="at least one"):
        sheet.build_payload("practice", [])
    with pytest.raises(sheet.SheetError, match="no answer on the sheet"):
        sheet.build_payload("golden", [sheet.sheet_question(by_id["t02"], graded["t02"], stored, [])], practice=[ok])
    # The draw leaves out a code-flagged abstention, on any sheet.
    _, flagged, _, _ = toy_world(replies={("t02", ARMS[1]): abstention()})
    gave_up = sheet.sheet_question(by_id["t02"], graded["t02"], flagged, [run1[("t02", a)] for a in ARMS])
    for kind, qs, practice in (("practice", [gave_up], []), ("golden", [gave_up], [ok])):
        with pytest.raises(sheet.SheetError, match="code-flagged abstention, which the draw leaves out"):
            sheet.build_payload(kind, qs, practice=practice)
    # A truncated answer stays drawn on a golden sheet, but the dry run's practice answers all have something to
    # grade: the practice draw leaves such an answer out.
    _, cut, _, _ = toy_world(replies={("t02", ARMS[1]): truncated()})
    short = sheet.sheet_question(by_id["t02"], graded["t02"], cut, [run1[("t02", a)] for a in ARMS])
    assert sheet.build_payload("golden", [short], practice=[ok])["answers"][sheet.token(run1[("t02", ARMS[1])])] \
        == {"question": sheet.question_token("t02"), "status": "truncated", "text": "", "units": []}
    for kind, qs, practice in (("practice", [short], []), ("golden", [ok], [short])):
        with pytest.raises(sheet.SheetError, match="practice answer A[0-9a-f]{10} is truncated"):
            sheet.build_payload(kind, qs, practice=practice)


def test_an_answer_with_nothing_to_grade_keeps_its_place_in_both_sittings_and_shows_only_its_status() -> None:
    """A refused, empty, truncated or errored run-1 answer stays drawn (PLAN.md, "The draw": only a code-flagged
    abstention leaves it); the sheet shows its status, no text."""
    w = nothing_world()
    _, stored, _, _ = w
    requests = sheet.run_one_requests(toy_lines(QUESTIONS))
    p = golden(w)
    status = {(q, a): p["answers"][sheet.token(requests[(q, a)])]["status"] for q in ("t04", "t02") for a in ARMS}
    assert status == {("t04", ARMS[0]): "ok", ("t04", ARMS[1]): "truncated", ("t02", ARMS[0]): sheet.ERRORED,
                      ("t02", ARMS[1]): "empty"}
    assert requests[("t02", ARMS[0])] not in stored  # errored: no answer at all
    for (q, a), s in status.items():
        shown = p["answers"][sheet.token(requests[(q, a)])]
        assert shown["question"] == sheet.question_token(q)
        if s != "ok":
            assert shown == {"question": sheet.question_token(q), "status": s, "text": "", "units": []}
    # Every drawn answer keeps its place: sitting 1 by the sha256 rule, sitting 2 one step per question, so a
    # question whose two answers both hold nothing to grade is still asked "is this key right?".
    drawn = [requests[(q, a)] for q in ("t04", "t02") for a in ARMS]
    assert p["sittings"]["1"]["answers"] == [sheet.token(c) for c in sheet.sitting_one_order(drawn)]
    assert p["sittings"]["2"]["answers"] == [
        {"question": sheet.question_token(q), "answers": [sheet.token(c) for c in sheet.sitting_two_order(
            q, [requests[(q, a)] for a in ARMS])]} for q in ("t04", "t02")]
    html = sheet.render(p).decode("utf-8")
    assert "Lanterns hum at dusk" not in html  # the truncated text is never shown
    # The sheet's script times such an answer and asks it for no label.
    e1, e2 = toy_export(p, 1), toy_export(p, 2)
    labelled = {t for t, a in p["answers"].items() if a["status"] == "ok"}
    assert set(e1["answers"]) | set(e1["practice"]) == set(e2["answers"]) | set(e2["practice"]) == labelled
    assert set(e1["times"]["answers"]) == set(e2["times"]["answers"]) == set(p["answers"])
    assert set(e2["keys"]) == {sheet.question_token(q) for q in ("t04", "t02")}


def test_the_golden_draw_leaves_out_only_code_flagged_abstentions() -> None:
    """The registered draw rule (PLAN.md, "The draw"): abstained = the code flag alone."""
    questions, stored, _, s_hhr = golden_world()
    requests = sheet.run_one_requests(toy_lines())
    plain = sheet.golden_draw(questions, s_hhr, requests, stored)
    candidates = [human.Candidate(q.id, q.style, s_hhr[q.id] in ("yes", "partly")) for q in questions]
    assert [q for q, _ in plain] == list(human.draw(candidates, {}, ARMS).order) and len(plain) == 12
    assert all(arms == {a: requests[(q, a)] for a in ARMS} for q, arms in plain)
    first, second = plain[0][0], plain[1][0]
    # Nothing to grade, but no code flag: both arms stay drawn, in the same order.
    w = golden_world(replies={(first, ARMS[1]): truncated(), (second, ARMS[0]): fake_message("")},
                     errored=[(second, ARMS[1])])
    assert sheet.golden_draw(w[0], w[3], requests, w[1]) == plain
    # One arm's code-flagged abstention drops that arm; both arms' drop the question (for the next in its stratum:
    # the toy has only 12 questions, so none is left to take its place).
    w = golden_world(replies={(first, ARMS[1]): abstention(), (second, ARMS[0]): abstention(),
                              (second, ARMS[1]): abstention()})
    flagged = dict(sheet.golden_draw(w[0], w[3], requests, w[1]))
    assert list(flagged[first]) == [ARMS[0]] and second not in flagged and len(flagged) == 11
    assert list(flagged) == list(human.draw(candidates, {first: [ARMS[1]], second: list(ARMS)}, ARMS).order)
    with pytest.raises(sheet.SheetError, match="no run-1 request"):
        sheet.golden_draw(questions, s_hhr, {k: v for k, v in requests.items() if k != (first, ARMS[0])}, stored)
    with pytest.raises(sheet.SheetError, match="v3-sufficiency"):
        sheet.golden_draw(questions, {**s_hhr, first: None}, requests, stored)
    with pytest.raises(sheet.SheetError, match="duplicates"):
        sheet.run_one_requests([*toy_lines(), toy_lines()[0]])


def test_the_rubrics_are_the_judges_prompts_less_what_only_a_judge_returns(tmp_path) -> None:
    for judge, name in sheet.RUBRICS.items():
        prompt = (sheet.PROMPTS / name).read_text(encoding="utf-8")
        shown = sheet.rubric_text(judge)
        cut = [line for line in prompt.splitlines() if line.startswith(sheet._CUT[judge])]
        assert len(cut) == 3 and not any(line in shown for line in cut)
        for line in prompt.splitlines():
            if line.strip() and line not in cut and not line.startswith(sheet._FIRST_SENTENCE[judge]):
                assert line in shown.splitlines(), line  # every other line word for word
        assert "quote" not in shown and "reason:" not in shown and "structured output" not in shown
    contradiction = [line for line in sheet.rubric_text("C").splitlines() if line.startswith("- contradiction:")]
    assert contradiction == ["- contradiction: present is true if the answer states something about FastAPI that the "
                             "reference contradicts."]
    # A changed prompt is refused, not silently cut somewhere else.
    for name in sheet.RUBRICS.values():
        (tmp_path / name).write_text((sheet.PROMPTS / name).read_text(encoding="utf-8").replace("- reason:", "- why:"),
                                     encoding="utf-8")
    with pytest.raises(sheet.SheetError, match="rubric changed"):
        sheet.rubrics(tmp_path)


def test_the_forms_offer_fs_levels_cs_enums_and_a_guess_with_a_dont_know(world) -> None:
    f_schema = json.loads((sheet.PROMPTS / "judge-F-v1.schema.json").read_text(encoding="utf-8"))
    c_schema = json.loads((sheet.PROMPTS / "judge-C-v1.schema.json").read_text(encoding="utf-8"))["properties"]
    assert f_schema["properties"]["units"]["items"]["properties"]["support"]["enum"] == list(SUPPORT_LEVELS)
    c = sheet.choices()
    assert c["support"] == ["supported", "partial", "unsupported", "contradicted"]  # code sets uncited and n/a
    assert c["conveyed"] == c_schema["nuggets"]["items"]["properties"]["conveyed"]["enum"]
    assert c["abstention"] == c_schema["abstention"]["enum"] and c["resolves"] == c_schema["resolves"]["enum"]
    assert [g["value"] for g in c["guess"]] == [*ARMS, "cant-tell"]
    assert [g["label"] for g in c["guess"]] == ["hhr", "baseline", "can't tell"]
    payload, _ = cli4_human.practice_payload(world)
    assert payload["choices"] == c and payload["rubric"] == sheet.rubrics()


# ---------------------------------------------------------------------------------------------------- blinding


def test_the_sheet_shows_no_custom_id_condition_model_or_verdict_and_arm_words_only_as_the_guess(world) -> None:
    _, stored, _, s_hhr = world
    payload, picked = cli4_human.practice_payload(world)
    html = sheet.render(payload).decode("utf-8")
    for cid, s in stored.items():
        assert cid not in html and cid[1:57] not in html and s.line.request_key not in html
    for name in (set(PILOT_CONDITIONS) | set(params.CONDITIONS)) - set(ARMS):
        assert name not in html, name
    assert all(html.count(arm) == 1 for arm in ARMS)  # once each: the guess's options
    without_guess = {**payload, "choices": {k: v for k, v in payload["choices"].items() if k != "guess"}}
    assert not re.search(r"hhr|base-|baseline", json.dumps(without_guess) + SCRIPT, re.I)
    assert not re.search(r"claude|haiku|opus|sonnet", html, re.I)
    assert not re.search(r"verdict|sample|condition|custom_id|answerable", json.dumps(payload))


def test_nothing_on_the_sheet_depends_on_which_arm_wrote_an_answer(world) -> None:
    """Rename every arm in the store: the sheet doesn't change, because it never reads an arm."""
    _, stored, _, _ = world
    renamed = toy_world(conditions={ARMS[0]: "arm-x", ARMS[1]: "arm-y"})
    assert {s.line.condition for s in renamed[1].values()} == {"arm-x", "arm-y"}
    payload, picked = cli4_human.practice_payload(world)

    def same_answers(w):
        questions, st, graded, _ = w
        by_id = {q.id: q for q in questions}
        qs = dict.fromkeys(q for _, q, _ in picked)
        shown = [sheet.sheet_question(by_id[q], graded[q], st, [c for c, qq, _ in picked if qq == q]) for q in qs]
        return sheet.build_payload("practice", shown)

    assert sheet.render(same_answers(renamed)) == sheet.render(same_answers(world)) == sheet.render(payload)


def test_text_that_looks_like_markup_stays_text(world) -> None:
    nasty = "Run it: </script><script>alert(1)</script> & <!-- {{csp}} --> \u2028 done."
    w = toy_world(replies={("t01", ARMS[0]): fake_message(nasty)})
    payload, picked = cli4_human.practice_payload(w)
    assert any(q == "t01" for _, q, _ in picked)
    html = sheet.render(payload).decode("utf-8")
    assert html.count("</script>") == 3 and "alert(1)" in html and "<!--" not in html
    assert "\\u003c/script\\u003e" in html
    back = sheet.payload_from_html(html.encode("utf-8"))
    assert back == json.loads(canonical(payload)) and nasty in json.dumps(back, ensure_ascii=False)
    assert html.count("Content-Security-Policy") == 1


# ---------------------------------------------------------------------------------------------------- the page


def test_the_policy_blocks_every_request_and_pins_the_one_script_and_style(world) -> None:
    payload, _ = cli4_human.practice_payload(world)
    html = sheet.render(payload).decode("utf-8")
    meta = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', html)
    policy = dict(d.split(" ", 1) for d in meta.group(1).split("; "))
    assert all(policy[d] == "'none'" for d in ("default-src", "connect-src", "form-action", "base-uri"))
    assert policy["require-trusted-types-for"] == "'script'"
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    styles = re.findall(r"<style>(.*?)</style>", html, re.S)
    assert len(scripts) == 1 and len(styles) == 1 and scripts[0] == SCRIPT and SCRIPT.isascii()

    def pinned(text: str) -> str:
        return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii") + "'"

    assert policy["script-src"] == pinned(scripts[0]) and policy["style-src"] == pinned(styles[0])
    assert meta.start() < html.index("<style>") < html.index("<script")
    assert len(re.findall(r"<script\b", html)) == 3  # the script and two data blocks, which never run
    assert len(re.findall(r'<script type="application/json" id="(?:payload|meta)">', html)) == 2
    # Nothing in the page can load or send anything, or write markup from data.
    lower = TEMPLATE.lower()
    for tag in ("<link", "<img", "<iframe", "<object", "<embed", "<base", "<form", "<audio", "<video", "<source"):
        assert tag not in lower, tag
    assert not re.search(r"\b(?:src|href|action|srcset|style)\s*=\s*[\"']", TEMPLATE)
    for api in ("fetch(", "XMLHttpRequest", "WebSocket", "EventSource", "sendBeacon", "import(", "Worker(",
                "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "Function(", "http:",
                "https:", "url(", "@import", "window.open", ".style.", "setAttribute"):
        assert api not in TEMPLATE, api


def test_the_script_reads_only_what_the_payload_holds(world) -> None:
    payload = golden(world)
    top = set(re.findall(r"\bP\.(\w+)", SCRIPT))
    assert top == {"sittings", "answers", "questions", "choices", "rubric", "kind"} and top <= set(payload)
    assert set(re.findall(r"\bP\.choices\.(\w+)", SCRIPT)) == set(payload["choices"])
    assert set(re.findall(r"\bP\.rubric\.(\w+)", SCRIPT)) == set(payload["rubric"])
    fields = {"question", "status", "text", "units", "id", "heading", "excerpts", "key", "reference", "essential",
              "alternatives", "value", "label"}
    assert all(re.search(rf"\.{f}\b", SCRIPT) for f in fields)
    assert 'P.sittings[String(n)][block]' in SCRIPT and '["practice", "answers"]' in SCRIPT


def test_both_sittings_forms_are_on_the_sheet() -> None:
    support, correctness = js_function("renderSupport"), js_function("renderCorrectness")
    assert "P.choices.support" in support and "P.choices.guess" in support and "Which pipeline" in support
    assert "Uncited (set by code)" in support and "A heading: not a claim (set by code)" in support
    assert "Key" in correctness and "Reference" in correctness and "pinned" in correctness
    card = js_function("answerCard")
    assert all(f"P.choices.{c}" in card for c in ("conveyed", "abstention", "resolves")) and "Contradiction" in card
    assert "Is this key right?" in js_function("finishCard")
    # The answers come one at a time, each only once the one before it is locked, and the key question only once
    # every answer is: pinned whole, since the importer can't see when the key verdict was given.
    loop = ('    let open = false;\n'
            '    step.answers.forEach((tok, i) => {\n'
            '      if (open) return; /* the next answer appears only once this one is locked */\n'
            '      if (locked(tok)) {\n'
            '        add(right, el("p", "locked", "Answer " + (i + 1) + ": " + (graded(tok) ? "locked." : '
            'P.answers[tok].status\n'
            '          + ", nothing to grade.")));\n'
            '      } else {\n'
            '        open = true;\n'
            '        add(right, graded(tok) ? answerCard(q, tok, i) : nothingCard(tok, "Answer " + (i + 1), false));\n'
            '      }\n'
            '    });\n'
            '    if (!open) add(right, finishCard(step));\n')
    assert loop in correctness and correctness.count("finishCard(") == 1 and SCRIPT.count("finishCard(") == 2
    assert 'const asks = step.block === "answers";' in js_function("finishCard")
    assert "for (const tok of step.answers) S.times[tok].done = t;" in js_function("finishCard")  # every answer
    assert "const locked = (tok) => graded(tok) ? !!S.labels[tok] : !!(S.times[tok] && S.times[tok].locked);" in SCRIPT


def test_an_answer_with_nothing_to_grade_shows_its_status_and_takes_no_labels() -> None:
    assert 'const graded = (tok) => P.answers[tok].status === "ok";' in SCRIPT
    card = js_function("nothingCard")
    assert '"Status: " + P.answers[tok].status + ". Nothing to grade (set by code)."' in card and '"Go on"' in card
    assert "shown(tok);" in card and "S.times[tok].locked = now();" in card and "S.labels" not in card
    assert "if (isDone) S.times[tok].done = S.times[tok].locked;" in card and "advance();" in card
    support = js_function("renderSupport")
    assert support.index("if (!graded(tok)) {") < support.index("shown(tok);")  # before any form is built
    assert 'nothingCard(tok, "Answer " + (step.index + 1) + " of " + step.count, true)' in support
    assert "if (S.labels[tok]) (step.block" in js_function("exportObject")  # exported only with labels


def test_sitting_two_opens_only_once_sitting_one_is_finished() -> None:
    """Sitting 1 never sees the key or the reference (PLAN.md, "Sitting 1, support"), so the sheet won't open
    sitting 2 before sitting 1 is finished: not from the start page, nor by resuming a sitting-2 export."""
    assert "return !!(st && st.finished);" in js_function("oneFinished") and "saved(1)" in js_function("oneFinished")
    start = js_function("renderStart")
    assert "go.disabled = n === 2 && !oneFinished();" in start and "Opens once sitting 1 is finished" in start
    assert js_function("openSitting").startswith("function openSitting(n) {\n    if (n === 2 && !oneFinished()) "
                                                 "return;\n")
    resume = js_function("resume")
    assert 'if (e.sitting === 2 && !oneFinished()) return say("Sitting 2 opens once sitting 1 is finished' in resume
    # Sitting 1 is finished only when no answer is left, and a resumed export keeps its finish time.
    assert js_function("advance").startswith("function advance() {\n    if (!current() && !S.finished) "
                                             "S.finished = now();\n")
    assert "finished: e.times.finished," in resume
    assert resume.index("!oneFinished()") < resume.index("S = {sitting: e.sitting")
    # A browser that keeps nothing still knows sitting 1 is finished: the page keeps its own copy.
    assert "kept[S.sitting] = JSON.stringify(S);" in js_function("save")
    assert "return kept[n] ? JSON.parse(kept[n]) : null;" in js_function("saved")


def test_a_stray_click_or_key_never_picks_a_label() -> None:
    """Found driving the sheet in a real browser: a double-click's second click, or a click just after a step
    changes, lands on the next step's controls; and a radio left focused turns the arrow keys into picks."""
    assert "quietUntil = Date.now() + 500;" in js_function("advance")
    guard = ('  document.addEventListener("click", (e) => {\n'
             '    if (e.detail > 1 || Date.now() < quietUntil) {\n'
             '      e.preventDefault();\n'
             '      e.stopImmediatePropagation();\n'
             '    }\n'
             '  }, true);\n')
    assert guard in SCRIPT  # capture phase, before any control's own listener
    radio = js_function("radios")
    assert 'fs.addEventListener("pointerup", () => setTimeout(() => {' in radio
    assert "if (fs.contains(document.activeElement)) document.activeElement.blur();" in radio


def test_the_page_keeps_backups_apart_and_the_rubrics_open() -> None:
    export = js_function("exportNow")
    assert '"-unfinished-" + all.filter((s) => stepDone(S, s)).length + "-of-" + all.length' in export
    assert '(S.finished ? ""' in export  # a finished sitting keeps the name the importer's steps use
    assert 'for (const old of main.querySelectorAll("details.card")) old.remove();' in export
    assert 'area.name = "export";' in export
    assert "d.open = !!opened[summary];" in js_function("details")
    assert 'input.value = "";' in js_function("renderStart")  # the same file can be picked again


def test_the_script_exports_exactly_the_fields_the_importer_reads() -> None:
    assert re.search(r'const EXPORT_FORMAT = "([^"]+)";', SCRIPT).group(1) == sheet.EXPORT_FORMAT
    assert quoted_keys(js_function("exportObject")) == EXPORT_KEYS | TIME_KEYS | ANSWER_TIME_KEYS
    assert quoted_keys(js_function("shown")) == ANSWER_TIME_KEYS
    assert quoted_keys(js_function("supportLabels")) == SUPPORT_KEYS | UNIT_KEYS
    assert quoted_keys(js_function("correctnessLabels")) == CORRECTNESS_KEYS
    assert quoted_keys(js_function("finishCard")) == {"right"}
    labels = js_function("supportLabels")
    assert '"n/a"' in labels and '"uncited"' in labels and "u.heading" in labels  # code's fixed values
    assert '"keys": S.sitting === 2 ? S.keys : {}' in js_function("exportObject")
    assert 'replace(/\\.\\d+Z$/, "Z")' in SCRIPT  # whole seconds, UTC
    assert 'type = "text"' not in SCRIPT and "prompt(" not in SCRIPT  # no free text can enter a label


def test_the_toy_export_has_the_scripts_shape_and_lock_order(world) -> None:
    payload, _ = cli4_human.practice_payload(world)
    gold = golden(world)
    for p in (payload, gold, golden(nothing_world())):
        e1, e2 = toy_export(p, 1), toy_export(p, 2)
        assert e1["times"]["finished"] < e2["times"]["started"]  # sitting 2 opens once sitting 1 is finished
        for e, n in ((e1, 1), (e2, 2)):
            assert set(e) == EXPORT_KEYS and e["sitting"] == n and e["payload_sha256"] == sheet.payload_sha256(p)
            assert set(e["times"]) == TIME_KEYS
            assert all(set(t) == ANSWER_TIME_KEYS for t in e["times"]["answers"].values())
            block = p["sittings"][str(n)]
            want = {b: set(block[b]) if n == 1 else {t for s in block[b] for t in s["answers"]} for b in block}
            assert set(e["times"]["answers"]) == want["practice"] | want["answers"]
            labelled = {b: {t for t in want[b] if p["answers"][t]["status"] == sheet.OK} for b in want}
            assert {b: set(e[b]) for b in ("practice", "answers")} == labelled
        assert all(set(lab) == SUPPORT_KEYS and all(set(u) == UNIT_KEYS for u in lab["units"].values())
                   for lab in (*e1["practice"].values(), *e1["answers"].values()))
        assert all(set(lab) == CORRECTNESS_KEYS for lab in (*e2["practice"].values(), *e2["answers"].values()))
        assert e1["keys"] == {} and set(e2["keys"]) == {s["question"] for s in p["sittings"]["2"]["answers"]}
        for step in p["sittings"]["2"]["practice"] + p["sittings"]["2"]["answers"]:
            t = [e2["times"]["answers"][tok] for tok in step["answers"]]
            assert all(a["locked"] <= b["shown"] for a, b in zip(t, t[1:]))  # never shown before the last locked


# ---------------------------------------------------------------------------------------------------- the dry run


def test_the_dry_run_grades_run_one_of_both_arms_on_two_keyed_pilot_questions(world) -> None:
    questions, keyed, s_hhr, stored = draw_args(world)
    assert "t05" not in keyed  # no key, so sitting 2 couldn't grade it
    picked = sheet.practice_draw(questions, keyed, s_hhr, stored)
    expected = human.draw([human.Candidate(q.id, q.style, s_hhr[q.id] in ("yes", "partly"))
                           for q in questions if q.id in keyed], {}, ARMS, n=2)
    assert [qid for qid, _ in picked] == list(expected.order) and len(picked) == sheet.PRACTICE_QUESTIONS
    assert "t03" in expected.order  # the one question S says hhr's window can't answer has its own stratum
    for qid, arms in picked:
        assert list(arms) == list(ARMS)
        for arm, cid in arms.items():
            line = stored[cid].line
            assert (line.condition, line.question, line.sample) == (arm, qid, 0)  # run 1, never hhr's second run
    payload, rows = cli4_human.practice_payload(world)
    assert rows == [(cid, qid, arm) for qid, arms in picked for arm, cid in arms.items()] and len(rows) == 4
    assert payload["kind"] == "practice" and payload["n_questions"] == 2


def test_the_dry_run_leaves_out_an_arm_with_nothing_to_practise_on_and_replaces_a_question_with_none(world) -> None:
    """The practice draw only (sheet.nothing_to_grade): the golden draw keeps such an answer, shown by its status."""
    first, second = [qid for qid, _ in sheet.practice_draw(*draw_args(world))]
    for broken in (abstention(), truncated()):
        w = toy_world(replies={(first, ARMS[1]): broken})
        picked = dict(sheet.practice_draw(*draw_args(w)))
        assert list(picked[first]) == [ARMS[0]] and second in picked  # kept, graded on hhr alone
        payload, rows = cli4_human.practice_payload(w)
        step = next(s for s in payload["sittings"]["2"]["answers"] if s["question"] == sheet.question_token(first))
        assert len(step["answers"]) == 1 and len(rows) == 3
    w = toy_world(replies={(second, ARMS[0]): abstention(), (second, ARMS[1]): truncated()})
    picked = [qid for qid, _ in sheet.practice_draw(*draw_args(w))]
    assert second not in picked and len(picked) == 2  # replaced: it holds nothing to grade
    questions, keyed, s_hhr, stored = draw_args(world)
    with pytest.raises(sheet.SheetError, match="sufficiency"):
        sheet.practice_draw(questions, keyed, {**s_hhr, "t01": None}, stored)
    with pytest.raises(sheet.SheetError, match="pilot store"):
        sheet.practice_draw(questions, keyed, s_hhr, {})


def test_the_sheet_is_written_whole_and_only_outside_the_project(world, tmp_path, monkeypatch) -> None:
    payload, _ = cli4_human.practice_payload(world)
    path, digest = sheet.write_sheet(tmp_path / "sheets", payload)
    again, digest_again = sheet.write_sheet(tmp_path / "sheets", payload)
    assert path == again and path.name == "practice-sheet.html" and not list(path.parent.glob("*.tmp"))
    assert digest == digest_again == hashlib.sha256(path.read_bytes()).hexdigest() == sheet.sheet_sha256(payload)
    for inside in (sheet.PROJECT, STAGE / "human", sheet.PROJECT / "golden" / "sheets"):
        with pytest.raises(sheet.SheetError, match="outside"):
            sheet.write_sheet(inside, payload)
    # Nor anywhere in the git work tree that holds the project.
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "lab" / "Stage 4").mkdir(parents=True)
    monkeypatch.setattr(sheet, "STAGE", repo / "lab" / "Stage 4")
    monkeypatch.setattr(sheet, "PROJECT", repo / "lab")
    with pytest.raises(sheet.SheetError, match="outside"):
        sheet.write_sheet(repo / "elsewhere", payload)
    assert sheet.write_sheet(tmp_path / "beside", payload)[1] == digest


def test_a_sheet_is_replaced_whole_or_not_at_all(world, tmp_path, monkeypatch) -> None:
    payload, _ = cli4_human.practice_payload(world)
    path, _ = sheet.write_sheet(tmp_path / "sheets", payload)
    old = path.read_bytes()

    def fail(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(sheet.os, "replace", fail)  # the write stops between <name>.tmp and the swap
    with pytest.raises(OSError, match="disk full"):
        sheet.write_sheet(tmp_path / "sheets", {**payload, "n_questions": 3})
    assert path.read_bytes() == old


def test_the_project_is_recognised_however_its_path_is_cased(tmp_path, monkeypatch) -> None:
    """On a case-insensitive disk (the macOS default) another spelling of the project's path is the project."""
    project = tmp_path / "Proj"
    (project / "Stage 4").mkdir(parents=True)
    monkeypatch.setattr(sheet, "PROJECT", project)
    monkeypatch.setattr(sheet, "STAGE", project / "Stage 4")
    for top, below in (("proj", "sheets"), ("PROJ", "Stage 4/new/sheets")):
        out = tmp_path / top / below
        if (tmp_path / top).exists():  # this disk ignores case: the same folder as Proj
            with pytest.raises(sheet.SheetError, match="outside"):
                sheet.outside_project(out)
        else:  # a case-sensitive disk: another folder
            assert sheet.outside_project(out) == out.resolve()
    with pytest.raises(sheet.SheetError, match="outside"):
        sheet.outside_project(project / "sheets" / "not there yet")
    assert sheet.outside_project(tmp_path / "beside") == (tmp_path / "beside").resolve()


# ---------------------------------------------------------------------------------------------------- the command


@pytest.fixture
def practice_cli(world, monkeypatch):
    monkeypatch.setattr(cli4, "console", Console(width=250))
    monkeypatch.setattr(cli4_human, "practice_world", lambda: world)
    return world


def test_human_practice_writes_the_sheet_and_prints_only_question_ids(practice_cli, tmp_path) -> None:
    out = tmp_path / "dry-run"
    r = runner.invoke(cli.app, ["human", "practice", "--out", str(out)])
    assert r.exit_code == 0, r.output
    data = (out / "practice-sheet.html").read_bytes()
    payload, rows = cli4_human.practice_payload(practice_cli)
    assert data == sheet.render(payload)
    assert hashlib.sha256(data).hexdigest() in r.output and sheet.payload_sha256(payload) in r.output
    assert all(qid in r.output for _, qid, _ in rows)
    assert not any(cid in r.output or arm in r.output for cid, _, arm in rows)


def test_human_practice_refuses_a_folder_inside_the_project(practice_cli) -> None:
    r = runner.invoke(cli.app, ["human", "practice", "--out", str(STAGE / "dry-run-sheet")])
    assert r.exit_code == 1 and "outside" in r.output
    assert not (STAGE / "dry-run-sheet").exists()


def test_the_command_line_lists_human_after_stage_4s_commands() -> None:
    r = runner.invoke(cli.app, ["--help"])
    assert r.exit_code == 0 and "human" in r.output
    r = runner.invoke(cli.app, ["human", "--help"])
    assert r.exit_code == 0 and "practice" in r.output
    names = [g.name for g in cli.app.registered_groups]
    assert names.count("human") == 1 and names.index("human") > names.index("batch")
