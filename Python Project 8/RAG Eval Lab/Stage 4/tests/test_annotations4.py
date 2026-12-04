"""The golden v3 annotation readers: the shared constants, the toy files' round trips, every refusal, S's
lookup and the cite grades."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from raglab import annotations4 as a4
from raglab import params
from raglab.golden import default_golden_path, load_golden
from raglab.judge import Nugget, quote_holds
from raglab.judgeplan import Graded, graded_questions, reference_sections
from tests import golden_toy as toy


def at(doc, *path):
    for key in path:
        doc = doc[key]
    return doc


def setting(*path, value):
    def mutate(doc):
        at(doc, *path[:-1])[path[-1]] = value
        return doc
    return mutate


def dropping(*path):
    def mutate(doc):
        del at(doc, *path[:-1])[path[-1]]
        return doc
    return mutate


def renaming(*path, to):
    def mutate(doc):
        parent = at(doc, *path[:-1])
        parent[to] = parent.pop(path[-1])
        return doc
    return mutate


def doing(change):
    def mutate(doc):
        change(doc)
        return doc
    return mutate


def refused(tmp_path: Path, load, name: str, doc, write=toy.write_json) -> str:
    path = write(tmp_path / name, doc)
    with pytest.raises(a4.AnnotationFileError) as caught:
        load(path)
    return str(caught.value)


# ---------------------------------------------------------------------------------------------------- constants


def test_s_judges_each_window_once_and_every_arm_takes_the_s_of_the_window_it_sends() -> None:
    from raglab.windows import CONDITIONS

    def window(name: str) -> tuple:
        return CONDITIONS[name].pipeline, CONDITIONS[name].budget  # what decides the packed spans (windows.py:86-107)

    assert set(a4.S_SHARED) == set(params.CONDITIONS)
    sent = {window(c) for c in params.CONDITIONS if not CONDITIONS[c].closed}
    assert len(a4.S_CONDITIONS) == len(sent) and {window(c) for c in a4.S_CONDITIONS} == sent
    for arm, s in a4.S_SHARED.items():
        if CONDITIONS[arm].closed:
            assert s is None  # closed-book has no window, so no S (PLAN.md:910-911)
        else:
            assert s in a4.S_CONDITIONS and window(s) == window(arm)
    # S judges each window as the titled, medium-effort arm sends it (PLAN.md:482-485, 489-490)
    assert all(CONDITIONS[s].titles and CONDITIONS[s].effort == "medium" and CONDITIONS[s].thinking == "adaptive"
               for s in a4.S_CONDITIONS)
    assert {a for a, s in a4.S_SHARED.items() if s == "hhr-4.8k-med"} == {
        "hhr-4.8k-med", "hhr-4.8k-off", "hhr-4.8k-low", "hhr-4.8k-high", "hhr-4.8k-xhigh", "hhr-4.8k-max"}
    assert a4.S_SHARED["base-4.8k-med-notitle"] == "base-4.8k-med" and a4.MASKED in a4.S_CONDITIONS
    with pytest.raises(TypeError):
        a4.S_SHARED["closed-med"] = "hhr-4.8k-med"  # shared by every module that reads S: read-only


def test_the_chain_windows_and_the_golden_folder(monkeypatch) -> None:
    assert a4.CHAIN_WINDOWS == ("hhr-4.8k-med", "base-4.8k-med", "bm25-4.8k-med")
    assert set(a4.CHAIN_WINDOWS) == {c for a, b, _ in params.CHAIN for c in (a, b)}
    monkeypatch.delenv("RAGLAB_HOME", raising=False)
    assert a4.GOLDEN_DIR.resolve() == default_golden_path(2).parent.resolve()


# ---------------------------------------------------------------------------------------------------- the toy


def test_the_toy_files_round_trip_in_their_committed_forms(tmp_path) -> None:
    import yaml

    paths = toy.write_all(tmp_path / "golden")
    assert sorted(paths) == ["v3-checks.json", "v3-cited.yaml", "v3-keys.json", "v3-provenance.json",
                             "v3-rekeys.json", "v3-sufficiency.json", "v3.yaml"]
    assert a4.load_sufficiency(paths["v3-sufficiency.json"]) == toy.sufficiency_doc()
    assert a4.load_keys(paths["v3-keys.json"]) == toy.keys_doc()
    assert a4.load_rekeys(paths["v3-rekeys.json"]) == toy.rekeys_doc()
    assert a4.load_checks(paths["v3-checks.json"]) == toy.checks_doc()
    assert a4.load_cited(paths["v3-cited.yaml"]) == toy.cited_doc()
    for name, path in paths.items():
        raw = path.read_bytes()
        assert raw.endswith(b"\n") and b"\r" not in raw and not path.with_name(name + ".tmp").exists()
        if name.endswith(".json"):  # the pretty form, byte for byte
            pretty = json.dumps(json.loads(raw), indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            assert raw == pretty.encode("utf-8")
    cited = yaml.safe_dump(toy.cited_doc(), sort_keys=True, allow_unicode=True, default_flow_style=False, width=4096)
    assert paths["v3-cited.yaml"].read_text(encoding="utf-8") == cited
    v3 = load_golden(paths["v3.yaml"])
    assert v3.version == 3 and paths["v3.yaml"].read_text(encoding="utf-8").startswith("# RAG Eval Lab — golden set v3")
    v2 = {q["id"]: q["judgments"] for q in toy.V2_QUESTIONS}
    for q in v3.questions:  # v2's labels plus the pool's, none changed
        assert dict(q.judgments) == v2[q.id] | toy.POOL[q.id]
    assert {q.id: q.answering for q in toy.questions()} == {q.id: q.primary for q in v3.questions}
    provenance = json.loads(paths["v3-provenance.json"].read_text(encoding="utf-8"))
    assert set(provenance) == {"plan_sha256", "annotations_sha256", "corpus_fingerprint", "judge_model", "prompts",
                               "pool", "sufficiency", "keys", "worksheets", "rejudged"}
    assert set(provenance["sufficiency"]) == {"items", "repeats", "worksheets", "pilot"}
    assert list(provenance["sufficiency"]["pilot"]) == ["pilot/sufficiency.json"]  # the pilot's S, by SHA-256
    assert set(provenance["keys"]) == {"worksheets", "references", "trims"}
    assert all(set(w) == {"label", "sha256", "entries", "prompt_sha256", "agent_id", "run_sha256", "run"}
               for w in provenance["worksheets"])
    for w in provenance["worksheets"]:  # each worksheet's run, whole, under the canonical form's SHA-256
        canonical = json.dumps(w["run"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert w["run_sha256"] == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        assert (w["run"]["label"], w["run"]["agent_id"]) == (w["label"], w["agent_id"])
    s_ids = [i for ids in provenance["sufficiency"]["worksheets"].values() for i in ids]
    assert sorted(s_ids) == sorted([*provenance["sufficiency"]["items"], *provenance["sufficiency"]["repeats"]])
    repeats = provenance["sufficiency"]["repeats"]
    twin = repeats | {o: r for r, o in repeats.items()}
    for label, ids in provenance["sufficiency"]["worksheets"].items():  # as golden-sufficiency lays them out
        assert re.fullmatch(r"sufficiency-\d{3}", label) and 0 < len(ids) <= 8
        assert not [i for i in ids if twin.get(i) in ids], label  # never a window and its repeat in one worksheet


def test_every_toy_quote_holds_where_it_claims_to() -> None:
    docs, by_id, index = toy.corpus()
    for entry in [*toy.KEYS.values(), *toy.REKEYED.values()]:
        sections = reference_sections(entry["reference"], by_id, index)
        for nugget in entry["nuggets"]:
            for q in nugget["quotes"]:
                assert quote_holds(q["quote"], sections[int(q["section"][1:]) - 1].text), q
    bodies = [docs[0].text[ref.start:ref.end] for ref in index]
    s_quotes = [v["quote"] for by_c in toy.sufficiency_doc()["windows"].values() for v in by_c.values() if v["quote"]]
    assert s_quotes and all(any(quote_holds(q, b) for b in bodies) and len(q) <= params.QUOTE_MAX_CHARS
                            for q in s_quotes)
    for c in toy.CHECKS:
        assert all(any(quote_holds(t, b) for b in bodies) for t in c.texts)
        assert quote_holds(c.quote, "\n\n".join(c.texts)) if c.states else c.quote == ""


def test_the_toy_never_writes_inside_the_project() -> None:
    with pytest.raises(ValueError, match="never inside the project"):
        toy._outside_project(a4.GOLDEN_DIR)
    with pytest.raises(ValueError, match="never inside the project"):  # refused before anything is written
        toy.write_json(a4.STAGE.parent / "no-such-folder" / "v3-keys.json", toy.keys_doc())
    with pytest.raises(ValueError, match="never inside the project"):
        toy.write_yaml(a4.STAGE / "no-such-folder" / "v3-cited.yaml", toy.cited_doc())


# ---------------------------------------------------------------------------------------------------- paths


def test_the_loaders_read_the_golden_folder_by_default(tmp_path, monkeypatch) -> None:
    folder = tmp_path / "golden"
    monkeypatch.setattr(a4, "GOLDEN_DIR", folder)
    with pytest.raises(FileNotFoundError, match="v3-sufficiency.json doesn't exist yet: S, the sufficiency audit, "
                                                "is merged by analysis/v3_annotations.py golden-merge-sufficiency"):
        a4.load_sufficiency()
    with pytest.raises(FileNotFoundError, match="v3-keys.json doesn't exist yet: the file of answer keys is merged by "
                                                "analysis/v3_annotations.py golden-merge-keys"):
        a4.load_keys()
    toy.write_all(folder, later=False)  # freeze point 2's files only
    assert a4.load_sufficiency() == toy.sufficiency_doc() and a4.load_keys() == toy.keys_doc()
    assert a4.load_rekeys() is None and a4.load_checks() is None and a4.load_cited() is None
    assert a4.rekeyed_keys(a4.load_rekeys()) == {}
    toy.write_all(folder)
    assert a4.load_rekeys() == toy.rekeys_doc() and a4.load_checks() == toy.checks_doc()
    assert a4.load_cited() == toy.cited_doc()
    assert a4.load_keys(folder / "v3-keys.json") == a4.load_keys()  # an explicit path reads the same file
    (folder / "v3-rekeys.json").write_text("[]\n", encoding="utf-8")
    assert a4.load_rekeys() == [] and a4.rekeyed_keys(a4.load_rekeys()) == {}


# ---------------------------------------------------------------------------------------------------- refusals


S_REFUSALS = {
    "a list at the top": (lambda d: [d], "the top level must be an object with provenance, windows"),
    "an unknown top key": (setting("extra", value=1), "top level: unknown key 'extra'"),
    "no consistency": (dropping("consistency"), "top level: missing 'consistency'"),
    "a bad plan hash": (setting("provenance", "plan_sha256", value="abc"), "provenance.plan_sha256: must be a SHA-256"),
    "a provenance key too many": (setting("provenance", "worksheets", value=[]), "provenance: unknown key 'worksheets'"),
    "no judge model": (setting("provenance", "judge_model", value=""), "provenance.judge_model: must be non-empty"),
    "no windows": (setting("windows", value={}), "windows: must be a non-empty object"),
    "a bad question id": (renaming("windows", "q001", to="Q1"), "windows: 'Q1' is not a golden question id"),
    "a question not an object": (setting("windows", "q001", value=[]), "windows.q001: must be an object"),
    "a window left out": (dropping("windows", "q002", "base-4.8k-med"), "windows.q002: no verdict for base-4.8k-med"),
    "a shared arm judged": (setting("windows", "q001", "hhr-4.8k-low", value={"answers": "no", "quote": ""}),
                            "windows.q001: 'hhr-4.8k-low' is not a condition S judges"),
    "closed-book judged": (setting("windows", "q001", "closed-med", value={"answers": "no", "quote": ""}),
                           "'closed-med' is not a condition S judges"),
    "a bad verdict": (setting("windows", "q001", "hybrid-4.8k-med", "answers", value="maybe"),
                      "windows.q001.hybrid-4.8k-med.answers: must be one of yes, partly, no"),
    "a no with a quote": (setting("windows", "q002", "base-4.8k-med", "quote", value="A longer tail"),
                          "windows.q002.base-4.8k-med: a 'no' carries no quote"),
    "a no with a blank quote": (setting("windows", "q002", "base-4.8k-med", "quote", value=" "),
                                "windows.q002.base-4.8k-med: a 'no' carries no quote"),
    "a yes without a quote": (setting("windows", "q001", "hhr-9.6k-med", "quote", value="  "),
                              "windows.q001.hhr-9.6k-med: a 'yes' needs the quote that shows it"),
    "a partly without a quote": (setting("windows", "q002", "hhr-4.8k-med", "quote", value=""),
                                 "a 'partly' needs the quote"),
    "a quote over 300": (setting("windows", "q001", "hhr-9.6k-med", "quote", value="x" * 301),
                         "the quote runs to 301 characters; the limit is 300"),
    "a quote not text": (setting("windows", "q001", "hhr-9.6k-med", "quote", value=None),
                         "windows.q001.hhr-9.6k-med.quote: must be text"),
    "a verdict field too many": (setting("windows", "q001", "hhr-9.6k-med", "window", value="w"),
                                 "windows.q001.hhr-9.6k-med: unknown key 'window'"),
    "repeats not a list": (setting("repeats", value={}), "repeats: must be a list"),
    "a window repeated twice": (doing(lambda d: d["repeats"].append(dict(d["repeats"][0]))), "is repeated twice"),
    "a repeat of no window": (setting("repeats", 2, "condition", value="masked-4.8k-med"),
                              "repeats[2]: q003 masked-4.8k-med has no verdict in windows"),
    "a repeat whose first isn't the verdict": (setting("repeats", 0, "first", value="no"),
                                               "repeats[0]: first is 'no', but windows holds 'yes'"),
    "a repeat with a bad second": (setting("repeats", 1, "second", value="unsure"),
                                   "repeats[1].second: must be one of yes, partly, no"),
    "a wrong n": (setting("consistency", "n", value=20), "consistency.n is 20, but repeats holds 3"),
    "a wrong agree": (setting("consistency", "agree", value=3), "consistency.agree is 3, but 2 repeats agree"),
    "a count that is a bool": (setting("consistency", "n", value=True), "consistency.n: must be a whole number"),
}


@pytest.mark.parametrize("mutate, expected", S_REFUSALS.values(), ids=list(S_REFUSALS))
def test_a_malformed_s_file_is_refused(tmp_path, mutate, expected) -> None:
    assert expected in refused(tmp_path, a4.load_sufficiency, "v3-sufficiency.json", mutate(toy.sufficiency_doc()))


def test_an_s_quote_of_exactly_300_characters_is_read(tmp_path) -> None:
    doc = setting("windows", "q001", "hhr-9.6k-med", "quote", value="x" * params.QUOTE_MAX_CHARS)(toy.sufficiency_doc())
    assert params.QUOTE_MAX_CHARS == 300  # the prompt's limit (golden/prompts/v3-sufficiency.md:10)
    assert a4.load_sufficiency(toy.write_json(tmp_path / "v3-sufficiency.json", doc)) == doc


def _four_essential(d):
    nugget = d["keys"]["q001"]["nuggets"][0]
    d["keys"]["q001"]["nuggets"] = [dict(nugget, id=f"N{i}") for i in range(1, 5)]


def _six_nuggets(d):
    nugget = d["keys"]["q001"]["nuggets"][1]
    d["keys"]["q001"]["nuggets"] += [dict(nugget, id=f"N{i}") for i in range(3, 7)]


KEY_REFUSALS = {
    "an unknown top key": (setting("notes", value=""), "top level: unknown key 'notes'"),
    "no keys": (setting("keys", value={}), "keys: must be a non-empty object of question -> key"),
    "a bad question id": (renaming("keys", "q001", to="Q1"), "keys: 'Q1' is not a golden question id"),
    "a key not an object": (setting("keys", "q001", value=[]), "keys.q001: must be an object"),
    "a key field too many": (setting("keys", "q001", "notes", value=""), "keys.q001: unknown key 'notes'"),
    "one nugget": (doing(lambda d: d["keys"]["q001"]["nuggets"].pop()), "keys.q001: 1 nuggets, not 2-5"),
    "six nuggets": (doing(_six_nuggets), "keys.q001: 6 nuggets, not 2-5"),
    "no essential nugget": (setting("keys", "q001", "nuggets", 0, "essential", value=False),
                            "keys.q001: 0 essential nuggets, not 1-3"),
    "four essential nuggets": (doing(_four_essential), "keys.q001: 4 essential nuggets, not 1-3"),
    "ids out of order": (setting("keys", "q001", "nuggets", 1, "id", value="N3"),
                         "keys.q001 nugget 2: id is 'N3'; nuggets are numbered N1, N2, ... in order"),
    "essential not a bool": (setting("keys", "q001", "nuggets", 0, "essential", value="yes"),
                             "keys.q001 nugget 1.essential: must be true or false"),
    "alternatives not a list": (setting("keys", "q002", "nuggets", 0, "alternatives", value="either"),
                                "keys.q002 nugget 1.alternatives: must be a list of non-empty texts"),
    "a blank nugget": (setting("keys", "q001", "nuggets", 0, "text", value=" "),
                       "keys.q001 nugget 1.text: must be non-empty text"),
    "a nugget field too many": (setting("keys", "q001", "nuggets", 0, "why", value="x"),
                                "keys.q001 nugget 1: unknown key 'why'"),
    "a quote from no section": (setting("keys", "q002", "nuggets", 1, "quotes", 0, "section", value="R3"),
                                "keys.q002 nugget 2: a quote names 'R3', but the reference holds R1-R2"),
    "an essential nugget short of a section": (doing(lambda d: d["keys"]["q002"]["nuggets"][0]["quotes"].pop(1)),
                                               "an essential nugget is quoted from every reference section; none from R2"),
    "a nugget with no quote": (setting("keys", "q001", "nuggets", 1, "quotes", value=[]),
                               "keys.q001 nugget 2: needs a quote from a reference section"),
    "quotes not a list": (setting("keys", "q001", "nuggets", 1, "quotes", value="R1"),
                          "keys.q001 nugget 2.quotes: must be a list of {section, quote}"),
    "a blank quote": (setting("keys", "q001", "nuggets", 1, "quotes", 0, "quote", value=""),
                      "keys.q001 nugget 2 quote.quote: must be non-empty text"),
    "no reference": (setting("keys", "q001", "reference", value=[]),
                     "keys.q001.reference: must be a non-empty list of distinct section locations"),
    "a section twice": (setting("keys", "q002", "reference", value=[toy.TAILS, toy.TAILS]),
                        "keys.q002.reference: must be a non-empty list of distinct"),
    "trimmed a bool": (setting("keys", "q001", "trimmed", value=True), "keys.q001.trimmed: must be a whole number"),
    "a removed section kept": (setting("keys", "q002", "removed_by_cap", 0, "location", value=toy.TAILS),
                               "removed_by_cap[0]: guide/kites#tails is in the reference"),
    "a removed section twice": (doing(lambda d: d["keys"]["q002"]["removed_by_cap"].append(
        dict(d["keys"]["q002"]["removed_by_cap"][0]))), "removed_by_cap[2]: guide/kites#spars is listed twice"),
    "four windows": (setting("keys", "q002", "removed_by_cap", 0, "windows", value=4),
                     "removed_by_cap[0].windows: must count the chain's windows that deliver it, 0-3"),
    "a share over 1": (setting("keys", "q002", "removed_by_cap", 0, "largest_share", value=1.5),
                       "removed_by_cap[0].largest_share: must be a fraction from 0 to 1, rounded to 6 places"),
    "a share not rounded": (setting("keys", "q002", "removed_by_cap", 0, "largest_share", value=0.1234567),
                            "removed_by_cap[0].largest_share: must be a fraction"),
    "a share with no window": (setting("keys", "q002", "removed_by_cap", 0, "windows", value=0),
                               "removed_by_cap[0]: windows 0 and largest_share 0.4375 disagree"),
    "windows with no share": (setting("keys", "q002", "removed_by_cap", 1, "windows", value=2),
                              "removed_by_cap[1]: windows 2 and largest_share 0.0 disagree"),
    "a removed field too many": (setting("keys", "q002", "removed_by_cap", 1, "trimmed", value=True),
                                 "removed_by_cap[1]: unknown key 'trimmed'"),
    "removed_by_cap not a list": (setting("keys", "q001", "removed_by_cap", value={}),
                                  "keys.q001.removed_by_cap: must be a list"),
    "a trimmed key unlisted": (setting("trimmed", value=[]),
                               "trimmed: must list exactly the questions whose key has trimmed > 0, ['q003']"),
    "trimmed unsorted": (setting("trimmed", value=["q003", "q001"]),
                         "trimmed: must be a sorted list of distinct question ids"),
    "trims that disagree": (setting("provenance", "trims", value={"q003": 2}),
                            "provenance.trims: must equal each trimmed key's count, {'q003': 1}"),
    "a zero trim": (setting("provenance", "trims", value={"q003": 0}), "provenance.trims: must map question ids"),
    "worksheets twice": (setting("provenance", "worksheets", value=["keys-01", "keys-01"]),
                         "provenance.worksheets: must be a list of distinct non-empty labels"),
    "no prompt hash": (dropping("provenance", "prompt"), "provenance: missing 'prompt'"),
    "alternatives listed without any": (setting("rest_on_alternatives", value=["q001", "q002"]),
                                        "rest_on_alternatives: q001 has no essential nugget with alternatives"),
    "alternatives only on a supporting nugget": (
        lambda d: setting("rest_on_alternatives", value=["q001", "q002"])(
            setting("keys", "q001", "nuggets", 1, "alternatives", value=["A friend can launch it for you"])(d)),
        "rest_on_alternatives: q001 has no essential nugget with alternatives"),
    "alternatives of no key": (setting("rest_on_alternatives", value=["q002", "q009"]),
                               "rest_on_alternatives: q009 has no key"),
    "alternatives unsorted": (setting("rest_on_alternatives", value=["q002", "q001"]),
                              "rest_on_alternatives: must be a sorted list"),
}


@pytest.mark.parametrize("mutate, expected", KEY_REFUSALS.values(), ids=list(KEY_REFUSALS))
def test_a_malformed_keys_file_is_refused(tmp_path, mutate, expected) -> None:
    assert expected in refused(tmp_path, a4.load_keys, "v3-keys.json", mutate(toy.keys_doc()))


def _rekeys_also(question: str, triggered: list[str], first: bool):
    def mutate(d):
        extra = copy.deepcopy(d[0])
        extra.update(question=question, triggered_by=triggered, fp2_key=copy.deepcopy(toy.KEYS[question]))
        return [extra, *d] if first else [*d, extra]
    return mutate


REKEY_REFUSALS = {
    "an object at the top": (lambda d: {"q003": d[0]}, "the top level must be a list of rebuilt keys, [] when none"),
    "out of order": (_rekeys_also("q001", [toy.BRIDLES], first=False), "entries must be sorted by question"),
    "a question twice": (_rekeys_also("q003", [toy.FIELD_FIXES], first=True), "each question once"),
    "an entry not an object": (lambda d: [[]], "[0]: must be an object with question, triggered_by"),
    "an entry field too many": (setting(0, "note", value="x"), "[0]: unknown key 'note'"),
    "a bad question id": (setting(0, "question", value="Q3"), "[0].question: must be a golden question id"),
    "nothing triggered": (setting(0, "triggered_by", value=[]), "[0].triggered_by: must be a non-empty list"),
    "triggers unsorted": (setting(0, "triggered_by", value=[toy.FIELD_FIXES, toy.BRIDLES]),
                          "[0] q003.triggered_by: must be sorted"),
    "a trigger already in the reference": (setting(0, "triggered_by", value=[toy.REPAIRS]),
                                           "guide/kites#repairs is already in the freeze-point-2 reference"),
    "a malformed rebuilt key": (setting(0, "key", "nuggets", 0, "essential", value=False),
                                "[0] q003.key: 0 essential nuggets, not 1-3"),
    "a malformed copy of the fp2 key": (dropping(0, "fp2_key", "removed_by_cap"),
                                        "[0] q003.fp2_key: missing 'removed_by_cap'"),
    "no worksheet hash": (dropping(0, "provenance", "sha256"), "[0] q003.provenance: missing 'sha256'"),
    "a bad prompt hash": (setting(0, "provenance", "prompt", value="v3-keys.md"),
                          "[0] q003.provenance.prompt: must be a SHA-256"),
}


@pytest.mark.parametrize("mutate, expected", REKEY_REFUSALS.values(), ids=list(REKEY_REFUSALS))
def test_a_malformed_rekeys_file_is_refused(tmp_path, mutate, expected) -> None:
    assert expected in refused(tmp_path, a4.load_rekeys, "v3-rekeys.json", mutate(toy.rekeys_doc()))


SWAP, LEXICAL, CROSS = (c.key for c in toy.CHECKS)  # a confirmed swap, an unconfirmed swap, a confirmed plant


def _with_key(key: str):
    def mutate(d):
        for name, value in (("confirmed", True), ("cross_unit", False), ("passage_sha256", "a" * 64), ("quotes", "")):
            d[name][key] = value
        return d
    return mutate


CHECK_REFUSALS = {
    "an unknown top key": (setting("gate", value={}), "top level: unknown key 'gate'"),
    "no quotes map": (dropping("quotes"), "top level: missing 'quotes'"),
    "a map not an object": (setting("cross_unit", value=[]), "cross_unit: must be an object of check key -> value"),
    "a candidate missing from one map": (dropping("quotes", SWAP), f"{SWAP}: missing from quotes"),
    "a shape plant": (_with_key(toy.answered("hhr-4.8k-med", "q002") + ":plant-shape:U1"), "is not a check key"),
    "a key that names no answer": (_with_key("r123s00:swap-topical:U1"), "'r123s00:swap-topical:U1' is not a check key"),
    "a key with no unit": (_with_key(toy.answered("hhr-4.8k-med", "q002") + ":swap-topical"), "is not a check key"),
    "confirmed not a bool": (setting("confirmed", SWAP, value="yes"), f"confirmed.{SWAP}: must be true or false"),
    "cross_unit not a bool": (setting("cross_unit", CROSS, value=None), f"cross_unit.{CROSS}: must be true or false"),
    "a bad passage hash": (setting("passage_sha256", LEXICAL, value="A" * 64), f"passage_sha256.{LEXICAL}: must be a SHA"),
    "a quote not text": (setting("quotes", SWAP, value=None), f"quotes.{SWAP}: must be text"),
    "a confirmed swap with a quote": (setting("quotes", SWAP, value="Wind the line"),
                                      f"{SWAP}: the passage doesn't state the claim, so its quote is \"\""),
    "a confirmed swap with a blank quote": (setting("quotes", SWAP, value=" "),
                                            f"{SWAP}: the passage doesn't state the claim, so its quote is \"\""),
    "an unconfirmed swap without one": (setting("quotes", LEXICAL, value=""),
                                        f"{LEXICAL}: the passage states the claim, so it needs the worksheet's quote"),
    "a confirmed plant without one": (setting("quotes", CROSS, value=" "),
                                      f"{CROSS}: the passage states the claim, so it needs"),
    "an unconfirmed plant with one": (setting("confirmed", CROSS, value=False),
                                      f"{CROSS}: the passage doesn't state the claim"),
    "no candidates hash": (dropping("provenance", "candidates_sha256"), "provenance: missing 'candidates_sha256'"),
}


@pytest.mark.parametrize("mutate, expected", CHECK_REFUSALS.values(), ids=list(CHECK_REFUSALS))
def test_a_malformed_checks_file_is_refused(tmp_path, mutate, expected) -> None:
    assert expected in refused(tmp_path, a4.load_checks, "v3-checks.json", mutate(toy.checks_doc()))


CITED_REFUSALS = {
    "a list at the top": (lambda d: [d], "the top level must be an object with format, provenance, labels"),
    "an unknown top key": (setting("rounds", value=[]), "top level: unknown key 'rounds'"),
    "another format": (setting("format", value="raglab-cited/2"), "format: must be 'raglab-cited/1'"),
    "no sealed store hash": (dropping("provenance", "generation_sealed_sha256"),
                             "provenance: missing 'generation_sealed_sha256'"),
    "a malformed re-judge record": (setting("provenance", "rejudged", value=[{"batch": "cited-01"}]),
                                    "provenance.rejudged: must be a list of {batch, first_run, first_run_sha256, "
                                    "first_run_problems}"),
    "a re-judge logged without its first run": (
        setting("provenance", "rejudged", value=[{"batch": "cited-01", "first_run_sha256": "c" * 64,
                                                  "first_run_problems": ["x"]}]),
        "provenance.rejudged: must be a list of {batch, first_run,"),
    "a first run that isn't a run": (
        setting("provenance", "rejudged", value=[{"batch": "cited-01", "first_run": "c" * 64,
                                                  "first_run_sha256": "c" * 64, "first_run_problems": ["x"]}]),
        "provenance.rejudged: must be a list of {batch, first_run,"),
    "labels not a mapping": (setting("labels", value=[]), "labels: must be a mapping of question -> section -> grade"),
    "a bad question id": (renaming("labels", "q001", to="Q1"), "labels: 'Q1' is not a golden question id"),
    "a question not a mapping": (setting("labels", "q001", value=[toy.BRIDLES]), "labels.q001: must be a mapping"),
    "a location that is a number": (setting("labels", "q001", value={7: 0}), "labels.q001: 7 is not a section location"),
    "grade 3": (setting("labels", "q001", toy.BRIDLES, value=3),
                "labels.q001: guide/kites#bridles has grade 3; grades are 0, 1 or 2"),
    "a grade that is a bool": (setting("labels", "q003", toy.FIELD_FIXES, value=True), "has grade True"),
}


@pytest.mark.parametrize("mutate, expected", CITED_REFUSALS.values(), ids=list(CITED_REFUSALS))
def test_a_malformed_cited_file_is_refused(tmp_path, mutate, expected) -> None:
    doc = mutate(toy.cited_doc())
    assert expected in refused(tmp_path, a4.load_cited, "v3-cited.yaml", doc, write=toy.write_yaml)


def test_a_re_judged_top_up_batch_is_read_with_its_first_run_whole(tmp_path) -> None:
    first = {"label": "cited-01", "agent_id": "agent-cited-01", "model": toy.JUDGE_MODEL,
             "prompt_sha256": toy.fake_sha("v2-pool-judge.md"),
             "graded": [{"question": "q001", "location": toy.BRIDLES, "grade": 0},
                        {"question": "q003", "location": toy.FIELD_FIXES, "grade": 3}]}
    canonical = json.dumps(first, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    record = {"batch": "cited-01", "first_run": first,
              "first_run_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
              "first_run_problems": [f"bad grade for ('q003', '{toy.FIELD_FIXES}'): 3"]}
    doc = setting("provenance", "rejudged", value=[record])(toy.cited_doc())
    assert a4.load_cited(toy.write_yaml(tmp_path / "v3-cited.yaml", doc)) == doc  # the first output, as it came


@pytest.mark.parametrize("load, name, raw, expected, merge", [
    (a4.load_keys, "v3-keys.json", b'{"keys": {}, "keys": {}}', "is not JSON with unique keys (duplicate key 'keys')",
     "golden-merge-keys"),
    (a4.load_sufficiency, "v3-sufficiency.json", b'{"windows": ', "is not JSON with unique keys",
     "golden-merge-sufficiency"),
    (a4.load_checks, "v3-checks.json", b"\xff\xfe{}", "v3-checks.json is not UTF-8", "golden-merge-swaps"),
    (a4.load_rekeys, "v3-rekeys.json", b"[1, 2", "is not JSON with unique keys", "golden-merge-rekeys"),
    (a4.load_cited, "v3-cited.yaml", b"format: a\nformat: b\n", "is not YAML without repeated keys or aliases",
     "golden-merge-cited"),
    (a4.load_cited, "v3-cited.yaml", b"format: &f raglab-cited/1\nprovenance: *f\nlabels: {}\n",
     "is not YAML without repeated keys or aliases", "golden-merge-cited"),
], ids=["a repeated key", "cut short", "not UTF-8", "a list cut short", "a repeated YAML key", "a YAML alias"])
def test_a_file_that_does_not_parse_is_refused(tmp_path, load, name, raw, expected, merge) -> None:
    path = tmp_path / name
    path.write_bytes(raw)
    with pytest.raises(a4.AnnotationFileError) as caught:
        load(path)
    assert expected in str(caught.value)
    assert str(caught.value).endswith(f"; merge it again with analysis/v3_annotations.py {merge}")  # what to run


def test_a_nan_share_is_refused(tmp_path) -> None:
    path = tmp_path / "v3-keys.json"
    path.write_text(json.dumps(toy.keys_doc(), indent=1).replace("0.4375", "NaN"), encoding="utf-8")
    with pytest.raises(a4.AnnotationFileError, match=r"removed_by_cap\[0\].largest_share: must be a fraction"):
        a4.load_keys(path)


def test_a_refusal_lists_every_problem_and_says_what_to_do(tmp_path) -> None:
    doc = setting("provenance", "judge_model", value="")(setting("keys", "q001", "trimmed", value=-1)(toy.keys_doc()))
    message = refused(tmp_path, a4.load_keys, "v3-keys.json", doc)
    assert message.startswith("v3-keys.json has 2 problem(s), so nothing reads it. Merge it again with "
                              "analysis/v3_annotations.py golden-merge-keys; never edit it by hand:")
    assert "keys.q001.trimmed: must be a whole number" in message and "provenance.judge_model" in message
    many = toy.sufficiency_doc()
    many["windows"].update({f"x{i:02d}": "nope" for i in range(30)})  # two problems each
    message = refused(tmp_path, a4.load_sufficiency, "v3-sufficiency.json", many)
    assert message.startswith("v3-sufficiency.json has 60 problem(s), so nothing reads it. Merge it again with "
                              "analysis/v3_annotations.py golden-merge-sufficiency;")
    assert message.endswith("… and 35 more")
    # Each file names the merge that writes it, under whatever name a caller gave the path.
    for load, doc, merge in ((a4.load_rekeys, {}, "golden-merge-rekeys"), (a4.load_checks, [], "golden-merge-swaps")):
        assert f"Merge it again with analysis/v3_annotations.py {merge};" in refused(tmp_path, load, "copy.json", doc)
    assert "Merge it again with analysis/v3_annotations.py golden-merge-cited;" in refused(
        tmp_path, a4.load_cited, "copy.yaml", [], write=toy.write_yaml)


def test_an_empty_rekeys_list_and_its_absence_both_mean_nothing_was_rebuilt(tmp_path) -> None:
    assert a4.load_rekeys(tmp_path / "v3-rekeys.json") is None
    assert a4.load_rekeys(toy.write_json(tmp_path / "v3-rekeys.json", [])) == []
    assert a4.rekeyed_keys(None) == {} and a4.rekeyed_keys([]) == {}
    assert a4.load_checks(tmp_path / "v3-checks.json") is None and a4.load_cited(tmp_path / "v3-cited.yaml") is None


# ---------------------------------------------------------------------------------------------------- S


def test_s_verdict_follows_the_window_each_arm_sends(tmp_path) -> None:
    suff = a4.load_sufficiency(toy.write_json(tmp_path / "v3-sufficiency.json", toy.sufficiency_doc()))
    for qid, by_condition in toy.S.items():
        for arm in params.CONDITIONS:
            shared = a4.S_SHARED[arm]
            expected = None if shared is None else by_condition.get(shared)
            assert a4.s_verdict(suff, qid, arm) == expected
    assert a4.s_verdict(suff, "q002", "hhr-4.8k-xhigh") == a4.s_verdict(suff, "q002", "hhr-4.8k-med") == "partly"
    assert a4.s_verdict(suff, "q002", "base-4.8k-med-notitle") == "no"
    assert a4.s_verdict(suff, "q001", "masked-4.8k-med") == "no"


def test_s_verdict_is_none_only_without_s_or_without_a_window(tmp_path) -> None:
    suff = toy.sufficiency_doc()
    assert a4.s_verdict(suff, "q001", "closed-med") is None  # closed-book: no window, no S
    assert a4.s_verdict(suff, "q003", "masked-4.8k-med") is None  # q003 has no masked window
    with pytest.raises(ValueError, match="not a Stage 4 condition: 'hhr-4.8k-med-notitle'"):
        a4.s_verdict(suff, "q001", "hhr-4.8k-med-notitle")
    with pytest.raises(ValueError, match="S has no verdicts for q009"):
        a4.s_verdict(suff, "q009", "hhr-4.8k-med")
    del suff["windows"]["q001"]["bm25-4.8k-med"]  # a hand-built mapping the loader would refuse
    with pytest.raises(ValueError, match="S has no verdict for q001 on bm25-4.8k-med, which every question has"):
        a4.s_verdict(suff, "q001", "bm25-4.8k-med")


# ---------------------------------------------------------------------------------------------------- keys


def test_the_keys_and_the_rebuilt_keys_are_what_c_is_graded_by(tmp_path) -> None:
    paths = toy.write_all(tmp_path / "golden")
    _, by_id, index = toy.corpus()
    keys = a4.load_keys(paths["v3-keys.json"])
    judged = a4.keys_for_judging(keys)
    assert judged == keys["keys"] and judged is not keys["keys"]
    graded = graded_questions(toy.questions(), judged, by_id, index)
    assert graded["q002"].key == (Nugget("N1", "Lengthen the tail", True, ("Move the bridle knot toward the nose",)),
                                  Nugget("N2", "Move the knot toward the tail when the kite stalls", False, ()))
    assert [s.location for s in graded["q002"].reference] == [toy.TAILS, toy.BRIDLES]  # document order: R1, R2
    assert [s.location for s in graded["q003"].reference] == [toy.REPAIRS]  # trimmed to the target
    rekeyed = a4.rekeyed_keys(a4.load_rekeys(paths["v3-rekeys.json"]))
    assert rekeyed == {"q003": toy.REKEYED["q003"]}
    regraded = graded_questions(toy.questions(), rekeyed, by_id, index)
    assert [s.location for s in regraded["q003"].reference] == [toy.REPAIRS, toy.FIELD_FIXES]
    assert regraded["q001"] == Graded(None, None)  # only rebuilt questions are judged again


# ---------------------------------------------------------------------------------------------------- cite grades


def test_cite_grades_lays_the_top_up_beside_v3_and_never_over_it(tmp_path) -> None:
    paths = toy.write_all(tmp_path / "golden")
    v3 = load_golden(paths["v3.yaml"])
    before = {q.id: dict(q.judgments) for q in v3.questions}
    assert a4.cite_grades(v3, None) == before
    grades = a4.cite_grades(v3, a4.load_cited(paths["v3-cited.yaml"]))
    assert grades == {"q001": before["q001"] | {toy.BRIDLES: 0}, "q002": before["q002"],
                      "q003": before["q003"] | {toy.FIELD_FIXES: 2}}
    for loc, grade in ((toy.STORING, 2), (toy.STORING, 0)):  # a v3 section relabelled, differently or alike
        cited = toy.cited_doc()
        cited["labels"]["q001"][loc] = grade
        with pytest.raises(a4.AnnotationFileError, match="q001: guide/kites#storing is judged 0 in v3.yaml; the "
                                                         "top-up labels only sections v3 hasn't judged") as caught:
            a4.cite_grades(v3, cited)
        assert str(caught.value).startswith("the top-up labels don't fit v3.yaml; merge v3-cited.yaml again with "
                                            "analysis/v3_annotations.py golden-merge-cited:")
    assert {q.id: dict(q.judgments) for q in v3.questions} == before and a4.cite_grades(v3, None) == before
    cited = toy.cited_doc()
    cited["labels"]["q009"] = {toy.KITES: 1}
    with pytest.raises(a4.AnnotationFileError, match="q009 is not a question of v3.yaml"):
        a4.cite_grades(v3, cited)
    grades["q002"][toy.SPARS] = 0  # the result is a fresh copy
    assert a4.cite_grades(v3, None)["q002"][toy.SPARS] == 2
