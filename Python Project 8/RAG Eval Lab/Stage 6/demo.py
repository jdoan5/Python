"""The live demo's logic, with no Streamlit in it: search the pinned docs, read the leaderboard and the pilot.

app.py is the page; everything it shows comes from here, so it can be tested
without a browser.

- Search. The corpus and both models are fetched and checked against
  corpus.lock.json and models.lock.json exactly as `raglab corpus fetch` and
  `raglab models fetch` do, into a cache folder outside the repository. The
  index is Stage 3's own code, unchanged (raglab/ is Stage 3's package): heading
  chunks with the breadcrumb, BM25, dense, their reciprocal rank fusion, and the
  cross-encoder re-scoring the fused top 100 (heading+hybrid+rerank, "hhr").
  The chunks' vectors come from vectors/, built by build_vectors.py from the
  same chunks and model and checked against its manifest; if they don't match,
  they are computed here instead. A question is embedded and its 100 pairs are
  scored one at a time, as Stage 3 evaluated them. The page lists sections: a
  section cut into several heading chunks is shown once, at its best chunk.
- The leaderboard: Stage 3's results/summary.json and results/quality_cost.svg.
- The pilot: Stage 4's pilot/answers.json (analysis/export_pilot.py) and
  pilot/REPORT.json. The answers shown are the pilot's stored ones; the demo
  makes no LLM call and needs no API key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from raglab.chunking import Chunk, chunk_corpus, chunker_config, get_chunker
from raglab.corpus import CorpusLock, Document, fetch_corpus, load_corpus, verify_corpus
from raglab.metrics import LABELS
from raglab.models import ModelLock, ModelSpec, fetch, problems, require
from raglab.retrieval import Bm25Retriever, Hit
from raglab.sections import SectionIndex

STAGE = Path(__file__).resolve().parent
PROJECT = STAGE.parent
STAGE3_RESULTS = PROJECT / "Stage 3" / "results"
SUMMARY = STAGE3_RESULTS / "summary.json"
CHART = STAGE3_RESULTS / "quality_cost.svg"
PILOT_ANSWERS = PROJECT / "Stage 4" / "pilot" / "answers.json"
PILOT_REPORT = PROJECT / "Stage 4" / "pilot" / "REPORT.json"
VECTORS = STAGE / "vectors"
SITE = "https://fastapi.tiangolo.com"
CHUNKER = "heading"
BREADCRUMB = True
SNIPPET_CHARS = 280
SEARCH_DEPTH = 100  # chunks asked of a retriever per question; hhr re-scores the fused top 100 whatever k is
PIPELINES = {"hhr": "heading+hybrid+rerank", "bm25": "heading+bm25"}

Progress = Callable[[str, float], None]


def _quiet(message: str, fraction: float) -> None:
    pass


# ---------------------------------------------------------------------------------------------------- data


def data_dir() -> Path:
    """Where the corpus and models live: RAGLAB_DEMO_DATA if set; the project's own data/ when a checkout has
    already fetched both there (it is git-ignored); else a cache folder in the home directory, outside the
    repository, which is where a fresh host puts them."""
    override = os.environ.get("RAGLAB_DEMO_DATA")
    if override:
        return Path(override).expanduser()
    local = PROJECT / "data"
    if (local / "corpus").is_dir() and (local / "models").is_dir():
        return local
    return Path.home() / ".cache" / "rag-eval-lab-demo"


def ensure_corpus(data: Path, progress: Progress = _quiet) -> tuple[CorpusLock, Path]:
    """The pinned corpus, fetched if it is missing or differs from corpus.lock.json (raglab.corpus checks every
    file's SHA-256 and the commit the tag resolves to)."""
    lock = CorpusLock.load(PROJECT / "corpus.lock.json")
    folder = data / "corpus" / f"fastapi-{lock.ref}"
    if not folder.is_dir() or verify_corpus(folder, lock):
        progress(f"Fetching the FastAPI {lock.ref} docs (git; {lock.file_count:,} files are kept)", 0.05)
        fetch_corpus(lock.ref, folder, expected=lock)
    return lock, folder


def ensure_models(data: Path, progress: Progress = _quiet) -> tuple[ModelLock, Path]:
    """Both pinned models, fetched file by file at their locked revisions if missing or different."""
    lock = ModelLock.load(PROJECT / "models.lock.json")
    folder = data / "models"
    for n, role in enumerate(("embedder", "reranker")):
        spec = lock[role]
        if problems(spec, folder / spec.folder_name):
            progress(f"Downloading the {role}, {spec.repo} ({_mib(spec):.0f} MiB)", 0.15 + 0.15 * n)
            fetch(spec, folder)
    return lock, folder


def _mib(spec: ModelSpec) -> float:
    return sum(f.bytes for f in spec.files.values()) / 2**20


def models_mib() -> float:
    """What the two pinned models weigh, from models.lock.json: most of a fresh host's first download."""
    lock = ModelLock.load(PROJECT / "models.lock.json")
    return sum(_mib(lock[role]) for role in ("embedder", "reranker"))


# ---------------------------------------------------------------------------------------------------- vectors


def chunk_texts(chunks: Sequence[Chunk]) -> list[str]:
    """The distinct texts the dense index embeds, in the order DenseRetriever embeds them."""
    return list(dict.fromkeys(c.index_text(BREADCRUMB) for c in chunks))


def texts_sha256(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8") + b"\0")
    return h.hexdigest()


def vectors_manifest(lock: CorpusLock, spec: ModelSpec, texts: Sequence[str], array: np.ndarray) -> dict:
    """Everything the shipped vectors must match before they are used."""
    return {
        "corpus": {"ref": lock.ref, "fingerprint": lock.fingerprint},
        "embedder": {"repo": spec.repo, "revision": spec.revision, "fingerprint": spec.fingerprint},
        "chunker": chunker_config(get_chunker(CHUNKER)), "breadcrumb": BREADCRUMB, "instruction": "",
        "texts": len(texts), "texts_sha256": texts_sha256(texts),
        "dtype": str(array.dtype), "shape": list(array.shape),
        "npy_sha256": hashlib.sha256(_npy_bytes(array)).hexdigest(),
    }


def _npy_bytes(array: np.ndarray) -> bytes:
    import io

    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def write_vectors(folder: Path, manifest_extra: Mapping, lock: CorpusLock, spec: ModelSpec, texts: Sequence[str],
                  array: np.ndarray) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    array = np.ascontiguousarray(array, dtype=np.float32)
    manifest = {**vectors_manifest(lock, spec, texts, array), **manifest_extra}
    (folder / "heading-chunks.npy").write_bytes(_npy_bytes(array))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_vectors(folder: Path, lock: CorpusLock, spec: ModelSpec, texts: Sequence[str]
                 ) -> tuple[dict[str, np.ndarray] | None, str]:
    """The shipped vectors by text, or None and why they can't be used: a different corpus, model, chunking or
    file is rejected, never trusted."""
    path, manifest_path = folder / "heading-chunks.npy", folder / "manifest.json"
    if not path.is_file() or not manifest_path.is_file():
        return None, "no shipped vectors"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.get("npy_sha256"):
        return None, "the vectors file doesn't match its manifest"
    import io

    array = np.load(io.BytesIO(raw), allow_pickle=False)
    expected = vectors_manifest(lock, spec, texts, array)
    for k in ("corpus", "embedder", "chunker", "breadcrumb", "instruction", "texts", "texts_sha256", "dtype", "shape"):
        if manifest.get(k) != expected[k]:
            return None, f"the shipped vectors were built for a different {k}"
    if array.dtype != np.float32 or not np.isfinite(array).all() \
            or not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-4):
        return None, "the shipped vectors aren't finite unit-length float32 rows"
    return {t: array[i] for i, t in enumerate(texts)}, "shipped vectors"


class ChunkVectors:
    """An Embedder for Stage 3's DenseRetriever: the chunks' vectors from a table, anything else (a question,
    with its instruction) from the model, one text at a time as Stage 3 embeds it."""

    def __init__(self, model, table: Mapping[str, np.ndarray]) -> None:
        self.model = model
        self.settings = dict(model.settings)
        self._table = dict(table)

    def embed(self, texts: Sequence[str], instruction: str = "") -> np.ndarray:
        if not instruction and texts and all(t in self._table for t in texts):
            return np.stack([self._table[t] for t in texts])
        return self.model.embed(list(texts), instruction)


def compute_vectors(model, texts: Sequence[str], progress: Progress = _quiet, start: float = 0.5,
                    span: float = 0.4) -> dict[str, np.ndarray]:
    """Every chunk embedded on its own (a batch of one, as Stage 3 did), reporting progress as it goes."""
    out = {}
    for n, t in enumerate(texts):
        if n % 50 == 0:
            progress(f"Embedding the heading chunks: {n:,} of {len(texts):,}", start + span * n / len(texts))
        out[t] = model.embed([t], "")[0]
    return out


# ---------------------------------------------------------------------------------------------------- links


_AUTHORED_ANCHOR = re.compile(r"\{\s*#([^\s}]+)\s*\}")


def page_url(doc_id: str) -> str:
    """The page's address on the docs site (MkDocs directory URLs): index pages are their folder."""
    if doc_id == "index":
        return f"{SITE}/"
    if doc_id.endswith("/index"):
        return f"{SITE}/{doc_id[:-len('index')]}"
    return f"{SITE}/{doc_id}/"


def authored_anchors(markdown: str) -> frozenset[str]:
    """The anchors a page's author wrote as `{ #anchor }`: the ones the site is sure to use."""
    return frozenset(_AUTHORED_ANCHOR.findall(markdown))


def section_url(doc_id: str, anchor: str, authored: frozenset[str]) -> str:
    """The section's link: its own anchor when the author wrote it, else its page (a generated slug might not
    match the site's)."""
    base = page_url(doc_id)
    return f"{base}#{anchor}" if anchor and anchor in authored else base


# ---------------------------------------------------------------------------------------------------- the engine


@dataclass
class Engine:
    docs: list[Document]
    index: SectionIndex
    chunks: list[Chunk]
    retrievers: dict[str, object]
    authored: dict[str, frozenset[str]]
    vectors: str                      # "shipped vectors", or why they were computed here instead
    timings: dict[str, float] = field(default_factory=dict)


def load_engine(data: Path | None = None, progress: Progress = _quiet, vectors: Path = VECTORS,
                warm_up: bool = True) -> Engine:
    """Fetch what is missing, then build hhr and BM25 over the heading chunks with Stage 3's classes."""
    from raglab.neural import CrossEncoderScorer, DenseRetriever, HybridRetriever, RerankRetriever, \
        SentenceTransformerEmbedder

    data = data or data_dir()
    timings: dict[str, float] = {}
    t = time.perf_counter()
    lock, corpus_dir = ensure_corpus(data, progress)
    mlock, models_dir = ensure_models(data, progress)
    timings["fetch_and_verify_s"] = time.perf_counter() - t

    progress("Reading and checking the docs", 0.35)
    t = time.perf_counter()
    docs = list(load_corpus(corpus_dir, lock=lock).documents)
    authored = {d.doc_id: authored_anchors((corpus_dir / "docs" / f"{d.doc_id}.md").read_text(encoding="utf-8"))
                for d in docs}
    index = SectionIndex(docs)
    timings["corpus_load_s"] = time.perf_counter() - t

    progress("Cutting heading chunks and building BM25", 0.4)
    t = time.perf_counter()
    chunks = chunk_corpus(docs, get_chunker(CHUNKER))
    timings["chunking_s"] = time.perf_counter() - t
    t = time.perf_counter()
    bm25 = Bm25Retriever(chunks, BREADCRUMB)
    timings["bm25_s"] = time.perf_counter() - t

    def folder(spec: ModelSpec) -> Path:
        return require(spec, models_dir)

    model = SentenceTransformerEmbedder(mlock["embedder"], folder=folder)
    texts = chunk_texts(chunks)
    t = time.perf_counter()
    table, how = load_vectors(vectors, lock, mlock["embedder"], texts)
    if table is None:
        progress(f"Embedding every heading chunk here ({how})", 0.5)
        table = compute_vectors(model, texts, progress)
        how = f"computed on this host: {how}"
    timings["vectors_s"] = time.perf_counter() - t

    progress("Loading the models", 0.92)
    t = time.perf_counter()
    dense = DenseRetriever(chunks, BREADCRUMB, embedder=ChunkVectors(model, table))
    hybrid = HybridRetriever(chunks, BREADCRUMB, lexical=bm25, dense=dense)
    hhr = RerankRetriever(chunks, BREADCRUMB, first_stage=hybrid,
                          scorer=CrossEncoderScorer(mlock["reranker"], folder=folder))
    if warm_up:  # load both models now, so the first visitor's question isn't the one that pays for it
        model.embed(["warm-up"], "")
        hhr.scorer.score("warm-up", ["warm-up"])
    timings["models_s"] = time.perf_counter() - t
    progress("Ready", 1.0)
    return Engine(docs, index, chunks, {"hhr": hhr, "bm25": bm25}, authored, how, timings)


@dataclass(frozen=True)
class Result:
    rank: int
    score: float
    location: str
    doc_id: str
    heading_path: tuple[str, ...]
    url: str
    snippet: str


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """The start of a chunk as one line: heading lines and code fences dropped (the breadcrumb shows the
    headings), bold markers removed, whitespace runs collapsed, cut at a word with an ellipsis."""
    lines = [ln for ln in text.split("\n") if not ln.lstrip().startswith("#") and not re.match(r"^\s*(```|~~~)", ln)]
    flat = " ".join(" ".join(lines).replace("**", "").split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + " …"


def result(engine: Engine, hit: Hit) -> Result:
    c = hit.chunk
    return Result(hit.rank, hit.score, c.location, c.doc_id, tuple(c.heading_path),
                  section_url(c.doc_id, c.anchor, engine.authored.get(c.doc_id, frozenset())), snippet(c.text))


def search(engine: Engine, query: str, pipeline: str = "hhr", k: int = 5) -> tuple[list[Result], float]:
    """The top k sections for a question and the seconds it took.

    Stage 3's retriever ranks heading chunks, and a section cut into several chunks is shown once, at its
    best-ranked chunk, with that chunk's snippet and score (the retriever's own). Ranks are renumbered 1 to k.
    The retriever is asked for SEARCH_DEPTH chunks, which costs hhr nothing extra (it re-scores the fused top
    100 whatever k is); if those hold fewer than k sections, it is asked for every chunk. Fewer than k results
    means fewer sections matched (BM25 lists only chunks sharing a word with the question)."""
    query = " ".join(query.split())
    if not query:
        return [], 0.0
    retriever = engine.retrievers[pipeline]
    t = time.perf_counter()
    depth = min(SEARCH_DEPTH, len(engine.chunks))
    while True:
        hits = retriever.search(query, depth)
        best: dict[str, Hit] = {}
        for h in hits:
            best.setdefault(h.chunk.location, h)
            if len(best) == k:
                break
        if len(best) == k or len(hits) < depth or depth == len(engine.chunks):
            break
        depth = len(engine.chunks)
    seconds = time.perf_counter() - t
    return [replace(result(engine, h), rank=n) for n, h in enumerate(best.values(), start=1)], seconds


def spans(engine: Engine, query: str, pipeline: str = "hhr", k: int = 30) -> list[tuple[str, int, int]]:
    """The top k chunks as (doc_id, start, end): what Stage 3's metrics.section_ranking reads."""
    return [(h.chunk.doc_id, h.chunk.start, h.chunk.end) for h in engine.retrievers[pipeline].search(query, k)]


# ---------------------------------------------------------------------------------------------------- leaderboard


def roles(summary: Mapping) -> dict[str, str]:
    """What each configuration is to the demo, read from summary.json: the one the plan's rule selected (which
    Ask the docs runs), the chain's reference (Stage 2's best), the baseline, and the bracketed variants, which
    are exploratory. The others get no role."""
    selected = summary["label_check"]["stage4_inherits"]
    reference = summary["confirmatory"]["chain"][0]["from"]
    out = {}
    for name in summary["configs"]:
        if name == selected:
            out[name] = "selected by the plan's rule; Ask the docs runs it"
        elif name == reference:
            out[name] = "Stage 2's best; the chain's reference"
        elif name == summary["baseline"]:
            out[name] = "the baseline"
        elif "[" in name:
            out[name] = "exploratory variant"
        else:
            out[name] = ""
    return out


def leaderboard(path: Path = SUMMARY) -> tuple[list[dict], list[str], int]:
    """Stage 3's 35 configurations by its headline metrics, each with its 95% interval, best MRR@10 first.

    Returns (rows, metric labels in column order, questions). Each row holds the configuration, its role (see
    roles), and per metric its mean and its interval as "lo–hi"."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    metrics = list(summary["headline"])
    role = roles(summary)
    rows = []
    for name in summary["configs"]:
        row: dict = {"configuration": name, "role": role[name]}
        for m in metrics:
            v = summary["summary"][name][m]
            row[LABELS[m]] = v["mean"]
            row[f"{LABELS[m]} 95% CI"] = f"{v['lo']:.2f}–{v['hi']:.2f}"
        rows.append(row)
    rows.sort(key=lambda r: (-r[LABELS["mrr@10"]], r["configuration"]))
    return rows, [LABELS[m] for m in metrics], int(summary["questions"])


def leaderboard_note(rows: Sequence[Mapping], path: Path = SUMMARY) -> str:
    """Which row Ask the docs runs and how to read the rows above it, from summary.json and the sorted rows."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    selected = summary["label_check"]["stage4_inherits"]
    position = next(n for n, r in enumerate(rows, start=1) if r["configuration"] == selected)
    untested = [str(n) for n, link in enumerate(summary["confirmatory"]["chain"], start=1) if not link["tested"]]
    return (f"Ask the docs runs {selected}, which re-ranks the fused top 100: the configuration the plan's rule "
            f"selected, row {position} when sorted by MRR@10. Bracketed rows are exploratory variants ([depth N] "
            f"re-ranks only the top N). No row above it was tested against it in the chain (links "
            f"{' and '.join(untested)} were never reached), and Stage 3's exploratory comparisons found no "
            "measurable difference from it.")


def chain(path: Path = SUMMARY) -> list[dict]:
    """Stage 3's confirmatory chain on MRR@10, as its summary records it."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for n, link in enumerate(summary["confirmatory"]["chain"], start=1):
        out.append({"link": n, "comparison": f"{link['to']} vs {link['from']}",
                    "difference (95% CI)": f"{link['delta']:+.3f} ({link['lo']:+.3f} to {link['hi']:+.3f})",
                    "p": round(link["p"], 4), "verdict": link["verdict"]})
    return out


# ---------------------------------------------------------------------------------------------------- the pilot


SUPPORT_TEXT = {"supported": "supported", "partial": "partly supported", "unsupported": "not supported",
                "contradicted": "contradicted", "uncited": "uncited claim", "n/a": "not a claim"}
# A citation's grade bucket (Stage 4's freemetrics.citation_grade) in words; the grades are golden/README.md's.
GRADE_TEXT = {"2": "section grade 2 (answers the question)", "1": "section grade 1 (related, not an answer)",
              "0": "section grade 0 (judged and rejected)", "unjudged": "ungraded section",
              "heading only": "a heading line only"}


def load_pilot(path: Path = PILOT_ANSWERS) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_pilot_report(path: Path = PILOT_REPORT) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pilot_questions(export: Mapping) -> list[tuple[str, str]]:
    return [(q["id"], q["question"]) for q in export["questions"]]


def _verdict(answer: Mapping, item: str, judge: str) -> Mapping | None:
    return next((v for v in answer["verdicts"] if v["item"] == item and v["judge"] == judge
                 and v["state"] == "verdict"), None)


def not_judged_reason(answer: Mapping, has_key: bool) -> str:
    """Why an answer has no correctness verdict, in the plan's terms (Stage 4/PLAN.md): a question no section
    answers has no key, so C isn't run on it and its answers score SC 0; a code-flagged abstention gets no judge
    and scores SC 0."""
    if not has_key and answer["abstained"]:
        return ("Correctness: not judged. No section answers this question, so it has no key, and the answer "
                "abstained, which is the right outcome here. By the plan every answer to it scores SC 0.")
    if not has_key:
        return ("Correctness: not judged. No section answers this question, so it has no key. By the plan every "
                "answer to it scores SC 0, and abstaining is the right outcome.")
    if answer["abstained"]:
        return ("Correctness: not judged. The answer abstained, and an abstention isn't sent to the judges; it "
                "scores SC 0.")
    return "Correctness: not judged."


def answer_view(answer: Mapping, item: str = "pilot-medium", has_key: bool = True) -> dict:
    """One answer as the page shows it: each unit with its support label from the medium-effort judge (F), and
    the correctness judge's (C) verdict and SC for the same item; without a C verdict, why there is none."""
    f, c = _verdict(answer, item, "F"), _verdict(answer, item, "C")
    labels = {u["id"]: u for u in (f["units"] if f else ())}
    units = []
    for u in answer["units"]:
        v = labels.get(u["id"])
        cites = [{"heading": " > ".join(s["heading_path"]) or s["location"], "url": s["url"], "grade": ci["grade"]}
                 for ci in u["citations"] for s in ci["sections"]]
        cites += [{"heading": p["doc_id"], "url": p["url"], "grade": ci["grade"]}
                  for ci in u["citations"] for p in ci.get("pages", ())]
        units.append({"id": u["id"], "text": u["text"], "is_code": u["is_code"],
                      "label": SUPPORT_TEXT.get(v["support"], v["support"]) if v else "not judged",
                      "supported": bool(v and v["supported"]), "reason": v["reason"] if v else "",
                      "citations": cites})
    o = answer["outcomes"].get(item, {})
    return {"arm": answer["arm"], "run": answer["run"], "status": answer["status"],
            "abstained": answer["abstained"], "units": units,
            "correct": c["correct"] if c else None, "conveyed": dict(c["conveyed"]) if c else {},
            "not_judged": None if c else not_judged_reason(answer, has_key),
            "sc": o.get("sc"), "support_rate": f["support_rate"] if f else None,
            "cost_usd": answer["generation"]["cost_usd"]}


def pilot_view(export: Mapping, qid: str) -> dict:
    """A pilot question with its hhr run 1 and baseline answers side by side, and its key."""
    q = next(q for q in export["questions"] if q["id"] == qid)
    pick = {(a["arm"], a["run"]): a for a in q["answers"]}
    has_key = q["key"] is not None
    return {"id": q["id"], "question": q["question"], "style": q["style"], "target": q["target"],
            "key": q["key"], "hhr": answer_view(pick[("hhr", 1)], has_key=has_key),
            "baseline": answer_view(pick[("baseline", 1)], has_key=has_key),
            "hhr_run2": answer_view(pick[("hhr", 2)], has_key=has_key)}


def pilot_findings(export: Mapping, report: Mapping) -> list[str]:
    """The pilot's findings in three sentences, every number read from answers.json or REPORT.json."""
    item = "pilot-medium"
    answers = [a for q in export["questions"] for a in q["answers"]]
    sc = [a["outcomes"][item]["sc"] for a in answers if item in a["outcomes"]]
    abstained = sum(bool(a["abstained"]) for a in answers)
    read = [f for f in (_verdict(a, item, "F") for a in answers) if f]
    uncited = sum(any(u["support"] == "uncited" for u in f["units"]) for f in read)
    graded = [c for c in (_verdict(a, item, "C") for a in answers) if c]
    correct = sum(bool(c["correct"]) for c in graded)
    sc_text = (f"was 0 for all {len(sc)} answers" if not any(sc) else
               f"was 1 for {sum(bool(x) for x in sc)} of the {len(sc)} answers")
    r2, r3 = report["rule2_prompt_fix"], report["rule3_low_effort"]
    shares = r2["prose_citation_share"]
    arms = r3["arms"]
    agree = " and ".join(f"{arms[a]['sc_agree']} of {arms[a]['sc_compared']} ({a})" for a in ("hhr", "baseline"))
    caveat = ", which says little because SC was 0 throughout" if not any(sc) else ""
    return [
        f"On {len(export['questions'])} made-up questions, supported-correct (SC, the plan's primary metric) "
        f"{sc_text}: {abstained} abstained, which scores 0, and of the {len(read)} the judges read at medium "
        f"effort, the correctness judge called {correct} of the {len(graded)} it graded correct, but {uncited} "
        "left at least one claim uncited.",
        f"Under the pilot's prompt (answer-v1) only {shares['hhr']:.0%} (hhr) and {shares['baseline']:.0%} "
        f"(baseline) of units of 40 or more characters carried a citation, and {r2['code_citation_share']:.0%} of "
        "code units, so the prompt was revised (answer-v2) for a golden run that was never made.",
        f"Low judge effort agreed with medium on {agree} SC verdicts{caveat}; it agreed on "
        f"{arms['hhr']['units']:.0%} (hhr) and {arms['baseline']['units']:.0%} (baseline) of unit labels and "
        f"caught {r3['swaps_caught']} of {r3['swaps_judged']} planted swaps. This is a 12-question pilot, not a "
        "confirmatory result.",
    ]


# ---------------------------------------------------------------------------------------------------- display


_MARKDOWN_PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")


def md_escape(text: str) -> str:
    """Text shown literally by a Markdown renderer: every ASCII punctuation mark backslash-escaped (CommonMark),
    so documentation or answer text can't become a link, an image, HTML, math or a Streamlit directive."""
    return _MARKDOWN_PUNCTUATION.sub(r"\\\1", text)


def md_link(text: str, url: str) -> str:
    """A Markdown link whose text is shown literally; the URL is one this module built, with any character that
    could end a Markdown link target percent-encoded."""
    safe = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29").replace("<", "%3C").replace(">", "%3E")
    return f"[{md_escape(text)}]({safe})"


def code_body(unit_text: str) -> tuple[str, str]:
    """A code unit's language and its code without the fences (a fence glued to a sentence keeps the
    sentence, as the unit splitter cut it)."""
    lines = unit_text.split("\n")
    lang = ""
    first = re.match(r"^(.*?)(`{3,}|~{3,})([\w+-]*)\s*$", lines[0])
    if first:
        lang = first.group(3)
        lines = ([first.group(1).rstrip()] if first.group(1).strip() else []) + lines[1:]
    if lines and re.match(r"^\s*(`{3,}|~{3,})\s*$", lines[-1]):
        lines = lines[:-1]
    return lang, "\n".join(lines)


def versions() -> dict[str, str]:
    out = {}
    for name in ("streamlit", "torch", "sentence-transformers", "numpy", "scikit-learn"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out
