"""Measure the demo's cold start, search latency and memory on this machine: results/coldstart.json.

    cd "Stage 6" && ../.venv/bin/python coldstart.py

Run it in a fresh process, with the corpus and models already fetched (it
fetches nothing it doesn't have to, and it times no download: that depends on
the host's network). It times what a fresh server does after the download:
importing torch and sentence-transformers, building the index with the
shipped vectors (load_engine), and loading both models. It then times what the
shipped vectors save: embedding every distinct heading chunk with the pinned
model, one text at a time as Stage 3 did, with 4 torch threads (the demo's
setting, Stage 3's) and with 2 (a 2-vCPU host), and checks the result against
the shipped file. Last, the search on the first 5 golden questions (hhr and
BM25, top 5 as the page asks) with 4 threads and with 2, and the process's peak
memory. Streamlit's own import is timed when it is importable.
"""

from __future__ import annotations

import time

STARTED = time.perf_counter()

import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE))

import numpy as np  # noqa: E402

import demo  # noqa: E402
from raglab import neural  # noqa: E402
from raglab.golden import default_golden_path, load_golden  # noqa: E402
from raglab.models import ModelLock, require  # noqa: E402

OUT = STAGE / "results" / "coldstart.json"
QUESTIONS = 5


def peak_rss_mib() -> float:
    """The process's peak resident memory so far (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 2**20 if sys.platform == "darwin" else peak / 2**10, 1)


def cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def seconds(t: float) -> float:
    return round(time.perf_counter() - t, 3)


def main() -> int:
    out: dict = {"machine": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "system": platform.system(),
                             "arch": platform.machine(), "python": platform.python_version(), **demo.versions()}}
    out["light_imports_s"] = round(time.perf_counter() - STARTED, 3)

    t = time.perf_counter()
    torch = neural._import_torch()
    import sentence_transformers  # noqa: F401

    out["torch_and_sentence_transformers_import_s"] = seconds(t)
    try:
        t = time.perf_counter()
        import pandas  # noqa: F401
        import streamlit  # noqa: F401

        out["streamlit_and_pandas_import_s"] = seconds(t)
    except ImportError:
        out["streamlit_and_pandas_import_s"] = None

    t = time.perf_counter()
    engine = demo.load_engine(demo.data_dir())
    out["engine_s"] = seconds(t)
    out["engine_steps_s"] = {k: round(v, 3) for k, v in engine.timings.items()}
    out["engine_vectors"] = engine.vectors
    out["index"] = {"documents": len(engine.docs), "heading_chunks": len(engine.chunks)}
    out["peak_rss_after_engine_mib"] = peak_rss_mib()

    golden = load_golden(default_golden_path(2))
    latency = {}
    for threads in (neural.THREADS, 2):
        torch.set_num_threads(threads)
        for pipeline in ("hhr", "bm25"):
            ms = [demo.search(engine, q.text, pipeline, 5)[1] * 1000 for q in golden.questions[:QUESTIONS]]
            latency[f"{pipeline}_{threads}_threads"] = {"questions": [q.id for q in golden.questions[:QUESTIONS]],
                                                       "ms": [round(x, 1) for x in ms],
                                                       "median_ms": round(statistics.median(ms), 1)}
    out["search_latency"] = latency

    lock = ModelLock.load(demo.PROJECT / "models.lock.json")
    models_dir = demo.data_dir() / "models"
    model = neural.SentenceTransformerEmbedder(lock["embedder"], folder=lambda spec: require(spec, models_dir))
    t = time.perf_counter()
    model.embed(["warm-up"], "")
    out["embedder_load_s"] = seconds(t)
    texts = demo.chunk_texts(engine.chunks)
    shipped, _ = demo.load_vectors(demo.VECTORS, demo.CorpusLock.load(demo.PROJECT / "corpus.lock.json"),
                                   lock["embedder"], texts)
    encoding = {"texts": len(texts)}
    for threads in (neural.THREADS, 2):
        torch.set_num_threads(threads)
        t = time.perf_counter()
        table = demo.compute_vectors(model, texts)
        encoding[f"{threads}_threads_s"] = seconds(t)
        if shipped is not None:
            encoding[f"{threads}_threads_max_abs_difference_from_shipped"] = float(
                max(np.max(np.abs(table[x] - shipped[x])) for x in texts))
    out["encode_every_heading_chunk"] = encoding
    torch.set_num_threads(neural.THREADS)
    out["peak_rss_mib"] = peak_rss_mib()

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
