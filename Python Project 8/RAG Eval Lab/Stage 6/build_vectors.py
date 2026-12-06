"""Build vectors/: the heading chunks' dense vectors the demo ships, so a host doesn't embed every chunk at boot.

    cd "Stage 6" && ../.venv/bin/python build_vectors.py

It embeds exactly what Stage 3's dense index embeds (heading chunks with the
breadcrumb, no instruction) with Stage 3's embedder and its per-text cache
(data/cache): where Stage 3's evaluation already embedded a text on this
machine, the vector is that one, bit for bit; anything else is embedded with
the pinned model, one text at a time, as Stage 3 did. It writes
vectors/heading-chunks.npy (float32, one unit-length row per distinct text, in
the order the index embeds them) and vectors/manifest.json: the corpus
fingerprint, the model's revision and fingerprint, the chunker, the texts'
SHA-256 and the file's. demo.load_vectors rejects the file if any of them
differs from what the host has.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE))

import numpy as np  # noqa: E402

import demo  # noqa: E402
from raglab import neural  # noqa: E402
from raglab.chunking import chunk_corpus, get_chunker  # noqa: E402
from raglab.corpus import CorpusLock, default_corpus_dir, default_lock_path, load_corpus  # noqa: E402


def main() -> int:
    lock = CorpusLock.load(default_lock_path())
    docs = list(load_corpus(default_corpus_dir(lock.ref), lock=lock).documents)
    texts = demo.chunk_texts(chunk_corpus(docs, get_chunker(demo.CHUNKER)))
    embedder = neural.default_embedder()
    cache = neural._store_path(neural.default_cache_dir(), "embeddings", neural._canonical(embedder.settings))
    cached = cache is not None and cache.is_file()
    array = embedder.embed(texts, "")
    spec = neural.model_lock()["embedder"]
    built_with = {"platform": f"{platform.system()} {platform.machine()}", "python": platform.python_version(),
                  **neural.library_versions(), "numpy": np.__version__,
                  "source": ("Stage 3's per-text cache, filled by its evaluation on this machine, for the texts it "
                             "held" if cached else "the pinned model, one text at a time (no cache file existed)")}
    manifest = demo.write_vectors(demo.VECTORS, {"built_with": built_with}, lock, spec, texts, array)
    print(f"vectors/heading-chunks.npy: {manifest['shape'][0]:,} x {manifest['shape'][1]} float32 "
          f"({(demo.VECTORS / 'heading-chunks.npy').stat().st_size / 2**20:.2f} MiB); {built_with['source']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
