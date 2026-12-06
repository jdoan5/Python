from __future__ import annotations

import os
from pathlib import Path

import pytest

import demo
from raglab.corpus import CorpusLock, verify_corpus
from raglab.models import ModelLock, problems


def _absent(variable: str, reason: str) -> None:
    """Skip when local data genuinely isn't there (a fresh checkout: data/ is git-ignored); with the variable set
    to 1, fail instead, so a gate that fetched the data can't pass vacuously."""
    if os.environ.get(variable) == "1":
        pytest.fail(f"{reason} ({variable}=1)")
    pytest.skip(reason)


def local_data() -> Path:
    """The demo's data folder, checked without fetching anything: a missing corpus or model skips, a corpus or
    model that differs from its lock fails."""
    data = demo.data_dir()
    lock = CorpusLock.load(demo.PROJECT / "corpus.lock.json")
    corpus = data / "corpus" / f"fastapi-{lock.ref}"
    if not corpus.is_dir():
        _absent("RAGLAB_REQUIRE_CORPUS", "corpus not fetched: run `python -m raglab corpus fetch` in Stage 3")
    drift = verify_corpus(corpus, lock)
    assert not drift, f"the corpus differs from corpus.lock.json: {drift[:3]}"
    mlock = ModelLock.load(demo.PROJECT / "models.lock.json")
    for role in ("embedder", "reranker"):
        spec = mlock[role]
        folder = data / "models" / spec.folder_name
        if not folder.is_dir():
            _absent("RAGLAB_REQUIRE_MODELS", "models not fetched: run `python -m raglab models fetch` in Stage 3")
        wrong = problems(spec, folder)
        assert not wrong, f"{spec.repo} differs from models.lock.json: {wrong[:3]}"
    return data


@pytest.fixture(scope="session")
def data() -> Path:
    return local_data()


@pytest.fixture(scope="session")
def engine(data: Path) -> demo.Engine:
    """The demo's search engine over the real corpus and models, as the app builds it (nothing is fetched: the
    checks above ran first)."""
    return demo.load_engine(data)
