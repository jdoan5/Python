"""Nothing key-shaped in Stage 4's files: the repository is public (PLAN.md, "Reproducibility": every Stage 4 file,
the sealed stores included). Stage 4's golden files sit beside Stage 3's in ../golden: the v3 files and their
prompts, scanned as soon as they exist."""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Iterable, Iterator

STAGE = Path(__file__).resolve().parents[1]
GOLDEN = STAGE.parent / "golden"
KEY_SHAPED = re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}")
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SUFFIXES = (".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".txt", ".toml", ".html", ".svg", ".gz")


def stage_files(stage: Path = STAGE) -> Iterator[Path]:
    for path in sorted(stage.rglob("*")):
        if path.is_file() and not SKIP_DIRS & set(path.parts) and path.suffix in SUFFIXES:
            yield path


def golden_files(golden: Path = GOLDEN) -> Iterator[Path]:
    """Stage 4's files in ../golden, whatever their suffix: v3* and the prompts that write them (prompts/v3*).
    Stage 3's v1 and v2 files aren't Stage 4's."""
    for path in sorted([*golden.glob("v3*"), *(golden / "prompts").glob("v3*")]):
        if path.is_file():
            yield path


def key_shaped(paths: Iterable[Path], root: Path) -> list[str]:
    """Each file holding anything shaped like an API key, relative to `root`; a .gz is read decompressed."""
    found = []
    for path in paths:
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        if KEY_SHAPED.search(data.decode("utf-8", errors="replace")):
            found.append(path.relative_to(root).as_posix())
    return found


def test_no_file_in_stage_4_holds_anything_shaped_like_an_api_key():
    assert key_shaped(stage_files(), STAGE) == []
    assert key_shaped(golden_files(), STAGE.parent) == []


def test_the_scan_would_catch_a_key(tmp_path: Path):
    example = "sk-" + "ant-" + "api03-abcdefghijkl"  # assembled here so this file holds no key-shaped string
    assert KEY_SHAPED.search(f"ANTHROPIC_API_KEY={example}")
    assert not KEY_SHAPED.search("not-a-real-key-0000")
    stage, golden = tmp_path / "Stage 4", tmp_path / "golden"
    (stage / "store" / "generation").mkdir(parents=True)
    (golden / "prompts").mkdir(parents=True)
    line = f'{{"custom_id": "toy", "text": "{example}"}}\n'.encode("utf-8")
    (stage / "store" / "generation" / "generation.jsonl.gz").write_bytes(gzip.compress(line, mtime=0))
    (stage / "store" / "generation" / "SEALED.json").write_text("{}\n", encoding="utf-8")
    (golden / "v3-keys.json").write_text(f'{{"quote": "{example}"}}\n', encoding="utf-8")
    (golden / "v3-notes.csv").write_text(f"{example}\n", encoding="utf-8")  # any suffix, in ../golden
    (golden / "prompts" / "v3-keys.md").write_text(f"{example}\n", encoding="utf-8")
    (golden / "v2.yaml").write_text(f"{example}\n", encoding="utf-8")  # Stage 3's, not scanned here
    assert key_shaped(stage_files(stage), stage) == ["store/generation/generation.jsonl.gz"]
    assert key_shaped(golden_files(golden), tmp_path) == ["golden/prompts/v3-keys.md", "golden/v3-keys.json",
                                                          "golden/v3-notes.csv"]
