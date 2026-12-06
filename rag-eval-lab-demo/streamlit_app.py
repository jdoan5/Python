"""Streamlit Community Cloud's entry point for RAG Eval Lab's live demo (Python Project 8, Stage 6).

The demo is "Python Project 8/RAG Eval Lab/Stage 6/app.py". This shim sits in a
folder with no spaces in its path, beside its own requirements.txt, because
Community Cloud passes the requirements file's path to pip unquoted (a path
under "Python Project 8/" breaks the install) and the repository root's
requirements.txt belongs to another app. It puts the Stage 6 folder first on
sys.path, so its demo, app and raglab modules are the ones imported, and runs
the app. It reads no secret and sets no environment variable.
"""

from __future__ import annotations

import sys
from pathlib import Path

STAGE6 = Path(__file__).resolve().parents[1] / "Python Project 8" / "RAG Eval Lab" / "Stage 6"
if str(STAGE6) not in sys.path:
    sys.path.insert(0, str(STAGE6))

from app import main  # noqa: E402

main()
