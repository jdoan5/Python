"""Ask questions about the saved runs: direct answers from the metrics files plus the best matching run files (no LLM)."""

from __future__ import annotations

import json
import re

import joblib

from src.config import CFG

TOP_K = 3


def load_runs() -> list[dict]:
    """metrics.json of every run, oldest first, with its test_metrics.json under "test" (empty if not evaluated)."""
    runs = []
    for path in CFG.runs_dir.glob("run_*/metrics.json"):
        test_path = path.with_name("test_metrics.json")
        run = json.loads(path.read_text(encoding="utf-8"))
        run["name"] = path.parent.name
        run["test"] = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else {}
        runs.append(run)
    return sorted(runs, key=lambda run: run["timestamp"])


def is_about(run: dict, question: str) -> bool:
    """True if the question names the ticker of this run, alone or inside a run name."""
    return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(run['symbol'])}(?![A-Za-z0-9])", question))


def direct_answer(question: str, runs: list[dict]) -> str | None:
    """Answer the common questions from the saved numbers."""
    named = [run for run in runs if run["timestamp"] in question]  # a run name in the question: only that run
    runs = named or [run for run in runs if is_about(run, question)] or runs  # "SPY": only SPY runs
    q = question.lower()
    if "best" in q:
        runs = sorted(runs, key=lambda run: run["model_val_accuracy"])
    chosen = runs[-1]  # the latest run, or the best one if the question asks for it

    if "confusion" in q:
        evaluated = [run for run in runs if run["test"]]
        if not evaluated:
            return f"{chosen['name']} has not been evaluated yet, so it has no confusion matrix."
        note = "" if chosen["test"] else f"{chosen['name']} has not been evaluated yet. "
        (down_ok, down_wrong), (up_wrong, up_ok) = evaluated[-1]["test"]["confusion_matrix"]
        return (
            f"{note}Test confusion matrix of {evaluated[-1]['name']}:\n"
            f"  actual down: {down_ok} predicted down, {down_wrong} predicted up\n"
            f"  actual up:   {up_wrong} predicted down, {up_ok} predicted up"
        )

    if "feature" in q:
        return f"{chosen['name']} was trained on {len(chosen['features'])} features: {', '.join(chosen['features'])}"

    if "accura" in q or "best" in q:  # accuracy, accuracies, accurate
        lines = ["Accuracy of the matching runs, best validation accuracy first:"]
        for run in sorted(runs, key=lambda run: run["model_val_accuracy"], reverse=True):
            test = f"{run['test']['test_accuracy']:.3f}" if run["test"] else "not evaluated yet"
            lines.append(
                f"  {run['name']}: validation {run['model_val_accuracy']:.3f} "
                f"(baseline {run['baseline_val_accuracy']:.3f}), test {test}"
            )
        return "\n".join(lines)

    return None


def search(question: str, idx: dict) -> list[str]:
    """Run files that match the question best."""
    words = re.findall(r"[a-z0-9]+", question.lower())
    pairs = ["_".join(pair) for pair in zip(words, words[1:])]  # "confusion matrix" also finds confusion_matrix
    query = idx["vectorizer"].transform([" ".join([question, *pairs])])

    # TF-IDF vectors have length 1, so this product is the cosine similarity
    scores = (idx["matrix"] @ query.T).toarray().ravel()
    best = [i for i in scores.argsort()[::-1][:TOP_K] if scores[i] > 0]
    return [f"  {scores[i]:.3f}  {idx['paths'][i]}" for i in best]


def main():
    index_path = CFG.runs_dir / "rag_index.joblib"
    runs = load_runs()
    if not runs:
        raise SystemExit("No runs found. Train one first: python -m src.train")
    if not index_path.exists():
        raise SystemExit("No index found. Build it first: python -m src.rag_index")
    idx = joblib.load(index_path)
    run_files = {CFG.rel(p) for p in CFG.runs_dir.rglob("*") if p.suffix.lower() in {".md", ".json"}}
    if run_files != set(idx["paths"]):
        print("The index is out of date. Update it: python -m src.rag_index")

    tickers = ", ".join(sorted({run["symbol"] for run in runs}))
    print(f"Ask about the {len(runs)} saved runs (tickers in capitals: {tickers}).")
    print("Press Enter on an empty line to quit.")
    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break

        answer = direct_answer(question, runs)
        files = search(question, idx)
        if answer:
            print(answer)
        if files:
            print("Best matching run files (TF-IDF):", *files, sep="\n")
        if not answer and not files:
            print("No answer found. Ask about accuracy, the confusion matrix or the features.")
        print()


if __name__ == "__main__":
    main()
