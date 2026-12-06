"""Export a fixed-budget remeasurement queue for an unlabelled CSV batch."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from . import config as cfg
from .baseline import select_for_review
from .prediction import ARTIFACTS, risk_scores


def load_batch(path: Path) -> pd.DataFrame:
    required = (cfg.ROW_ID, *cfg.PREDICTORS)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, strict=True), [])
        if missing := [name for name in required if name not in header]:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        if len(header) != len(set(header)):
            raise ValueError("CSV column names must be unique.")
        stream.seek(0)
        batch = pd.read_csv(stream, dtype={cfg.ROW_ID: "string"}, keep_default_na=False)
    if not isinstance(batch.index, pd.RangeIndex):
        raise ValueError("CSV rows have more values than the header.")

    ids = batch[cfg.ROW_ID]
    if ids.isna().any() or ids.str.strip().eq("").any() or not ids.is_unique:
        raise ValueError("Batch IDs must be non-blank and unique.")
    inputs = batch.loc[:, cfg.PREDICTORS].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(inputs.to_numpy(dtype=float))
    if not valid.all():
        invalid = inputs.columns[~valid.all(axis=0)]
        raise ValueError(f"Expected finite numeric measurements in: {', '.join(invalid)}")

    # Match the evaluation's numeric ID order for integer batches. Other IDs
    # (including zero-padded IDs) are kept verbatim and sorted as text for ties.
    if ids.str.fullmatch(r"0|-?[1-9][0-9]*").all():
        ids = ids.map(int)
    return inputs.set_axis(pd.Index(ids, name=cfg.ROW_ID))


def review_queue(model, inputs: pd.DataFrame, budget: float) -> pd.DataFrame:
    risk = risk_scores(model, inputs) if len(inputs) else pd.Series(index=inputs.index, dtype=float)
    selected = select_for_review(-risk, budget)
    queue = risk.loc[selected].rename("risk_score").reset_index()
    queue.insert(1, "rank", range(1, len(queue) + 1))
    return queue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="batch CSV with id and the 28 predictors")
    parser.add_argument("--output", type=Path, required=True, help="destination CSV for the selected rows")
    parser.add_argument("--budget", type=float, default=cfg.REVIEW_BUDGET,
                        help="fraction of the batch to remeasure, in [0, 1] (default: %(default)s)")
    args = parser.parse_args()

    if not 0 <= args.budget <= 1:
        parser.error("--budget must be a fraction in [0, 1].")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")

    try:
        inputs = load_batch(args.input)
        selection_path = ARTIFACTS / "selection.json"
        model_path = ARTIFACTS / "selected_model.joblib"
        if not selection_path.is_file():
            raise ValueError("Run `uv run --locked python -m latentra.prediction --no-show` first.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        winner = selection.get("winner") if isinstance(selection, dict) else None
        if winner == "baseline":
            raise ValueError("Validation selected the baseline; no fitted classifier was saved.")
        if winner not in ("logistic", "tree", "forest") or not model_path.is_file():
            raise ValueError("Classifier artifacts are incomplete; rerun latentra.prediction.")
        queue = review_queue(joblib.load(model_path), inputs, args.budget)

        with TemporaryDirectory(prefix=".latentra-review-", dir=args.output.parent) as directory:
            temporary = Path(directory) / "queue.csv"
            queue.to_csv(temporary, index=False)
            temporary.replace(args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Review failed: {error}\n")

    print(f"{winner}: selected {len(queue):,} of {len(inputs):,} rows "
          f"at a {args.budget:.1%} review budget.")
    print(f"Queue: {args.output}")


if __name__ == "__main__":
    main()
