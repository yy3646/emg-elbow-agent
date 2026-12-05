"""Command line entry point. Run from the directory containing emg_tools."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import inspect_recordings, read_split
from .evaluation import score
from .models import HISTORY_MENU, fit_candidate, fit_fixed, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Directory containing manifest.csv")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--split", choices=["train", "validation", "test"], default="train")
    fit = sub.add_parser("fit")
    fit.add_argument("--model", choices=["fixed", "tcn", "ridge"], default="fixed")
    fit.add_argument("--history", choices=HISTORY_MENU, type=int, required=True)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--rms-width", type=int)
    fit.add_argument("--order", choices=["raw", "scale", "rms", "rms-scale", "scale-rms"])
    fit.add_argument("--alpha", type=float)
    fit.add_argument("--out", type=Path, required=True)
    predict = sub.add_parser("predict")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--split", choices=["test", "validation"], required=True)
    predict.add_argument("--out", type=Path, required=True)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("--split", choices=["test", "validation"], required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--out-dir", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "inspect":
        print(inspect_recordings(read_split(a.data, a.split)).to_string(index=False))
    elif a.command == "fit":
        if a.model == "fixed" and (a.rms_width is not None or a.order is not None):
            parser.error("The fixed pipeline requires raw EMG")
        if a.model != "ridge" and a.alpha is not None:
            parser.error("Only ridge accepts alpha")
        train, val = read_split(a.data, "train"), read_split(a.data, "validation")
        if a.model == "fixed":
            model = fit_fixed(train, val, a.history, seed=a.seed)
        else:
            model = fit_candidate(train, val, kind=a.model, history=a.history,
                                  rms_width=a.rms_width, order=a.order, seed=a.seed,
                                  alpha=a.alpha)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, a.out)
    elif a.command == "predict":
        model = joblib.load(a.checkpoint)
        result = predictions(model, read_split(a.data, a.split, include_targets=False))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(a.out, index=False)
    else:
        tables = score(a.data, a.split, pd.read_csv(a.predictions))
        a.out_dir.mkdir(parents=True, exist_ok=True)
        for name, table in zip(("per_recording", "per_load", "overall"), tables):
            table.to_csv(a.out_dir / f"{name}.csv", index=False)
        print(tables[-1].to_string(index=False))


if __name__ == "__main__":
    main()
