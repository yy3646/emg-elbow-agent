"""Run from the repository root with python -m emg_scoring --help."""
import argparse
from pathlib import Path

from .analysis import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Evaluator dataset with manifest and targets")
    parser.add_argument("--out", type=Path, required=True, help="New results directory outside the source repository")
    args = parser.parse_args()
    result = evaluate(args.handoff, args.data, args.out)
    print(f"Scored {result['completed']}/{result['planned']} runs. Results: {args.out.resolve() / 'results.html'}")
    return 0 if result["completed"] == result["expected_eligible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
