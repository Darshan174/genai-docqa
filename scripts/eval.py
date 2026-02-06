from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from docqa.eval.runner import run_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation")
    parser.add_argument("dataset", help="JSONL file with questions")
    parser.add_argument("--output", help="Optional output JSON file")
    args = parser.parse_args()

    payload = run_eval(args.dataset, args.output)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
