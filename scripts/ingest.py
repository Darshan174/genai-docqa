from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from docqa.ingestion.pipeline import ingest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents")
    parser.add_argument("path", help="File or directory to ingest")
    args = parser.parse_args()

    result = ingest_path(args.path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
