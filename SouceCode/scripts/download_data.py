"""Download or check the required public datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.dataset import DATASET_NAMES, load_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=DATASET_NAMES)
    parser.add_argument("--offline", action="store_true", help="Read only datasets cached locally")
    args = parser.parse_args()

    failures = []
    for name in args.datasets:
        try:
            raw = load_dataset(name, args.data_dir, offline=args.offline)
        except (OSError, ValueError, RuntimeError) as error:
            failures.append(name)
            print(f"{name}: {error}", file=sys.stderr, flush=True)
            continue
        rows, columns = raw.x.shape
        print(f"{name}: {rows:,} rows, {columns} original features, {raw.source}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
