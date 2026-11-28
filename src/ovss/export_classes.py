from __future__ import annotations

import argparse
from pathlib import Path

from .common import read_json, resolve_classes


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export class names from a Talk2DINO-style dataset config.")
    parser.add_argument("--dataset-config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    config = read_json(args.dataset_config)
    classes = resolve_classes(config, args.dataset_config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(classes) + "\n", encoding="utf-8")
    print(f"Saved {len(classes)} ordered classes to {args.out}")


if __name__ == "__main__":
    main()
