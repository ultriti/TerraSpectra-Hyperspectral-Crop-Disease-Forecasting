from __future__ import annotations

import argparse
import json
from pathlib import Path

from .trainer import train_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sentinel-2 crop water-stress models.")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "sentinel2.yaml"),
    )
    args = parser.parse_args()
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Training requires PyYAML.") from exc
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    repository_root = Path(__file__).resolve().parents[4]
    result = train_all(config, repository_root)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
