from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.hyperion.training.trainer import train_from_config

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "hyperion.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hyperion 3D-CNN and CNN-ViT models.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--allow-synthetic-demo",
        action="store_true",
        help="Permit a software demo on synthetic data; outputs are not scientific models.",
    )
    args = parser.parse_args()
    print(json.dumps(train_from_config(args.config, args.allow_synthetic_demo), indent=2))


if __name__ == "__main__":
    main()
