from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.hyperion.training.trainer import evaluate_checkpoint

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "hyperion.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Hyperion checkpoint on its saved test split.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate_checkpoint(args.config, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
