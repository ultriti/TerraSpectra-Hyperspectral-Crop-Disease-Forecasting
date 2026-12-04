import argparse
from pathlib import Path

from .trainer import train

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pearl_millet.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train the Pearl Millet water-stress 3D-CNN.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", help="Override the configured hyperspectral patch data path.")
    parser.add_argument("--epochs", type=int, help="Override the configured epoch limit.")
    args = parser.parse_args()
    train(args.config, args.data, args.epochs)


if __name__ == "__main__":
    main()
