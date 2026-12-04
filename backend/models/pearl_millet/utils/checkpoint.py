from pathlib import Path

import torch


def save_checkpoint(path: str | Path, state: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(output)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid TerraSpectra checkpoint: {path}")
    return checkpoint
