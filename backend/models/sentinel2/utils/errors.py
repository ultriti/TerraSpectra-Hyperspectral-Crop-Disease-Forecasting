class Sentinel2DataError(ValueError):
    """Raised when Sentinel-2 inputs are incomplete or inconsistent."""


class TrainingBlockedError(RuntimeError):
    """Raised when provenance is insufficient for supervised model training."""
