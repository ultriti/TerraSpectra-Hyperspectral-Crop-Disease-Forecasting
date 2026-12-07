from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ..utils.errors import Sentinel2DataError
from .band_processor import SENTINEL2_INPUT_BANDS


@dataclass(frozen=True)
class Sentinel2L2AMetadata:
    quantification_value: float
    band_offsets_dn: dict[str, float]


def read_l2a_metadata(path: str | Path) -> Sentinel2L2AMetadata:
    """Read L2A quantification value and per-band BOA offsets from product XML."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise Sentinel2DataError(f"Unable to parse Sentinel-2 metadata XML: {exc}") from exc

    def local_name(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    quantification = None
    offsets: dict[str, float] = {}
    for element in root.iter():
        name = local_name(element.tag)
        if name == "BOA_QUANTIFICATION_VALUE" and element.text:
            try:
                quantification = float(element.text)
            except ValueError as exc:
                raise Sentinel2DataError(
                    "Sentinel-2 L2A XML has an invalid BOA_QUANTIFICATION_VALUE."
                ) from exc
        elif name == "BOA_ADD_OFFSET":
            band_id = element.attrib.get("band_id")
            if band_id is not None and element.text:
                try:
                    index = int(band_id)
                    offset = float(element.text)
                except ValueError as exc:
                    raise Sentinel2DataError(
                        "Sentinel-2 L2A XML has an invalid BOA_ADD_OFFSET."
                    ) from exc
                if 0 <= index < len(SENTINEL2_INPUT_BANDS):
                    if not math.isfinite(offset):
                        raise Sentinel2DataError("Sentinel-2 L2A XML has a non-finite BOA_ADD_OFFSET.")
                    offsets[SENTINEL2_INPUT_BANDS[index]] = offset
    if quantification is None or not math.isfinite(quantification) or quantification <= 0:
        raise Sentinel2DataError("Sentinel-2 L2A XML has no positive BOA_QUANTIFICATION_VALUE.")
    return Sentinel2L2AMetadata(quantification, offsets)
