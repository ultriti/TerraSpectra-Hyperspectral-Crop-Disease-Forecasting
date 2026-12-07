from models.hyperion.data.scene_loader import load_hyperion_scene


def read_hyperion_raster(path: str):
    """Public geospatial reader entry point; returns an H,W,B cube and metadata."""
    return load_hyperion_scene(path)
