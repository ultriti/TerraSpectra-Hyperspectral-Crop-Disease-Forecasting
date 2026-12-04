# Hyperion model location

The Hyperion 3D-CNN + ViT pipeline has been integrated under `backend/models/hyperion/`, separate from `backend/models/pearl_millet/`. It shares no generic Python `src` imports with the Pearl Millet package.

See `backend/models/README.md` for backend setup, model commands, API routes, and data limitations. The `train.py` in this folder remains a compatibility entry point.

Important: the available Hyperion patches and scene are documented as synthetic; there is no scientifically valid trained checkpoint. The API reports Hyperion inference as unavailable until suitable verified data and weights are supplied.
