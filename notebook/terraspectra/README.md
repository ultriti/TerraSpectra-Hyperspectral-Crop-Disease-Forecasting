# Pearl Millet model location

The Pearl Millet water-stress model has been integrated into the FastAPI backend under `backend/models/pearl_millet/`. Its model-specific data, training, inference, configuration, tests, and artifacts now live beside each other; it no longer shares a generic `src` import namespace with Hyperion.

See `backend/models/README.md` for backend setup, training and API prediction instructions. The `train.py` in this folder remains a compatibility entry point and forwards to the integrated package.

The local dataset's provenance remains to be reconciled with workspace metadata before presenting metrics as agronomic evidence.
