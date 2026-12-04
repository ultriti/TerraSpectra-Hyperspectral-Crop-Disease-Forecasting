"""
TerraSpectra – PCA Dimensionality Reduction Module
===================================================
Applies scikit-learn PCA to hyperspectral cubes.
Saves artifacts (model, metadata, plots) to backend/artifacts/pca/.
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False


# ─── Core PCA ────────────────────────────────────────────────────────────────

def run_pca(
    cube: np.ndarray,
    n_components: int = 10,
    fit_on_all: bool = True,
    train_mask: Optional[np.ndarray] = None,
    standardize: bool = True,
) -> Dict[str, Any]:
    """
    Apply PCA to a hyperspectral cube.

    Parameters
    ----------
    cube          : (H, W, bands) float32
    n_components  : number of PCA components
    fit_on_all    : if True, fit PCA on all pixels (use for exploration)
                    if False, fit only on train_mask pixels (use for evaluation)
    train_mask    : bool mask (H, W) – pixels used for fitting when fit_on_all=False
    standardize   : apply StandardScaler before PCA

    Returns
    -------
    dict with:
        reduced_cube        : (H, W, n_components)  PCA-transformed pixels
        explained_variance  : list of per-component explained variance ratios
        cumulative_variance : cumulative explained variance
        pca_model           : fitted sklearn PCA
        scaler              : fitted StandardScaler (or None)
        n_components        : actual components
        component_images    : list of (H, W) arrays for each component
    """
    H, W, B = cube.shape
    n_components = min(n_components, B, H * W)

    flat = cube.reshape(-1, B).astype(np.float64)

    # Determine fit pixels
    if not fit_on_all and train_mask is not None:
        fit_flat = flat[train_mask.flatten()]
    else:
        fit_flat = flat

    # Optional standardization
    scaler = None
    if standardize:
        scaler = StandardScaler()
        fit_flat = scaler.fit_transform(fit_flat)
        flat_scaled = scaler.transform(flat)
    else:
        flat_scaled = flat

    # Fit PCA
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(fit_flat)

    # Transform all pixels
    reduced_flat = pca.transform(flat_scaled)   # (H*W, n_components)
    reduced_cube = reduced_flat.reshape(H, W, n_components).astype(np.float32)

    # Component images (normalized to [0,1] for visualization)
    component_images = []
    for c in range(n_components):
        img = reduced_cube[:, :, c]
        mn, mx = img.min(), img.max()
        component_images.append(((img - mn) / (mx - mn + 1e-8)).astype(np.float32))

    ev = pca.explained_variance_ratio_.tolist()
    cum_ev = np.cumsum(pca.explained_variance_ratio_).tolist()

    return {
        "reduced_cube":        reduced_cube,
        "explained_variance":  ev,
        "cumulative_variance": cum_ev,
        "pca_model":           pca,
        "scaler":              scaler,
        "n_components":        n_components,
        "n_bands_input":       B,
        "component_images":    component_images,
        "total_variance_captured": cum_ev[-1] if cum_ev else 0.0,
    }


# ─── Artifact saving ─────────────────────────────────────────────────────────

def save_pca_artifacts(result: Dict[str, Any], output_dir: str) -> Dict[str, str]:
    """
    Save PCA model, metadata, and reduced cube to output_dir.

    Returns dict mapping artifact name → file path.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved = {}

    # 1. PCA model
    model_path = out / "pca_model.joblib"
    joblib.dump(result["pca_model"], model_path)
    saved["pca_model"] = str(model_path)

    # 2. Scaler
    if result["scaler"] is not None:
        scaler_path = out / "pca_scaler.joblib"
        joblib.dump(result["scaler"], scaler_path)
        saved["pca_scaler"] = str(scaler_path)

    # 3. Reduced cube
    cube_path = out / "reduced_cube.npy"
    np.save(cube_path, result["reduced_cube"])
    saved["reduced_cube"] = str(cube_path)

    # 4. Metadata JSON
    meta = {
        "n_components":           result["n_components"],
        "n_bands_input":          result["n_bands_input"],
        "explained_variance":     result["explained_variance"],
        "cumulative_variance":    result["cumulative_variance"],
        "total_variance_captured": result["total_variance_captured"],
    }
    meta_path = out / "pca_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    saved["pca_metadata"] = str(meta_path)

    return saved


# ─── Plots ───────────────────────────────────────────────────────────────────

def generate_pca_plots(
    cube: np.ndarray,
    labels: Optional[np.ndarray],
    wavelengths: Optional[np.ndarray],
    output_dir: str,
    result: Optional[Dict[str, Any]] = None,
    n_components: int = 10,
) -> Dict[str, str]:
    """
    Generate and save PCA visualization plots.

    Returns dict mapping plot name → file path.
    """
    if not MPL_AVAILABLE:
        return {}

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Run PCA if not provided
    if result is None:
        result = run_pca(cube, n_components=n_components)

    saved = {}
    H, W, B = cube.shape
    flat = cube.reshape(-1, B)

    # 1. Explained variance bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    nc = result["n_components"]
    ev = result["explained_variance"]
    cum_ev = result["cumulative_variance"]

    axes[0].bar(range(1, nc + 1), [v * 100 for v in ev], color="#00f0ff", alpha=0.8)
    axes[0].set_xlabel("Principal Component", fontsize=12)
    axes[0].set_ylabel("Explained Variance (%)", fontsize=12)
    axes[0].set_title("Per-Component Explained Variance", fontsize=13, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(1, nc + 1), [v * 100 for v in cum_ev],
                 "o-", color="#00ff88", linewidth=2, markersize=5)
    axes[1].axhline(y=90, color="#ef4444", linestyle="--", alpha=0.7, label="90%")
    axes[1].axhline(y=95, color="#f59e0b", linestyle="--", alpha=0.7, label="95%")
    axes[1].set_xlabel("Principal Component", fontsize=12)
    axes[1].set_ylabel("Cumulative Explained Variance (%)", fontsize=12)
    axes[1].set_title("Cumulative Explained Variance", fontsize=13, fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 102)

    fig.suptitle(f"PCA Analysis – {B}-Band Hyperspectral Cube",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    ev_path = out / "pca_explained_variance.png"
    fig.savefig(ev_path, dpi=150)
    plt.close(fig)
    saved["pca_explained_variance"] = str(ev_path)

    # 2. First 3 PCA component images
    n_show = min(3, result["n_components"])
    fig, axes = plt.subplots(1, n_show + 1, figsize=(4 * (n_show + 1), 4))
    if n_show == 0:
        plt.close(fig)
    else:
        # Scatter (PC1 vs PC2) colored by label
        pca2 = PCA(n_components=2, random_state=42)
        coords = pca2.fit_transform(flat)

        ax0 = axes[0]
        if labels is not None:
            mask_h = labels.flatten() == 0
            mask_s = labels.flatten() == 1
            ax0.scatter(coords[mask_h, 0], coords[mask_h, 1],
                        c="#22c55e", alpha=0.4, s=4, label="Healthy")
            ax0.scatter(coords[mask_s, 0], coords[mask_s, 1],
                        c="#ef4444", alpha=0.4, s=4, label="Stressed")
            ax0.legend(markerscale=3, fontsize=9)
        else:
            ax0.scatter(coords[:, 0], coords[:, 1], c="#00f0ff", alpha=0.4, s=4)
        ax0.set_title("PC1 vs PC2 Scatter", fontsize=10, fontweight="bold")
        ax0.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
        ax0.set_ylabel(f"PC2 ({ev[1]*100:.1f}%" if len(ev) > 1 else "PC2")
        ax0.grid(True, alpha=0.3)

        for i in range(n_show):
            img = result["component_images"][i]
            axes[i + 1].imshow(img, cmap="viridis")
            axes[i + 1].set_title(f"PC{i+1} ({ev[i]*100:.1f}%)",
                                   fontsize=10, fontweight="bold")
            axes[i + 1].axis("off")

        fig.suptitle("PCA Components – Hyperspectral Cube", fontsize=13, fontweight="bold")
        plt.tight_layout()
        comp_path = out / "pca_components.png"
        fig.savefig(comp_path, dpi=150)
        plt.close(fig)
        saved["pca_components"] = str(comp_path)

    return saved


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    HERE = Path(__file__).resolve().parent.parent
    npz_path = HERE / "data" / "processed" / "hsi_training_data.npz"
    if not npz_path.exists():
        npz_path = HERE / "data" / "TerraSpectra_Synthetic_Demo_Dataset" / "synthetic_hsi_demo.npz"

    import sys
    sys.path.insert(0, str(HERE))
    from preprocessing.hyperspectral_preprocessor import load_npz

    print(f"Loading {npz_path} ...")
    cube, labels, wavelengths = load_npz(str(npz_path))
    print(f"  cube shape: {cube.shape}")

    print("Running PCA (10 components)...")
    result = run_pca(cube, n_components=10)
    print(f"  Explained variance (first 5): "
          f"{[round(v*100,1) for v in result['explained_variance'][:5]]}%")
    print(f"  Total variance captured: {result['total_variance_captured']*100:.1f}%")

    art_dir = HERE / "artifacts" / "pca"
    saved = save_pca_artifacts(result, str(art_dir))
    print(f"  Artifacts saved: {list(saved.keys())}")

    plots = generate_pca_plots(cube, labels, wavelengths, str(art_dir), result=result)
    print(f"  Plots saved: {list(plots.keys())}")
    print("Done.")
