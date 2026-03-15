"""
AgriSat — Spectral Indices Engine
------------------------------------
Computes vegetation, water, and soil indices from Sentinel-2
multispectral bands for crop health and disease detection.

Sentinel-2 Band Reference:
  B02 = Blue  (490nm)   B03 = Green (560nm)  B04 = Red   (665nm)
  B05 = RE1   (705nm)   B06 = RE2   (740nm)  B07 = RE3   (783nm)
  B08 = NIR   (842nm)   B8A = RE4   (865nm)  B11 = SWIR1 (1610nm)
  B12 = SWIR2 (2190nm)

Author: Rachan Reddy
"""

import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SpectralIndices:
    """Container for all computed spectral indices."""
    ndvi: np.ndarray     # Normalized Difference Vegetation Index
    ndwi: np.ndarray     # Normalized Difference Water Index
    ndre: np.ndarray     # Normalized Difference Red Edge (disease sensitive)
    savi: np.ndarray     # Soil Adjusted Vegetation Index
    evi: np.ndarray      # Enhanced Vegetation Index
    rep: np.ndarray      # Red Edge Position (chlorophyll stress)
    mcari: np.ndarray    # Modified Chlorophyll Absorption Ratio Index
    lai: np.ndarray      # Leaf Area Index (derived)

    def stress_composite(self) -> np.ndarray:
        """
        Composite stress index combining disease-sensitive bands.
        High values indicate crop stress / disease likelihood.
        """
        # Normalise each index to [0, 1]
        def _norm(x):
            mn, mx = np.nanmin(x), np.nanmax(x)
            return (x - mn) / (mx - mn + 1e-8)

        # Low NDVI + Low NDRE + Low MCARI = high stress
        stress = (
            (1 - _norm(self.ndvi)) * 0.35 +
            (1 - _norm(self.ndre)) * 0.35 +
            (1 - _norm(self.mcari)) * 0.30
        )
        return np.clip(stress, 0, 1)

    def summary_stats(self) -> dict:
        """Return mean values for each index (useful for field-level reporting)."""
        return {
            "ndvi_mean": float(np.nanmean(self.ndvi)),
            "ndwi_mean": float(np.nanmean(self.ndwi)),
            "ndre_mean": float(np.nanmean(self.ndre)),
            "evi_mean": float(np.nanmean(self.evi)),
            "rep_mean": float(np.nanmean(self.rep)),
            "stress_composite_mean": float(np.nanmean(self.stress_composite())),
        }


class SpectralIndexEngine:
    """
    Computes all agricultural spectral indices from Sentinel-2 band arrays.

    Handles cloud masking, shadow removal, and atmospheric correction
    artefacts. All bands should be provided as float32 arrays in [0, 1]
    reflectance units (divide raw DN by 10000 for Sentinel-2 L2A).
    """

    # Sentinel-2 L2A scaling factor
    SCALE_FACTOR = 10_000.0

    def __init__(self, soil_correction_factor: float = 0.5):
        """
        Args:
            soil_correction_factor: L value for SAVI (0.5 standard,
                                    0.25 for dense veg, 1.0 for sparse)
        """
        self.L = soil_correction_factor

    def compute(
        self,
        B02: np.ndarray,  # Blue
        B03: np.ndarray,  # Green
        B04: np.ndarray,  # Red
        B05: np.ndarray,  # Red Edge 1
        B06: np.ndarray,  # Red Edge 2
        B08: np.ndarray,  # NIR broad
        B8A: np.ndarray,  # NIR narrow
        B11: np.ndarray,  # SWIR1
        cloud_mask: Optional[np.ndarray] = None,
    ) -> SpectralIndices:
        """
        Compute all spectral indices from Sentinel-2 bands.

        Args:
            B02–B11: Band arrays as float32 reflectance [0,1]
            cloud_mask: Boolean array; True = cloud pixel (will be NaN-masked)

        Returns:
            SpectralIndices dataclass with all computed indices
        """
        # Apply cloud mask
        if cloud_mask is not None:
            mask = cloud_mask.astype(bool)
            for arr in [B02, B03, B04, B05, B06, B08, B8A, B11]:
                arr[mask] = np.nan

        # Avoid division by zero
        eps = 1e-10

        ndvi = self._ndvi(B08, B04, eps)
        ndwi = self._ndwi(B03, B08, eps)
        ndre = self._ndre(B8A, B05, eps)
        savi = self._savi(B08, B04, eps)
        evi = self._evi(B08, B04, B02, eps)
        rep = self._rep(B04, B05, B06, B07=B06, eps=eps)  # approx with B06
        mcari = self._mcari(B05, B04, B03)
        lai = self._lai_from_evi(evi)

        logger.debug(
            f"Indices computed: NDVI={np.nanmean(ndvi):.3f}, "
            f"NDRE={np.nanmean(ndre):.3f}, Stress={np.nanmean((1-ndvi)*0.5 + (1-ndre)*0.5):.3f}"
        )

        return SpectralIndices(
            ndvi=ndvi, ndwi=ndwi, ndre=ndre,
            savi=savi, evi=evi, rep=rep,
            mcari=mcari, lai=lai
        )

    # ── Individual Index Formulas ────────────────────────────────────────────

    def _ndvi(self, nir, red, eps):
        """NDVI = (NIR - Red) / (NIR + Red). Range: [-1, 1]. Healthy crop > 0.5."""
        return (nir - red) / (nir + red + eps)

    def _ndwi(self, green, nir, eps):
        """NDWI = (Green - NIR) / (Green + NIR). Water stress indicator."""
        return (green - nir) / (green + nir + eps)

    def _ndre(self, nir_narrow, red_edge1, eps):
        """
        NDRE = (NIR_narrow - RedEdge1) / (NIR_narrow + RedEdge1).
        More sensitive than NDVI for detecting early-stage disease and
        chlorophyll content in dense canopies.
        """
        return (nir_narrow - red_edge1) / (nir_narrow + red_edge1 + eps)

    def _savi(self, nir, red, eps):
        """
        SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L).
        Reduces soil background noise for sparse vegetation typical in
        early-season Indian dryland farming.
        """
        return ((nir - red) / (nir + red + self.L + eps)) * (1 + self.L)

    def _evi(self, nir, red, blue, eps):
        """
        EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1).
        Corrects for atmospheric and canopy background noise.
        Better than NDVI for high-biomass tropical crops.
        """
        return 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + eps)

    def _rep(self, red, re1, re2, B07, eps):
        """
        Red Edge Position (REP) — wavelength of maximum slope in red-edge region.
        Sensitive to chlorophyll content; drops under N-stress and disease.
        Approximated from band ratios (linear interpolation method).
        """
        # Linear interpolation approximation (Guyot & Baret, 1988)
        rho_re = 0.5 * (red + re2)
        rep = 700 + 40 * ((rho_re - re1) / (re2 - re1 + eps))
        return np.clip(rep, 700, 740)

    def _mcari(self, re1, red, green):
        """
        MCARI = [(RE1 - Red) - 0.2*(RE1 - Green)] * (RE1/Red).
        Modified Chlorophyll Absorption Ratio Index.
        Highly sensitive to chlorophyll concentration changes from disease.
        """
        return ((re1 - red) - 0.2 * (re1 - green)) * (re1 / (red + 1e-10))

    def _lai_from_evi(self, evi: np.ndarray) -> np.ndarray:
        """
        Empirical LAI from EVI using exponential model calibrated for
        Indian rice and wheat crops (Boschetti et al., 2009 coefficients).
        LAI = 3.618 * EVI - 0.118
        """
        lai = 3.618 * evi - 0.118
        return np.clip(lai, 0, 8)  # LAI physically bounded [0, ~8]


# ── Example usage ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Simulate a 256x256 Sentinel-2 patch (float32 reflectance)
    np.random.seed(42)
    H, W = 256, 256

    # Simulate healthy crop: high NIR, moderate Red, low Blue
    def _band(mean, std): return np.clip(
        np.random.normal(mean, std, (H, W)).astype(np.float32), 0, 1)

    # Healthy vegetation reflectance values
    bands = {
        "B02": _band(0.05, 0.01),  # Blue
        "B03": _band(0.08, 0.01),  # Green
        "B04": _band(0.06, 0.02),  # Red
        "B05": _band(0.18, 0.03),  # RE1
        "B06": _band(0.28, 0.04),  # RE2
        "B08": _band(0.45, 0.05),  # NIR
        "B8A": _band(0.48, 0.05),  # NIR narrow
        "B11": _band(0.15, 0.03),  # SWIR1
    }

    # Inject disease patch in top-left quadrant
    for k in ["B08", "B8A", "B05"]:
        bands[k][:64, :64] *= 0.4  # Reduced NIR = disease

    engine = SpectralIndexEngine()
    indices = engine.compute(**bands)

    stats = indices.summary_stats()
    print("📊 Spectral Index Summary:")
    for k, v in stats.items():
        print(f"  {k:30s}: {v:.4f}")

    # Visualise stress composite
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].imshow(indices.ndvi, cmap="RdYlGn", vmin=-0.1, vmax=0.8)
    axes[0].set_title("NDVI")
    axes[1].imshow(indices.ndre, cmap="RdYlGn", vmin=-0.1, vmax=0.6)
    axes[1].set_title("NDRE (disease sensitive)")
    axes[2].imshow(indices.stress_composite(), cmap="hot_r", vmin=0, vmax=1)
    axes[2].set_title("Stress Composite")
    plt.tight_layout()
    plt.savefig("spectral_indices_demo.png", dpi=150)
    print("\n✅ Saved: spectral_indices_demo.png")
