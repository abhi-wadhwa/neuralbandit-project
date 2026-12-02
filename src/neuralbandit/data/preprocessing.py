"""Five-bin binary encoding for the ten continuous CoverType features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .manifests import object_sha256


@dataclass
class CoverTypeEncoder:
    """Fixed 94 columns even when quantile boundaries coincide.

    Equal-frequency cut points cannot split ties while remaining a deterministic
    function of context. Ties go to the upper bin (searchsorted side='right');
    duplicate boundaries therefore leave empty bins instead of changing shape.
    """

    cut_points: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> CoverTypeEncoder:
        x = self._validate(x)
        if len(x) < 5:
            raise ValueError("At least five rows are required to fit quantile bins")
        self.cut_points = np.quantile(x[:, :10], [0.2, 0.4, 0.6, 0.8], axis=0, method="linear").T
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = self._validate(x)
        if self.cut_points is None:
            raise ValueError("Encoder must be fitted before transform")
        output = np.zeros((len(x), 94), dtype=np.uint8)
        rows = np.arange(len(x))
        for feature in range(10):
            bins = np.searchsorted(self.cut_points[feature], x[:, feature], side="right")
            output[rows, 5 * feature + bins] = 1
        output[:, 50:] = x[:, 10:].astype(np.uint8)
        return output

    def manifest(self) -> dict:
        if self.cut_points is None:
            raise ValueError("Encoder is not fitted")
        result = {
            "encoder": "covtype_quantile_onehot_v1",
            "input_features": 54,
            "output_features": 94,
            "quantiles": [0.2, 0.4, 0.6, 0.8],
            "quantile_method": "linear",
            "cut_points": self.cut_points.tolist(),
            "ties": "upper_bin",
            "duplicate_boundaries": "preserve_empty_bins",
            "feature_order": "10 continuous features, 5 bins each; original 44 binary columns",
        }
        result["preprocessing_sha256"] = object_sha256(result)
        return result

    @staticmethod
    def _validate(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != 54 or not np.isfinite(x).all():
            raise ValueError("CoverType features must be finite with shape (n,54)")
        if not np.isin(x[:, 10:], [0, 1]).all():
            raise ValueError("CoverType's last 44 columns must be binary")
        return x
