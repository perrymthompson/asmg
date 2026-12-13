"""Layer registry and editable score configuration for regional analysis."""

import math
from typing import Mapping

import numpy as np
import pandas as pd


HREA_LIGHTSCORE_REFERENCE_BOUNDS = (0.0, 1.0)
SOLAR_GHI_REFERENCE_BOUNDS = (1981.48095703125, 2401.154052734375)

# Empirical bounds are the 5th and 95th percentiles of valid cells in the
# aligned 1 km Horn-Sudan raster. Keep these fixed across scoring runs.
REGIONAL_REFERENCE_BOUNDS = {
    "lightscore": HREA_LIGHTSCORE_REFERENCE_BOUNDS,
    "rade9lnmu": (0.99108845, 1.0187335),
    "set_pop": (0.0, 957.37335),
    "set_prplit": (0.0, 1.0),
    "set_zscore": (-0.15167665, 1.0869317),
    "ghi_kwh_m2_year": SOLAR_GHI_REFERENCE_BOUNDS,
    "dni_kwh_m2_year": (1427.4881, 2236.0395),
    "dif_kwh_m2_year": (780.23304, 947.06158),
    "gti_kwh_m2_year": (1999.4445, 2550.1714),
    "pvout_kwh_kwp_year": (1552.6539, 1960.6537),
    "temp_c": (18.962639, 30.0),
    "pvout_kwh_kwp_month_01": (145.16717, 181.44019),
    "pvout_kwh_kwp_month_02": (136.23464, 168.64137),
    "pvout_kwh_kwp_month_03": (139.89195, 181.31069),
    "pvout_kwh_kwp_month_04": (123.89905, 166.46446),
    "pvout_kwh_kwp_month_05": (118.97758, 158.93557),
    "pvout_kwh_kwp_month_06": (100.47146, 151.56678),
    "pvout_kwh_kwp_month_07": (97.513385, 154.03605),
    "pvout_kwh_kwp_month_08": (110.05749, 155.744),
    "pvout_kwh_kwp_month_09": (121.94785, 157.84464),
    "pvout_kwh_kwp_month_10": (126.10063, 168.91576),
    "pvout_kwh_kwp_month_11": (130.77933, 171.67583),
    "pvout_kwh_kwp_month_12": (144.00505, 178.4898),
}


LAYER_CONFIG = {
    "lightscore": {
        "label": "Settlement lightscore",
        "source": "hrea",
        "indicator": "set_lightscore",
        "year": None,
        "units": "unitless (0-1)",
        "resampling": "average",
    },
    "rade9lnmu": {
        "label": "Nighttime radiance (ln(DNB radiance + 2.5))",
        "source": "hrea",
        "indicator": "rade9lnmu",
        "year": 2020,
        "units": "ln(DNB radiance + 2.5)",
        "resampling": "average",
    },
    "set_pop": {
        "label": "HREA settlement population",
        "source": "hrea",
        "indicator": "set_pop",
        "year": "static",
        "units": "estimated people per aligned cell",
        "resampling": "sum",
    },
    "set_prplit": {
        "label": "Proportion of nights settlements were lit",
        "source": "hrea",
        "indicator": "set_prplit",
        "year": 2020,
        "units": "proportion",
        "resampling": "average",
    },
    "set_zscore": {
        "label": "Mean standardized light residual",
        "source": "hrea",
        "indicator": "set_zscore",
        "year": 2020,
        "units": "standard deviations",
        "resampling": "average",
    },
    "ghi_kwh_m2_year": {
        "label": "Global horizontal irradiation (annual GHI)",
        "source": "solar",
        "source_layer": "GHI",
        "units": "kWh/m2/year",
        "resampling": "average",
    },
    "dni_kwh_m2_year": {
        "label": "Direct normal irradiation (annual DNI)",
        "source": "solar",
        "source_layer": "DNI",
        "units": "kWh/m2/year",
        "resampling": "average",
    },
    "dif_kwh_m2_year": {
        "label": "Diffuse irradiation (annual DIF)",
        "source": "solar",
        "source_layer": "DIF",
        "units": "kWh/m2/year",
        "resampling": "average",
    },
    "gti_kwh_m2_year": {
        "label": "Global tilted irradiation (annual GTI)",
        "source": "solar",
        "source_layer": "GTI",
        "units": "kWh/m2/year",
        "resampling": "average",
    },
    "pvout_kwh_kwp_year": {
        "label": "PV output (annual PVOUT)",
        "source": "solar",
        "source_layer": "PVOUT",
        "units": "kWh/kWp/year",
        "resampling": "average",
    },
    "opta_degrees": {
        "label": "Optimally tilted PV angle",
        "source": "solar",
        "source_layer": "OPTA",
        "units": "degrees",
        "resampling": "average",
    },
    "temp_c": {
        "label": "Mean air temperature",
        "source": "solar",
        "source_layer": "TEMP",
        "units": "degrees C",
        "resampling": "average",
    },
}

for month in range(1, 13):
    month_text = f"{month:02d}"
    LAYER_CONFIG[f"pvout_kwh_kwp_month_{month_text}"] = {
        "label": f"PV output (PVOUT month {month_text})",
        "source": "solar",
        "source_layer": f"PVOUT_{month_text}",
        "units": "kWh/kWp/month",
        "resampling": "average",
    }


# Edit weights, bounds, and direction here. A positive weight includes a
# component in the impact score; zero keeps it available as a map layer only.
SCORING_COMPONENTS = {
    "score_light_need": {
        "label": "Energy need score",
        "layer": "lightscore",
        "bounds": HREA_LIGHTSCORE_REFERENCE_BOUNDS,
        "higher_is_better": False,
        "weight": 0.5,
    },
    "score_solar_suitability": {
        "label": "Solar suitability score (from GHI)",
        "layer": "ghi_kwh_m2_year",
        "bounds": SOLAR_GHI_REFERENCE_BOUNDS,
        "higher_is_better": True,
        "weight": 0.0,
    },
    "score_pvout_suitability": {
        "label": "Solar suitability score (from PVOUT)",
        "layer": "pvout_kwh_kwp_year",
        "bounds": REGIONAL_REFERENCE_BOUNDS["pvout_kwh_kwp_year"],
        "higher_is_better": True,
        "weight": 0.5,
    },
    "score_radiance_need": {
        "label": "Energy need score (from nighttime radiance)",
        "layer": "rade9lnmu",
        "bounds": REGIONAL_REFERENCE_BOUNDS["rade9lnmu"],
        "higher_is_better": False,
        "weight": 0.0,
    },
    "score_population_priority": {
        "label": "Population priority score",
        "layer": "set_pop",
        "bounds": REGIONAL_REFERENCE_BOUNDS["set_pop"],
        "higher_is_better": True,
        "weight": 0.0,
    },
    "score_lit_frequency_need": {
        "label": "Energy need score (from lit-night proportion)",
        "layer": "set_prplit",
        "bounds": REGIONAL_REFERENCE_BOUNDS["set_prplit"],
        "higher_is_better": False,
        "weight": 0.0,
    },
    "score_light_residual_need": {
        "label": "Energy need score (from standardized light residual)",
        "layer": "set_zscore",
        "bounds": REGIONAL_REFERENCE_BOUNDS["set_zscore"],
        "higher_is_better": False,
        "weight": 0.0,
    },
}

_OPTIONAL_SOLAR_COMPONENTS = (
    (
        "score_dni_suitability",
        "dni_kwh_m2_year",
        "Direct-normal irradiation suitability",
        True,
    ),
    (
        "score_dif_suitability",
        "dif_kwh_m2_year",
        "Diffuse irradiation suitability",
        True,
    ),
    (
        "score_gti_suitability",
        "gti_kwh_m2_year",
        "Tilted irradiation suitability",
        True,
    ),
    (
        "score_opta_suitability",
        "opta_degrees",
        "Optimal panel tilt score",
        None,
    ),
    (
        "score_temperature_suitability",
        "temp_c",
        "Temperature suitability",
        False,
    ),
)
for score_name, layer_name, label, higher_is_better in (
    _OPTIONAL_SOLAR_COMPONENTS
):
    SCORING_COMPONENTS[score_name] = {
        "label": label,
        "layer": layer_name,
        "bounds": REGIONAL_REFERENCE_BOUNDS.get(layer_name),
        "higher_is_better": higher_is_better,
        "weight": 0.0,
    }

for month in range(1, 13):
    month_text = f"{month:02d}"
    SCORING_COMPONENTS[f"score_pvout_month_{month_text}"] = {
        "label": f"PV output suitability (month {month_text})",
        "layer": f"pvout_kwh_kwp_month_{month_text}",
        "bounds": REGIONAL_REFERENCE_BOUNDS[
            f"pvout_kwh_kwp_month_{month_text}"
        ],
        "higher_is_better": True,
        "weight": 0.0,
    }

DEFAULT_IMPACT_WEIGHTS = {
    name: component["weight"]
    for name, component in SCORING_COMPONENTS.items()
    if component["weight"] > 0
}


def _validate_bounds(lower_bound: float, upper_bound: float) -> None:
    if (
        not math.isfinite(lower_bound)
        or not math.isfinite(upper_bound)
        or lower_bound >= upper_bound
    ):
        raise ValueError("Reference bounds must be finite and increasing.")


def normalize_to_reference(
    series: pd.Series,
    lower_bound: float,
    upper_bound: float,
) -> pd.Series:
    """Normalize against fixed reference bounds, clipping to the 0-1 range."""
    _validate_bounds(lower_bound, upper_bound)
    values = pd.to_numeric(series, errors="coerce")
    return ((values - lower_bound) / (upper_bound - lower_bound)).clip(0.0, 1.0)


def normalize_array(
    values: np.ndarray,
    reference_bounds: tuple[float, float],
    higher_is_better: bool,
) -> np.ndarray:
    """Normalize a raster array to 0-1 while retaining missing cells."""
    lower_bound, upper_bound = reference_bounds
    _validate_bounds(lower_bound, upper_bound)
    normalized = np.clip(
        (values - lower_bound) / (upper_bound - lower_bound),
        0.0,
        1.0,
    )
    if not higher_is_better:
        normalized = 1.0 - normalized
    return normalized.astype("float32", copy=False)


def add_normalized_score(
    df: pd.DataFrame,
    value_col: str,
    score_col: str,
    reference_bounds: tuple[float, float],
    higher_is_better: bool,
) -> pd.DataFrame:
    """Add a layer score using fixed bounds and an explicit score direction."""
    if value_col not in df.columns:
        raise KeyError(f"Input layer '{value_col}' is missing.")

    normalized = normalize_to_reference(
        df[value_col],
        lower_bound=reference_bounds[0],
        upper_bound=reference_bounds[1],
    )
    out = df.copy()
    out[score_col] = normalized if higher_is_better else 1.0 - normalized
    return out


def compute_array_impact_score(
    raw_layers: Mapping[str, np.ndarray],
    components: Mapping[str, dict] = SCORING_COMPONENTS,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Normalize configured raster layers and combine weighted components."""
    score_arrays = {}
    active_scores = []
    for score_name, component in components.items():
        weight = component["weight"]
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Layer weights must be finite and non-negative.")
        bounds = component["bounds"]
        if bounds is None:
            if weight > 0:
                raise ValueError(
                    f"Set fixed reference bounds for '{score_name}' before "
                    "giving it a positive weight."
                )
            continue
        if component["higher_is_better"] not in (True, False):
            raise ValueError(
                f"Choose a score direction for '{score_name}' before "
                "normalizing it."
            )
        layer_name = component["layer"]
        if layer_name not in raw_layers:
            raise KeyError(
                f"Input layer '{layer_name}' for '{score_name}' is missing."
            )
        score = normalize_array(
            raw_layers[layer_name],
            tuple(bounds),
            component["higher_is_better"],
        )
        score_arrays[score_name] = score
        if weight > 0:
            active_scores.append((score_name, weight, score))

    total_weight = sum(weight for _, weight, _ in active_scores)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Sum of layer weights must be finite and positive.")

    impact = np.full_like(active_scores[0][2], np.nan, dtype="float32")
    valid = np.ones(impact.shape, dtype=bool)
    weighted_product = np.ones(impact.shape, dtype="float32")
    for _, weight, score in active_scores:
        valid &= np.isfinite(score)
        weighted_product *= np.power(
            np.nan_to_num(score, nan=1.0),
            weight / total_weight,
        )
    impact[valid] = weighted_product[valid] * 100.0
    return score_arrays, impact


def compute_impact_score(
    df: pd.DataFrame,
    light_col: str = "lightscore",
    weights: dict[str, float] | None = None,
    reference_bounds: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Compute need and weighted-geometric-mean priority scores on a 0-100 scale."""
    if weights is None:
        weights = DEFAULT_IMPACT_WEIGHTS

    if reference_bounds is None:
        reference_bounds = {light_col: HREA_LIGHTSCORE_REFERENCE_BOUNDS}
    if light_col not in reference_bounds:
        raise ValueError(f"No fixed reference bounds supplied for '{light_col}'.")

    out = df.copy()
    out = add_normalized_score(
        out,
        value_col=light_col,
        score_col="score_light_need",
        reference_bounds=reference_bounds[light_col],
        higher_is_better=False,
    )

    unknown_layers = set(weights).difference(out.columns)
    if unknown_layers:
        raise ValueError(
            f"Weight keys do not match score columns: {sorted(unknown_layers)}."
        )

    if any(
        not math.isfinite(weight) or weight < 0
        for weight in weights.values()
    ):
        raise ValueError("Layer weights must be finite and non-negative.")

    total_weight = sum(weights.values())
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Sum of layer weights must be finite and positive.")

    weighted_product = pd.Series(1.0, index=out.index, dtype="float64")
    for col_name, weight in weights.items():
        if weight == 0:
            continue
        score = pd.to_numeric(out[col_name], errors="coerce")
        invalid_values = out[col_name].notna() & score.isna()
        if invalid_values.any():
            raise ValueError(
                f"Score column '{col_name}' must contain numeric values."
            )
        if ((score.dropna() < 0.0) | (score.dropna() > 1.0)).any():
            raise ValueError(
                f"Score column '{col_name}' must be between 0 and 1."
            )
        weighted_product = weighted_product * score.pow(weight / total_weight)

    out["impact_score"] = (weighted_product * 100.0).round(2)
    return out
