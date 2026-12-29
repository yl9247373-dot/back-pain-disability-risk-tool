import json
import math
from pathlib import Path


def expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def test_model_parameters_integrity():
    p = json.loads((Path(__file__).resolve().parents[1] / "model_parameters.json").read_text(encoding="utf-8"))
    assert len(p["full_25_model"]["feature_order"]) == 25
    assert len(p["rapid_10_model"]["feature_order"]) == 10
    for key in ("full_25_model", "rapid_10_model"):
        spec = p[key]
        # Verify reference patient produces valid calibrated probabilities in (0, 1) across all 3 countries
        for reg in ("charls", "hrs", "elsa"):
            eta = spec["intercept"]
            p0 = expit(eta)
            a = spec["country_recalibration"][reg]["alpha"]
            b = spec["country_recalibration"][reg]["beta"]
            p_cal = expit(a + b * logit(p0))
            assert 0.0 < p_cal < 1.0


if __name__ == "__main__":
    test_model_parameters_integrity()
    print("Standalone JSON parameter integrity test PASSED.")
