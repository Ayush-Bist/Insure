"""Rating engine: turns a product + applicant factors into an annual premium with an
explainable breakdown (every multiplier is listed so staff and the AI assistant can
explain a price)."""
from __future__ import annotations

from datetime import date


class RatingError(ValueError):
    pass


def _num(factors: dict, key: str, default=None, lo=None, hi=None) -> float:
    if key not in factors or factors[key] in (None, ""):
        if default is None:
            raise RatingError(f"missing rating factor '{key}'")
        return default
    try:
        v = float(factors[key])
    except (TypeError, ValueError):
        raise RatingError(f"rating factor '{key}' must be a number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise RatingError(f"rating factor '{key}' must be between {lo} and {hi}")
    return v


def _bool(factors: dict, key: str) -> bool:
    v = factors.get(key, False)
    return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "y")


def rate(line: str, base_premium: float, coverage_amount: float, deductible: float,
         factors: dict) -> dict:
    steps: list[tuple[str, float]] = []

    def apply(label: str, mult: float):
        steps.append((label, round(mult, 3)))

    # Coverage: premium scales sub-linearly with the insured amount.
    reference = {"auto": 25_000, "home": 300_000, "health": 100_000, "life": 250_000, "travel": 10_000}[line]
    apply(f"coverage {coverage_amount:,.0f}", (coverage_amount / reference) ** 0.8)
    # Higher deductible -> cheaper.
    apply(f"deductible {deductible:,.0f}", max(0.6, 1 - (deductible / max(coverage_amount, 1)) * 4))

    if line == "auto":
        age = _num(factors, "driver_age", lo=16, hi=100)
        apply("young driver" if age < 25 else "senior driver" if age > 70 else "driver age", 1.6 if age < 25 else 1.25 if age > 70 else 1.0)
        year = _num(factors, "vehicle_year", lo=1980, hi=date.today().year + 1)
        apply("vehicle age", 1 + min(date.today().year - year, 20) * 0.01)
        mileage = _num(factors, "annual_mileage", default=12_000, lo=0, hi=100_000)
        apply("annual mileage", 0.85 + mileage / 40_000)
        prior = _num(factors, "prior_claims", default=0, lo=0, hi=20)
        apply("prior claims", 1 + prior * 0.2)
    elif line == "home":
        built = _num(factors, "construction_year", lo=1800, hi=date.today().year)
        apply("building age", 1 + min(date.today().year - built, 100) * 0.004)
        apply("flood zone", 1.45 if _bool(factors, "flood_zone") else 1.0)
        apply("security system", 0.9 if _bool(factors, "security_system") else 1.0)
    elif line == "health":
        age = _num(factors, "age", lo=0, hi=110)
        apply("age band", 0.7 + (age / 50) ** 2 * 0.6)
        apply("smoker", 1.5 if _bool(factors, "smoker") else 1.0)
        conds = _num(factors, "pre_existing_conditions", default=0, lo=0, hi=10)
        apply("pre-existing conditions", 1 + conds * 0.15)
    elif line == "life":
        age = _num(factors, "age", lo=18, hi=80)
        apply("age band", 0.5 + (age / 40) ** 2.2 * 0.5)
        apply("smoker", 2.0 if _bool(factors, "smoker") else 1.0)
        term = _num(factors, "term_years", default=20, lo=5, hi=40)
        apply("term length", 0.8 + term / 100)
    elif line == "travel":
        days = _num(factors, "trip_days", lo=1, hi=365)
        apply("trip length", max(1.0, days / 7) ** 0.9)
        region = str(factors.get("destination_region", "worldwide")).lower()
        apply(f"region {region}", {"domestic": 0.6, "europe": 1.0, "worldwide": 1.4}.get(region, 1.4))
        age = _num(factors, "traveler_age", default=35, lo=0, hi=100)
        apply("traveler age", 1.8 if age > 70 else 1.0)
    else:
        raise RatingError(f"unsupported line {line}")

    premium = base_premium
    for _, m in steps:
        premium *= m
    premium = round(max(premium, 25.0), 2)
    return {
        "annual_premium": premium,
        "monthly_premium": round(premium / 12, 2),
        "breakdown": [{"factor": label, "multiplier": m} for label, m in steps],
        "base_premium": base_premium,
    }
