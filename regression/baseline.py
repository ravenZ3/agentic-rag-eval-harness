"""Persistence for the regression baseline.

The baseline is the reference a run is diffed against. Storing it as a small
committed JSON file is what lets CI gate on a *baseline diff* (Tier 1, fix 2)
rather than static absolute floors: the file travels with the repo, so every PR
is compared to the same agreed-on reference.
"""
import json
from pathlib import Path

DEFAULT_BASELINE_PATH = "regression/baseline.json"


def save_baseline(
    path: str | Path,
    *,
    metrics: dict[str, float],
    by_category: dict[str, dict[str, float]] | None = None,
    noise: dict[str, float] | None = None,
) -> None:
    """Write the aggregate metrics, per-category metrics, and per-metric noise
    floor that future runs are diffed against."""
    payload = {
        "metrics": metrics,
        "by_category": by_category or {},
        "noise": noise or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def load_baseline(path: str | Path) -> dict | None:
    """Return the stored baseline, or None if no baseline file exists yet.
    A missing baseline is not an error — it means there is nothing to diff
    against, so a run cannot be a regression."""
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    data.setdefault("metrics", {})
    data.setdefault("by_category", {})
    data.setdefault("noise", {})
    return data
