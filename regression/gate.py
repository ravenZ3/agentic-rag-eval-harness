from dataclasses import dataclass, field

DEFAULT_THRESHOLDS = {
    "ragas/faithfulness": -0.03,
    "ragas/answer_relevancy": -0.03,
    "trajectory/goal_completion": -0.05,
    "trajectory/tool_selection_correctness": -0.05,
    "trajectory/planning_quality": -0.05,
}


@dataclass
class RegressionResult:
    is_regression: bool
    failed_metrics: list[str]
    deltas: dict[str, float]
    suppressed_by_noise: list[str] = field(default_factory=list)


def check_regression(
    run_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
    thresholds: dict[str, float] | None = None,
    noise: dict[str, float] | None = None,
    z: float = 2.0,
) -> RegressionResult:
    """
    Compare run_metrics against baseline_metrics.

    A metric regresses if its delta is below the threshold (negative = drop).

    Variance awareness: if a per-metric noise floor (run-to-run std dev) is
    supplied via ``noise``, a threshold breach is only counted as a regression
    when the drop also clears the ``z``-sigma band — i.e. ``delta < -z * sigma``.
    Drops that breach the threshold but stay inside the noise band are recorded
    in ``suppressed_by_noise`` rather than flagged: a gate must distinguish a
    real regression from sampling jitter before it blocks a deploy.

    Metrics absent from ``noise`` fall back to threshold-only behaviour.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS
    noise = noise or {}

    deltas: dict[str, float] = {}
    failed: list[str] = []
    suppressed: list[str] = []

    for metric, threshold in thresholds.items():
        if metric not in run_metrics or metric not in baseline_metrics:
            continue
        delta = run_metrics[metric] - baseline_metrics[metric]
        deltas[metric] = delta
        if delta >= threshold:
            continue
        sigma = noise.get(metric)
        if sigma is not None and delta >= -z * sigma:
            # Breached the threshold but stayed inside the noise band — jitter.
            suppressed.append(metric)
            continue
        failed.append(metric)

    return RegressionResult(
        is_regression=len(failed) > 0,
        failed_metrics=failed,
        deltas=deltas,
        suppressed_by_noise=suppressed,
    )


def check_regression_by_category(
    run_by_cat: dict[str, dict[str, float]],
    baseline_by_cat: dict[str, dict[str, float]],
    thresholds: dict[str, float] | None = None,
    noise: dict[str, float] | None = None,
    z: float = 2.0,
) -> RegressionResult:
    """Run :func:`check_regression` within each category and merge the verdicts.

    Failed/suppressed metrics and deltas are reported with a ``category::metric``
    key so a slice collapse (e.g. multi_hop tool-selection dropping while
    single_hop holds) is named explicitly. ``noise`` is keyed the same way
    (``category::metric``); a category present in the run but not the baseline is
    skipped. Same per-metric ``thresholds`` apply within every category.
    """
    noise = noise or {}
    failed: list[str] = []
    suppressed: list[str] = []
    deltas: dict[str, float] = {}

    for cat, run_metrics in run_by_cat.items():
        baseline_metrics = baseline_by_cat.get(cat)
        if not baseline_metrics:
            continue
        cat_noise = {
            key.split("::", 1)[1]: val
            for key, val in noise.items()
            if key.startswith(f"{cat}::")
        }
        res = check_regression(run_metrics, baseline_metrics, thresholds, cat_noise, z)
        failed.extend(f"{cat}::{m}" for m in res.failed_metrics)
        suppressed.extend(f"{cat}::{m}" for m in res.suppressed_by_noise)
        deltas.update({f"{cat}::{m}": d for m, d in res.deltas.items()})

    return RegressionResult(
        is_regression=len(failed) > 0,
        failed_metrics=failed,
        deltas=deltas,
        suppressed_by_noise=suppressed,
    )
