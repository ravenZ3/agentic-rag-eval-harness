import pytest
from regression.gate import (
    check_regression,
    check_regression_by_category,
    assess_run,
    DEFAULT_THRESHOLDS,
)


def test_no_regression_when_metrics_stable():
    baseline = {"ragas/faithfulness": 0.85, "trajectory/goal_completion": 0.80}
    run = {"ragas/faithfulness": 0.86, "trajectory/goal_completion": 0.81}
    result = check_regression(run, baseline)
    assert not result.is_regression
    assert result.failed_metrics == []


def test_regression_detected_on_faithfulness_drop():
    baseline = {"ragas/faithfulness": 0.90}
    run = {"ragas/faithfulness": 0.85}  # Δ = -0.05, threshold = -0.03
    result = check_regression(run, baseline)
    assert result.is_regression
    assert "ragas/faithfulness" in result.failed_metrics
    assert result.deltas["ragas/faithfulness"] == pytest.approx(-0.05)


def test_regression_not_triggered_within_threshold():
    baseline = {"ragas/faithfulness": 0.90}
    run = {"ragas/faithfulness": 0.88}  # Δ = -0.02, threshold = -0.03 → OK
    result = check_regression(run, baseline)
    assert not result.is_regression


def test_regression_on_multiple_metrics():
    baseline = {
        "ragas/faithfulness": 0.90,
        "trajectory/tool_selection_correctness": 0.91,
    }
    run = {
        "ragas/faithfulness": 0.85,
        "trajectory/tool_selection_correctness": 0.68,
    }
    result = check_regression(run, baseline)
    assert result.is_regression
    assert len(result.failed_metrics) == 2


def test_missing_metric_skipped_gracefully():
    baseline = {"ragas/faithfulness": 0.90, "trajectory/goal_completion": 0.80}
    run = {"ragas/faithfulness": 0.85}  # goal_completion absent from run
    result = check_regression(run, baseline)
    assert "ragas/faithfulness" in result.deltas
    assert "trajectory/goal_completion" not in result.deltas


def test_custom_thresholds():
    baseline = {"ragas/faithfulness": 0.90}
    run = {"ragas/faithfulness": 0.88}
    # Δ = -0.02 which is below custom threshold of -0.01
    result = check_regression(run, baseline, thresholds={"ragas/faithfulness": -0.01})
    assert result.is_regression


def test_improvement_not_flagged():
    baseline = {"ragas/faithfulness": 0.80}
    run = {"ragas/faithfulness": 0.90}  # improvement
    result = check_regression(run, baseline)
    assert not result.is_regression
    assert result.deltas["ragas/faithfulness"] == pytest.approx(0.10)


# --- variance-aware significance (Tier 1, fix 1) ---

def test_drop_within_noise_floor_is_suppressed():
    # Δ = -0.05 breaches threshold -0.03, but the metric's run-to-run noise is
    # σ=0.04, so the 2σ band (±0.08) swallows the drop → not a real regression.
    baseline = {"ragas/faithfulness": 0.90}
    run = {"ragas/faithfulness": 0.85}
    result = check_regression(run, baseline, noise={"ragas/faithfulness": 0.04}, z=2.0)
    assert not result.is_regression
    assert "ragas/faithfulness" not in result.failed_metrics
    assert "ragas/faithfulness" in result.suppressed_by_noise


def test_drop_exceeds_noise_floor_is_flagged():
    # Same Δ = -0.05, but σ=0.01 → 2σ band is ±0.02, the drop clears it → real.
    baseline = {"ragas/faithfulness": 0.90}
    run = {"ragas/faithfulness": 0.85}
    result = check_regression(run, baseline, noise={"ragas/faithfulness": 0.01}, z=2.0)
    assert result.is_regression
    assert "ragas/faithfulness" in result.failed_metrics
    assert "ragas/faithfulness" not in result.suppressed_by_noise


def test_metric_without_noise_falls_back_to_threshold_only():
    # noise dict omits this metric → behave exactly as the threshold-only gate.
    baseline = {"ragas/faithfulness": 0.90}
    run = {"ragas/faithfulness": 0.85}
    result = check_regression(run, baseline, noise={"trajectory/goal_completion": 0.5})
    assert result.is_regression
    assert "ragas/faithfulness" in result.failed_metrics


def test_noise_does_not_rescue_a_drop_within_threshold():
    # Δ = -0.02 never breaches threshold -0.03; noise is irrelevant, still OK.
    baseline = {"ragas/faithfulness": 0.90}
    run = {"ragas/faithfulness": 0.88}
    result = check_regression(run, baseline, noise={"ragas/faithfulness": 0.0})
    assert not result.is_regression
    assert result.suppressed_by_noise == []


# --- per-category gating (Tier 1, fix 3) ---

def test_per_category_catches_slice_collapse_hidden_in_aggregate():
    # The headline story: multi_hop tool-selection collapses while single_hop
    # holds. An aggregate gate could miss it; the per-category gate cannot.
    baseline = {
        "single_hop": {"trajectory/tool_selection_correctness": 0.92},
        "multi_hop": {"trajectory/tool_selection_correctness": 0.91},
    }
    run = {
        "single_hop": {"trajectory/tool_selection_correctness": 0.93},
        "multi_hop": {"trajectory/tool_selection_correctness": 0.68},
    }
    result = check_regression_by_category(run, baseline)
    assert result.is_regression
    assert "multi_hop::trajectory/tool_selection_correctness" in result.failed_metrics
    assert "single_hop::trajectory/tool_selection_correctness" not in result.failed_metrics


def test_per_category_no_false_positive_when_all_hold():
    baseline = {"multi_hop": {"trajectory/tool_selection_correctness": 0.90}}
    run = {"multi_hop": {"trajectory/tool_selection_correctness": 0.91}}
    result = check_regression_by_category(run, baseline)
    assert not result.is_regression


def test_per_category_respects_noise_floor():
    baseline = {"multi_hop": {"ragas/faithfulness": 0.90}}
    run = {"multi_hop": {"ragas/faithfulness": 0.85}}  # Δ = -0.05
    result = check_regression_by_category(
        run, baseline, noise={"multi_hop::ragas/faithfulness": 0.04}, z=2.0
    )
    assert not result.is_regression
    assert "multi_hop::ragas/faithfulness" in result.suppressed_by_noise


def test_per_category_skips_categories_missing_from_baseline():
    baseline = {"single_hop": {"ragas/faithfulness": 0.90}}
    run = {
        "single_hop": {"ragas/faithfulness": 0.91},
        "adversarial": {"ragas/faithfulness": 0.10},  # no baseline → skipped
    }
    result = check_regression_by_category(run, baseline)
    assert not result.is_regression
    assert all("adversarial" not in m for m in result.deltas)


# --- assess_run: end-to-end verdict against a stored baseline (Tier 1, fix 2) ---

def test_assess_run_without_baseline_cannot_regress():
    verdict = assess_run({"ragas/faithfulness": 0.10}, {}, baseline=None)
    assert verdict["has_baseline"] is False
    assert verdict["is_regression"] is False


def test_assess_run_flags_aggregate_regression():
    baseline = {"metrics": {"ragas/faithfulness": 0.90}, "by_category": {}, "noise": {}}
    verdict = assess_run({"ragas/faithfulness": 0.80}, {}, baseline)
    assert verdict["has_baseline"] is True
    assert verdict["is_regression"] is True
    assert "ragas/faithfulness" in verdict["aggregate"]["failed_metrics"]


def test_assess_run_flags_category_regression_hidden_in_aggregate():
    baseline = {
        "metrics": {"trajectory/tool_selection_correctness": 0.90},
        "by_category": {
            "single_hop": {"trajectory/tool_selection_correctness": 0.92},
            "multi_hop": {"trajectory/tool_selection_correctness": 0.91},
        },
        "noise": {},
    }
    # Aggregate barely moves (-0.02, within threshold) but multi_hop collapses.
    run_metrics = {"trajectory/tool_selection_correctness": 0.88}
    run_by_cat = {
        "single_hop": {"trajectory/tool_selection_correctness": 0.93},
        "multi_hop": {"trajectory/tool_selection_correctness": 0.68},
    }
    verdict = assess_run(run_metrics, run_by_cat, baseline)
    assert verdict["aggregate"]["failed_metrics"] == []
    assert verdict["is_regression"] is True
    assert (
        "multi_hop::trajectory/tool_selection_correctness"
        in verdict["by_category"]["failed_metrics"]
    )


def test_assess_run_honors_noise_floor_from_baseline():
    baseline = {
        "metrics": {"ragas/faithfulness": 0.90},
        "by_category": {},
        "noise": {"ragas/faithfulness": 0.04},
    }
    verdict = assess_run({"ragas/faithfulness": 0.85}, {}, baseline)  # Δ=-0.05 within 2σ
    assert verdict["is_regression"] is False
    assert "ragas/faithfulness" in verdict["aggregate"]["suppressed_by_noise"]
