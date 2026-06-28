from regression.baseline import load_baseline, save_baseline


def test_load_baseline_missing_returns_none(tmp_path):
    assert load_baseline(tmp_path / "absent.json") is None


def test_save_then_load_roundtrip(tmp_path):
    path = tmp_path / "baseline.json"
    save_baseline(
        path,
        metrics={"ragas/faithfulness": 0.90},
        by_category={"multi_hop": {"ragas/faithfulness": 0.80}},
        noise={"ragas/faithfulness": 0.02},
    )
    loaded = load_baseline(path)
    assert loaded["metrics"]["ragas/faithfulness"] == 0.90
    assert loaded["by_category"]["multi_hop"]["ragas/faithfulness"] == 0.80
    assert loaded["noise"]["ragas/faithfulness"] == 0.02


def test_save_defaults_empty_sections(tmp_path):
    path = tmp_path / "baseline.json"
    save_baseline(path, metrics={"ragas/faithfulness": 0.9})
    loaded = load_baseline(path)
    assert loaded["by_category"] == {}
    assert loaded["noise"] == {}
