import json
from pathlib import Path


def test_training_picks_best_model_and_saves_files(trained):
    summary = trained["summary"]
    assert summary["best_model"] in {"logistic_regression", "random_forest"}
    assert Path(trained["model_path"]).exists()
    for metrics in summary["results"].values():
        assert metrics["roc_auc"] > 0.7  # simulated patterns are learnable


def test_metrics_file_is_valid_json(trained):
    metrics_file = Path(trained["model_path"]).parent / "metrics.json"
    data = json.loads(metrics_file.read_text())
    assert "best_model" in data and "results" in data
