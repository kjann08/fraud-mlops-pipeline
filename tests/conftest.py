import pytest

from src.data import generate
from src.train import train


@pytest.fixture(scope="session")
def small_df():
    return generate(n_rows=3000, seed=1)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, small_df):
    out = tmp_path_factory.mktemp("artifacts")
    summary = train(
        small_df,
        model_path=str(out / "model.joblib"),
        metrics_path=str(out / "metrics.json"),
        experiment="ci-tests",
        tracking_uri=f"sqlite:///{out / 'mlflow.db'}",
    )
    return {"summary": summary, "model_path": str(out / "model.joblib")}
