# Fraud Detection MLOps Pipeline

A small, end to end MLOps project: validated data, tracked experiments, a tested scoring API, a Docker image and a CI pipeline on GitHub Actions.

> **Data note:** the transactions are **simulated** (see `src/data.py`). Fraud patterns are written in as assumptions: night hours, new devices, bursts of transactions, long distance from home and risky merchants. Scores show that the pipeline works. They are not real world performance.

## What it does

```
generate data -> data quality checks -> train 2 models (MLflow tracking) -> save best model -> FastAPI /predict -> Docker -> CI
```

| Step | Tool | File |
|---|---|---|
| Data generation | NumPy, Pandas | `src/data.py`, `src/generate_data.py` |
| Data quality gate | Pandas checks, fails the run on bad data | `validate()` in `src/data.py` |
| Training and model choice | Scikit-Learn (logistic regression, random forest), best by PR AUC | `src/train.py` |
| Experiment tracking | MLflow with a SQLite backend (`mlflow.db`) | `src/train.py` |
| Reproducible pipeline | DVC stages (`generate`, `train`) | `dvc.yaml` |
| Serving | FastAPI with Pydantic input validation | `app/main.py` |
| Tests | pytest: data quality, training, API | `tests/` |
| Container | Docker | `Dockerfile` |
| CI | GitHub Actions: tests, smoke training, Docker build and health check | `.github/workflows/ci.yml` |

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                    # run tests
python -m src.train                    # train, log to MLflow, save models/model.joblib
mlflow ui --backend-store-uri sqlite:///mlflow.db    # compare runs at http://localhost:5000
uvicorn app.main:app --reload          # API docs at http://localhost:8000/docs
```

Or run the whole pipeline with DVC: `dvc repro`.

Example request:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"amount":25000,"hour":2,"is_new_device":1,"txn_last_hour":4,"distance_from_home_km":120,"merchant_risk":0.8}'
```

## Data quality checks

`validate()` runs before every training run and stops the pipeline if: a column is missing, any value is null, `amount` is not positive, `hour` is outside 0 to 23, flags are not 0 or 1, counts or distances are negative, `merchant_risk` is outside 0 to 1, or the target has only one class.

## Docker

```bash
docker build -t fraud-mlops-pipeline .
docker run -p 8000:8000 fraud-mlops-pipeline
```

The image trains the model while it builds, so the container is self contained.

## CI

On every push and pull request, GitHub Actions installs dependencies, runs the tests, does a smoke training run and uploads `metrics.json`. A second job builds the Docker image, starts the container and calls `/health`.

## Limitations

- Simulated data only. Real fraud data is not public.
- The decision threshold is fixed at 0.5. A real system would choose it from the cost of missed fraud against review cost.
- Model deployment to a cloud service is out of scope.

Related project: [fraud-risk-analytics](https://github.com/kjann08/fraud-risk-analytics), which analyses real RBI fraud data.
