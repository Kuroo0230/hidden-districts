"""Export the MLflow run table (params + metrics of every pipeline stage) to reports/results/mlflow_runs.csv."""
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
import mlflow  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
runs = mlflow.search_runs(experiment_names=["hidden-districts"], order_by=["start_time DESC"])
runs = runs.drop_duplicates("tags.mlflow.runName")  # latest run per stage
keep = ["tags.mlflow.runName", "start_time"] + [c for c in runs.columns if c.startswith(("params.", "metrics."))]
runs[keep].to_csv(ROOT / "reports" / "results" / "mlflow_runs.csv", index=False)
print(runs[keep].T.to_string())
