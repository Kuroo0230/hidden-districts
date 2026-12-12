"""Small helpers: figures, JSON results, bootstrap CIs and MLflow tracking."""
from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import FIG, RES, ROOT  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)
PALETTE = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#b56576"]


def savefig(fig, name: str) -> str:
    path = FIG / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _to_py(o):
    if isinstance(o, dict):
        return {str(k): _to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return _to_py(o.tolist())
    return o


def save_json(obj, name: str) -> str:
    path = RES / f"{name}.json"
    path.write_text(json.dumps(_to_py(obj), indent=2))
    return str(path)


def mean_std(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "runs": v.tolist()}


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """Percentile bootstrap over unit indices 0..n-1. `stat` receives an index array."""
    rng = np.random.default_rng(seed)
    point = float(stat(np.arange(n)))
    boots = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)], dtype=float)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"point": point, "ci_low": float(lo), "ci_high": float(hi), "n_boot": int(len(boots))}


@contextmanager
def mlflow_run(stage: str, params: dict | None = None):
    """Log a pipeline stage to a local MLflow file store (./mlruns). Yields a log(metrics) fn."""
    try:
        import os

        import mlflow

        # local file store keeps the repo self-contained (no tracking server needed)
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("DO_NOT_TRACK", "true")
        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        mlflow.set_experiment("hidden-districts")
        with mlflow.start_run(run_name=stage):
            if params:
                mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

            def log(metrics: dict, artifacts: list[str] | None = None):
                flat = {k: float(v) for k, v in metrics.items() if np.isscalar(v) and np.isfinite(v)}
                mlflow.log_metrics(flat)
                for a in artifacts or []:
                    mlflow.log_artifact(a)

            yield log
    except ImportError:
        def log(metrics, artifacts=None):
            return None

        yield log
