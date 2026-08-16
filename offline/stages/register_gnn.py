"""Story 2.5 — MLflow registration (runbook step, AD-14 human-in-the-loop).

The train_gnn DVC stage is hermetic (no network); MLflow logging/registry lives
here because the MLflow server runs in the (often stopped) Minikube cluster.

Reads models/gnn-product-encoder/metrics.json (+ model.pt for the artifact) and:
  1. logs one run per category under experiment amazan-pipeline with the AC
     metrics (final + per-epoch loss, val recall@10, train minutes, peak VRAM)
     and hyperparameters (idempotent: re-runs reuse the same MLflow run instead
     of duplicating);
  2. registers the aggregate checkpoint as amazan-gnn-product-encoder aliased
    "production" (the AD-11 registry contract the search API reads).

Environment (loaded from core/config/.env):
  - MLFLOW_TRACKING_URI (default http://localhost:5000)
  - AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY  — MinIO root creds (minioadmin)
  - MLFLOW_S3_ENDPOINT_URL — OVERRIDDEN to http://localhost:9000 here because
    .env carries the in-cluster DNS name (minio.amazan-infra.svc...), which is
    NOT resolvable from the Windows host. This script is a host-side runbook
    step only (never runs inside k8s), so localhost is always correct.

Runbook:
    minikube start --driver=docker --gpus nvidia
    kubectl -n amazan-infra port-forward svc/mlflow 5000:5000
    kubectl -n amazan-infra port-forward svc/minio 9000:9000     # REQUIRED for artifact upload
    .venv-ml\\Scripts\\python.exe -u offline/stages/register_gnn.py

Serving wrapper for the registered model is Story 3.x (encoderport-graph
adapter); this entry pins the checkpoint + config contract only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

import mlflow
import torch
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / "core" / "config" / ".env"
SHARED_YAML = ROOT / "core" / "config" / "shared.yaml"

# Load .env FIRST so AWS_* / MLFLOW_* are in os.environ before we read them.
load_dotenv(ENV_PATH)

DATA = ROOT / "Data(amazan)"
MODEL_PATH = DATA / "models" / "gnn-product-encoder" / "model.pt"
METRICS_PATH = DATA / "models" / "gnn-product-encoder" / "metrics.json"


def _shared_yaml_value(key_path: str, default: str) -> str:
    """Read a dotted path from shared.yaml (mlflow.experiment_name, models.gnn)."""
    import yaml

    with open(SHARED_YAML) as f:
        cfg = yaml.safe_load(f)
    node: object = cfg
    for part in key_path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return str(node)


# AD-4 / AD-11: experiment + registry names sourced from shared.yaml, not hardcoded.
EXPERIMENT = _shared_yaml_value("mlflow.experiment_name", "amazan-pipeline")
REGISTRY_NAME = _shared_yaml_value("models.gnn", "amazan-gnn-product-encoder")

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
# [Bug #1] Override the in-cluster endpoint to the host-reachable port-forward.
# This script never runs inside k8s, so localhost:9000 is always correct here.
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")  # boto3 needs a region

# num_neighbors is a list; log as a string param (MLflow params must be simple).
PARAMS = ["input_dim", "hidden_dim", "out_dim", "n_layers", "batch_size", "epochs", "lr", "seed"]

RUNBOOK = (
    "cannot reach MLflow/MinIO — runbook:\n"
    "  minikube start --driver=docker --gpus nvidia\n"
    "  kubectl -n amazan-infra port-forward svc/mlflow 5000:5000\n"
    "  kubectl -n amazan-infra port-forward svc/minio 9000:9000   # REQUIRED for artifact upload\n"
    "  set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (minioadmin / minioadmin) if not in .env\n"
    "then re-run this script."
)


class GNNCheckpoint(mlflow.pyfunc.PythonModel):
    """Checkpoint contract holder. predict() returns a JSON-serializable metadata
    DataFrame (the Story 3.x serving wrapper replaces this with real inference)."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        # [Bug #6] The only thing we need from the artifact is the checkpoint;
        # categories/config are already in metrics.json and logged as params/tags.
        self.data = torch.load(context.artifacts["model.pt"], map_location="cpu")

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: "pd.DataFrame",
    ) -> "pd.DataFrame":
        # [Bug #5] Return a pandas DataFrame (pyfunc-serializable) instead of a
        # plain dict, so the serving contract is valid for Story 3.x.
        import pandas as pd

        return pd.DataFrame(
            [{
                "model": REGISTRY_NAME,
                "input_dim": self.data["config"]["input_dim"],
                "out_dim": self.data["config"]["out_dim"],
                "categories": ",".join(self.data["categories"]),
            }]
        )


def _find_existing_run(experiment_id: str, run_name: str) -> str | None:
    """Return the run_id of the most recent run with this run_name in the
    experiment, or None. [Bug #4 idempotency]."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs["run_id"].iloc[0] if len(runs) else None


def _log_category_run(experiment_id: str, cat: str, cfg: dict, m: dict) -> str | None:
    """Log (or reuse) one per-category run. Returns run_id or None on skip/logging-failure."""
    run_name = f"gnn-{cat}"
    existing = _find_existing_run(experiment_id, run_name)
    if existing is not None:
        print(f"  run {run_name}: already logged (run_id={existing}), skipping")
        return existing
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as run:
        mlflow.set_tag("category_id", cat)
        mlflow.set_tag("stage", "train_gnn")
        for p in PARAMS:
            mlflow.log_param(p, cfg[p])
        # [Bug #9] num_neighbors is a list — log as a string (stable, searchable).
        mlflow.log_param("num_neighbors", json.dumps(cfg["num_neighbors"]))
        mlflow.log_metric("final_loss", m["final_loss"])
        if m["val_recall_at_10"] is not None:
            mlflow.log_metric("val_recall_at_10", m["val_recall_at_10"])
        mlflow.log_metric("train_minutes", m["train_minutes"])
        mlflow.log_metric("peak_vram_gb", m["peak_vram_gb"])
        for step, loss in enumerate(m["per_epoch_loss"]):
            mlflow.log_metric("train_loss", loss, step=step)
        print(
            f"  run {run_name}: loss={m['final_loss']:.4f} "
            f"recall@10={m['val_recall_at_10']} vram={m['peak_vram_gb']}GB",
            flush=True,
        )
        return run.info.run_id


def main() -> int:
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        print(
            f"missing train_gnn outputs: {MODEL_PATH} or {METRICS_PATH} "
            "— run `dvc repro train_gnn` first"
        )
        return 2

    # [Bug #6] Read config + categories from metrics.json (no torch.load for metadata).
    metrics = json.loads(METRICS_PATH.read_text())
    cfg = metrics["config"]
    categories = list(metrics["per_category"].keys())

    mlflow.set_tracking_uri(TRACKING_URI)
    exp = mlflow.set_experiment(EXPERIMENT)
    try:
        logged = 0
        for cat in categories:
            if _log_category_run(exp.experiment_id, cat, cfg, metrics["per_category"][cat]):
                logged += 1

        with mlflow.start_run(experiment_id=exp.experiment_id, run_name="gnn-register") as run:
            mlflow.set_tag("stage", "register")
            # [Bug #7] use name= (artifact_path is deprecated in MLflow 3.x).
            # MLflow requires a PythonModel INSTANCE (passing the class triggers
            # the "callable object" path which demands a 1-arg __init__). The
            # CloudPickle advisory is unavoidable for python_model= pyfunc
            # logging — it fires for any Python object; accepted as MLflow design.
            mlflow.pyfunc.log_model(
                name="model",
                python_model=GNNCheckpoint(),
                artifacts={"model.pt": str(MODEL_PATH)},
            )
            model_uri = f"runs:/{run.info.run_id}/model"

        # [Bug #3] registration + aliasing are S3/server calls — keep inside try.
        mv = mlflow.register_model(model_uri=model_uri, name=REGISTRY_NAME)
        MlflowClient().set_registered_model_alias(REGISTRY_NAME, "production", mv.version)
    except Exception as e:  # server unreachable / auth / S3 creds / etc.
        print(f"{type(e).__name__}: {e}\n{RUNBOOK}")
        return 3

    print(f"\nregistered {REGISTRY_NAME} v{mv.version} aliased 'production'")
    print(f"SUMMARY: {logged} per-category runs + registry entry logged to {TRACKING_URI}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
