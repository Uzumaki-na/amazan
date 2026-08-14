"""Story 2.5 — MLflow registration (runbook step, AD-14 human-in-the-loop).

The train_gnn DVC stage is hermetic (no network); MLflow logging/registry lives
here because the MLflow server runs in the (often stopped) Minikube cluster.

Reads models/gnn-product-encoder/model.pt + metrics.json and:
  1. logs one run per category under experiment amazan-pipeline with the AC
     metrics (final + per-epoch loss, val recall@10, train minutes, peak VRAM)
     and hyperparameters;
  2. registers the aggregate checkpoint as amazan/gnn-product-encoder aliased
     "production" (the AD-11 registry contract the search API reads).

Runbook:
    minikube start --driver=docker --gpus nvidia
    kubectl -n amazan-infra port-forward svc/mlflow 5000:5000
    .venv-ml\\Scripts\\python.exe -u offline/stages/register_gnn.py

Serving wrapper for the registered model is Story 3.x (encoderport-graph
adapter); this entry pins the checkpoint + config contract only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mlflow
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
MODEL_PATH = DATA / "models" / "gnn-product-encoder" / "model.pt"
METRICS_PATH = DATA / "models" / "gnn-product-encoder" / "metrics.json"

EXPERIMENT = "amazan-pipeline"  # shared.yaml mlflow.experiment_name
REGISTRY_NAME = "amazan/gnn-product-encoder"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
PARAMS = ["input_dim", "hidden_dim", "out_dim", "n_layers", "batch_size", "epochs", "lr", "seed", "num_neighbors"]
RUNBOOK = (
    "cannot reach MLflow server — runbook:\n"
    "  minikube start --driver=docker --gpus nvidia\n"
    "  kubectl -n amazan-infra port-forward svc/mlflow 5000:5000\n"
    "then re-run this script."
)


class GNNCheckpoint(mlflow.pyfunc.PythonModel):
    """Checkpoint contract holder. predict() returns metadata, not embeddings —
    the serving wrapper is Story 3.x."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        self.data = torch.load(context.artifacts["model.pt"], map_location="cpu")

    def predict(self, context: mlflow.pyfunc.PythonModelContext, model_input):
        return {
            "model": REGISTRY_NAME,
            "config": self.data["config"],
            "categories": self.data["categories"],
        }


def main() -> int:
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        print(f"missing train_gnn outputs: {MODEL_PATH} or {METRICS_PATH} — run `dvc repro train_gnn` first")
        return 2

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    metrics = json.loads(METRICS_PATH.read_text())
    cfg = checkpoint["config"]

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    try:
        for cat in checkpoint["categories"]:
            m = metrics["per_category"][cat]
            with mlflow.start_run(run_name=f"gnn-{cat}"):
                mlflow.set_tag("category_id", cat)
                mlflow.set_tag("stage", "train_gnn")
                for p in PARAMS:
                    mlflow.log_param(p, cfg[p])
                mlflow.log_metric("final_loss", m["final_loss"])
                if m["val_recall_at_10"] is not None:
                    mlflow.log_metric("val_recall_at_10", m["val_recall_at_10"])
                mlflow.log_metric("train_minutes", m["train_minutes"])
                mlflow.log_metric("peak_vram_gb", m["peak_vram_gb"])
                for step, loss in enumerate(m["per_epoch_loss"]):
                    mlflow.log_metric("train_loss", loss, step=step)
            print(f"  run gnn-{cat}: loss={m['final_loss']:.4f} recall@10={m['val_recall_at_10']} "
                  f"vram={m['peak_vram_gb']}GB", flush=True)

        with mlflow.start_run(run_name="gnn-register") as run:
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=GNNCheckpoint(),
                artifacts={"model.pt": str(MODEL_PATH)},
            )
            model_uri = f"runs:/{run.info.run_id}/model"
    except Exception as e:  # server unreachable / auth / etc.
        print(f"{type(e).__name__}: {e}\n{RUNBOOK}")
        return 3

    mv = mlflow.register_model(model_uri=model_uri, name=REGISTRY_NAME)
    mlflow.models.set_alias(REGISTRY_NAME, "production", mv.version)
    print(f"\nregistered {REGISTRY_NAME} v{mv.version} aliased 'production'")
    print(f"SUMMARY: {len(checkpoint['categories'])} per-category runs + registry entry logged to {TRACKING_URI}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
