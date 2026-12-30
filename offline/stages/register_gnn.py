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
    """Read a dotted path from shared.yaml (mlflow.experiment_name, mlflow.registry.gnn)."""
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
REGISTRY_NAME = _shared_yaml_value("mlflow.registry.gnn", "amazan-gnn-product-encoder")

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
            [
                {
                    "model": REGISTRY_NAME,
                    "input_dim": self.data["config"]["input_dim"],
                    "out_dim": self.data["config"]["out_dim"],
                    "categories": ",".join(self.data["categories"]),
                }
            ]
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

        # aggregate metrics across all 19 categories — the single source of
        # truth for "how good is this encoder", surfaced in the registry UI.
        per_cat = list(metrics["per_category"].values())
        mean_recall = sum(c["val_recall_at_10"] or 0.0 for c in per_cat) / len(per_cat)
        total_test_edges = sum(c.get("validation_edges", c.get("test_edges", 0)) for c in per_cat)
        weighted_recall = sum(
            (c["val_recall_at_10"] or 0.0) * c.get("validation_edges", c.get("test_edges", 0))
            for c in per_cat
        ) / max(total_test_edges, 1)
        eligible = [
            c["val_recall_at_10"]
            for c in per_cat
            if c.get("validation_edges", c.get("test_edges", 0)) >= 50
            and c["val_recall_at_10"] is not None
        ]
        mean_recall_min50 = sum(eligible) / len(eligible) if eligible else 0.0
        mean_loss = sum(c["final_loss"] for c in per_cat) / len(per_cat)
        total_nodes = sum(c["nodes"] for c in per_cat)
        peak_vram = max(c["peak_vram_gb"] for c in per_cat)
        description_lines = [
            f"Homogeneous GraphSAGE product encoder ({len(categories)} categories).",
            f"Node features: {cfg['features']} ({cfg['input_dim']}-d BGE-M3 text).",
            f"Objective: {cfg['objective']} | output: {cfg['out_dim']}-d fp16.",
            f"Trained {cfg['epochs']} epochs/lr={cfg['lr']}/seed={cfg['seed']} | "
            f"neighbors={cfg['num_neighbors']} | layers={cfg['n_layers']} "
            f"hidden={cfg['hidden_dim']}.",
            f"Edge-weighted recall@{cfg['recall_k']}={weighted_recall:.4f} "
            f"(filtered >=50 evaluation edges: {mean_recall_min50:.4f}, "
            f"unweighted all {len(per_cat)} cats: {mean_recall:.4f}) | mean loss={mean_loss:.4f}.",
            f"{total_nodes:,} products covered in {metrics['total_minutes']} min "
            f"total / peak VRAM {peak_vram}GB.",
            "Per-category recall@10: "
            + ", ".join(
                f"{c}={round(m['val_recall_at_10'] or 0.0, 4)}" for c, m in zip(categories, per_cat)
            ),
        ]
        run_desc = "\n".join(description_lines)

        with mlflow.start_run(experiment_id=exp.experiment_id, run_name="gnn-register") as run:
            mlflow.set_tag("stage", "register")
            mlflow.set_tag("model_type", "GraphSAGE")
            mlflow.set_tag("num_categories", str(len(categories)))
            mlflow.set_tag("node_features", cfg["features"])
            # config params (these *do* show up in the run panel)
            mlflow.log_param("input_dim", cfg["input_dim"])
            mlflow.log_param("out_dim", cfg["out_dim"])
            mlflow.log_param("hidden_dim", cfg["hidden_dim"])
            mlflow.log_param("n_layers", cfg["n_layers"])
            mlflow.log_param("epochs", cfg["epochs"])
            mlflow.log_param("lr", cfg["lr"])
            mlflow.log_param("num_neighbors", json.dumps(cfg["num_neighbors"]))
            # aggregate metrics — what the registry-version table surfaces
            mlflow.log_metric("edge_weighted_recall_at_10", weighted_recall)
            mlflow.log_metric("mean_recall_at_10_min50", mean_recall_min50)
            mlflow.log_metric("mean_recall_at_10", mean_recall)
            mlflow.log_metric("mean_loss", mean_loss)
            mlflow.log_metric("total_products", total_nodes)
            mlflow.log_metric("total_minutes", metrics["total_minutes"])
            mlflow.log_metric("peak_vram_gb", peak_vram)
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
        client = MlflowClient()
        # enrich the registered-model + version so the registry UI carries real
        # info (AD-11 contract); metrics live on the backing run (above).
        client.update_registered_model(REGISTRY_NAME, description=run_desc)
        client.update_model_version(
            REGISTRY_NAME,
            mv.version,
            description=f"v{mv.version} — GraphSAGE product encoder, "
            f"edge-weighted recall@10={weighted_recall:.4f} "
            f"(>=50 edges mean={mean_recall_min50:.4f}), 19 cats, "
            f"{total_nodes:,} products (production alias).",
        )
        client.set_registered_model_tag(REGISTRY_NAME, "model_type", "GraphSAGE")
        client.set_registered_model_tag(REGISTRY_NAME, "encoder", cfg["features"])
        client.set_model_version_tag(REGISTRY_NAME, mv.version, "production", "true")
        client.set_registered_model_alias(REGISTRY_NAME, "production", mv.version)
    except Exception as e:  # server unreachable / auth / S3 creds / etc.
        print(f"{type(e).__name__}: {e}\n{RUNBOOK}")
        return 3

    print(f"\nregistered {REGISTRY_NAME} v{mv.version} aliased 'production'")
    print(f"SUMMARY: {logged} per-category runs + registry entry logged to {TRACKING_URI}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
