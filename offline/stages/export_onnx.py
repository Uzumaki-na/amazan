"""Story DW-2 — ONNX export + int8 dynamic quantization for serving encoders.

Exports serving models to ONNX, quantizes them to int8 (dynamic, weight-only
— the right recipe for x86 CPU inference), and runs parity checks against
the PyTorch originals so silent math drift cannot ship:

  1. reranker   AutoModelForSequenceClassification (bge-reranker-v2-m3)
                inputs: input_ids, attention_mask (dynamic batch + seq)
                output: logits (N,) — higher = more relevant
  2. bge-m3     XLMRobertaModel wrapped as dense encoder:
                L2-normalize(last_hidden_state[:, 0])  (CLS pooling — the
                exact math BGEM3FlagModel applies for return_dense=True)
                inputs: input_ids, attention_mask; output: (N, 1024)
  3. clip       open_clip ViT-B-16 dfn2b visual tower (force_quick_gelu,
                matching Story 3.4) wrapped as encode_image(normalize=True)
                inputs: pixel_values (N, 3, 224, 224); output: (N, 512)
                OPT-IN (--models clip): its only serving role is fresh
                image-query ingestion (POST /search with image bytes);
                similar?axis=visual reads stored anchor vectors and never
                touches CLIP.

The GNN is intentionally ABSENT: graph vectors are precomputed offline
(embed_graph stage) and served from the index — no model runs at query time
on that axis.

Default set = the two models on every search's hot path: reranker + bge-m3.

Artifacts land in Data(amazan)/models/onnx/ (fp32 + int8 per model). Serving
adapters pick int8 up via SharedConfig.serving_backend == "onnx".

Parity thresholds: text cosine >= 0.999, image cosine >= 0.995, reranker
score correlation >= 0.99 (Pearson) on probe inputs. Failures exit non-zero —
an export that changes the math must never reach serving.

Runbook (ML venv, repo root):
    .venv-ml/Scripts/python.exe -u offline/stages/export_onnx.py
    # with CLIP:  ... --models reranker bge-m3 clip
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = ROOT / "Data(amazan)" / "models" / "onnx"

TEXT_MAX_LENGTH = 512  # mirrors core/adapters/encoders.py

OPSET = 17


# ── wrappers (export graph == serving math) ────────────────────────────


class DenseTextEncoder(nn.Module):
    """XLMRobertaModel -> L2-normalized CLS vector (BGEM3FlagModel dense math)."""

    def __init__(self, hf_model) -> None:
        super().__init__()
        self.model = hf_model

    def forward(self, input_ids, attention_mask):  # type: ignore[override]
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        return nn.functional.normalize(cls, p=2, dim=1)


class ClipImageEncoder(nn.Module):
    """open_clip visual tower -> L2-normalized embedding (encode_image semantics)."""

    def __init__(self, clip_model) -> None:
        super().__init__()
        self.clip = clip_model

    def forward(self, pixel_values):  # type: ignore[override]
        return self.clip.encode_image(pixel_values, normalize=True)


def _cfg() -> dict:
    import yaml

    with open(ROOT / "core" / "config" / "shared.yaml") as f:
        return yaml.safe_load(f)


def _export(model, export_args, path: Path, names_in: list[str], name_out: str, dyn: dict) -> None:
    # dynamo=False: the new torchlib/dynamo exporter emits graphs that
    # onnxruntime.quantization's shape inference rejects; the classic
    # TorchScript-exported opset graph quantizes cleanly with int8 dynamic.
    torch.onnx.export(
        model,
        export_args,
        str(path),
        input_names=names_in,
        output_names=[name_out],
        dynamic_axes=dyn,
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )


def export_reranker(name: str, out_dir: Path) -> dict:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from core.adapters.model_files import local_transformers_model
    from core.config import SharedConfig
    from core.config.stage_models import verify_reranker

    directory = Path(local_transformers_model(SharedConfig.create().serving_model_dir, name))
    verify_reranker(directory, name)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True
    ).eval()
    probe = tok(
        [
            "wireless earbuds",
            "coffee grinder",
            "winter gloves",
            "wireless earbuds",
            "coffee grinder",
            "winter gloves",
            "red hat",
            "camera lens",
        ],
        [
            "Bluetooth headphones",
            "espresso mill",
            "Thermal winter gloves",
            "espresso mill",
            "Office chair",
            "Swimming goggles",
            "Red baseball hat",
            "Telephoto camera lens",
        ],
        padding=True,
        truncation=True,
        max_length=TEXT_MAX_LENGTH,
        return_tensors="pt",
    )
    _export(
        model,
        (probe["input_ids"], probe["attention_mask"]),
        out_dir / "reranker.onnx",
        ["input_ids", "attention_mask"],
        "logits",
        {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
    )
    return {"tokenizer": tok, "model": model, "probe": probe}


def export_bge_m3(name: str, out_dir: Path) -> dict:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    wrapped = DenseTextEncoder(AutoModel.from_pretrained(name).eval()).eval()
    probe = tok(
        ["stainless steel water bottle", "leather wallet"],
        padding=True,
        truncation=True,
        max_length=TEXT_MAX_LENGTH,
        return_tensors="pt",
    )
    _export(
        wrapped,
        (probe["input_ids"], probe["attention_mask"]),
        out_dir / "bge-m3-text.onnx",
        ["input_ids", "attention_mask"],
        "dense_vecs",
        {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "dense_vecs": {0: "batch"},
        },
    )
    return {"tokenizer": tok, "model": wrapped, "probe": probe}


def export_clip(arch: str, pretrained: str, out_dir: Path) -> dict:
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        arch, pretrained=pretrained, device="cpu", force_quick_gelu=True
    )
    wrapped = ClipImageEncoder(model.eval()).eval()
    probe = torch.randn(2, 3, 224, 224)
    _export(
        wrapped,
        (probe,),
        out_dir / "clip-image.onnx",
        ["pixel_values"],
        "image_vecs",
        {"pixel_values": {0: "batch"}, "image_vecs": {0: "batch"}},
    )
    return {"transform": preprocess, "model": wrapped, "probe": probe}


EXPORTERS = {
    "reranker": lambda cfg, d: export_reranker(cfg["models"]["reranker"], d),
    "bge-m3": lambda cfg, d: export_bge_m3(cfg["models"]["text_encoder"], d),
    "clip": lambda cfg, d: export_clip(
        cfg["models"]["image_encoder"], cfg["models"]["image_pretrained"], d
    ),
}

ARTIFACT_STEM = {"reranker": "reranker", "bge-m3": "bge-m3-text", "clip": "clip-image"}


def _ort_session(path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _quantize(stem: str, out_dir: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src, dst = out_dir / f"{stem}.onnx", out_dir / f"{stem}-int8.onnx"
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
    return dst


def _on_disk(p: Path) -> float:
    """Model bytes including the external-data sidecar large exports use."""
    data = p.with_name(p.name + ".data")
    return p.stat().st_size + (data.stat().st_size if data.exists() else 0)


def _min_cos(ref: np.ndarray, got: np.ndarray) -> float:
    return float(np.sum(ref * got, axis=1).min())


def check_parity(kind: str, bundle: dict, fp32: Path, int8_sess) -> tuple[bool, dict]:
    report: dict = {}
    probe = bundle["probe"]
    with torch.no_grad():
        if kind == "reranker":
            ref = bundle["model"](**probe).logits.view(-1).numpy()
        elif kind == "bge-m3":
            ref = bundle["model"](
                input_ids=probe["input_ids"], attention_mask=probe["attention_mask"]
            ).numpy()
        else:
            ref = bundle["model"](probe).numpy()

    feed = (
        {
            "input_ids": probe["input_ids"].numpy(),
            "attention_mask": probe["attention_mask"].numpy(),
        }
        if kind != "clip"
        else {"pixel_values": probe.numpy()}
    )
    out8 = int8_sess.run(None, feed)[0]

    if kind == "reranker":
        rho = float(np.corrcoef(ref.reshape(-1), out8.reshape(-1))[0, 1])
        report["pearson_int8_vs_torch"] = round(rho, 6)
        return rho >= 0.99, report

    fp32_sess = _ort_session(fp32)
    cos32 = _min_cos(ref, fp32_sess.run(None, feed)[0])
    cos8 = _min_cos(ref, out8)
    report["min_cos_fp32"], report["min_cos_int8"] = round(cos32, 6), round(cos8, 6)
    floor = 0.995 if kind == "clip" else 0.999
    return cos32 >= floor and cos8 >= floor, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Export + int8-quantize serving encoders (DW-2)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["reranker", "bge-m3"],
        choices=list(EXPORTERS),
        help="clip is opt-in: image-query ingestion only (see module docstring)",
    )
    parser.add_argument("--skip-parity", action="store_true", help="export only (not recommended)")
    args = parser.parse_args()

    cfg = _cfg()
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0

    def _mb(p: Path) -> float:
        return _on_disk(p) / 1e6

    for kind in args.models:
        stem = ARTIFACT_STEM[kind]
        fp32_path = ONNX_DIR / f"{stem}.onnx"
        int8_path = ONNX_DIR / f"{stem}-int8.onnx"

        print(f"\n== [{kind}] exporting fp32 -> {fp32_path.name}")
        t0 = time.time()
        bundle = EXPORTERS[kind](cfg, ONNX_DIR)
        print(f"   exported in {time.time() - t0:.1f}s")

        print(f"   quantizing int8 -> {int8_path.name}")
        t0 = time.time()
        _quantize(stem, ONNX_DIR)
        print(
            f"   quantized in {time.time() - t0:.1f}s "
            f"(fp32 {_mb(fp32_path):.0f}MB -> int8 {_mb(int8_path):.0f}MB)"
        )

        if args.skip_parity:
            continue

        print("   parity check vs torch fp32...")
        ok, report = check_parity(kind, bundle, fp32_path, _ort_session(int8_path))
        print(f"   {'PASS' if ok else 'FAIL'} {report}")
        failures += 0 if ok else 1

    print(f"\nSUMMARY: {len(args.models)} exported, {failures} parity failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
