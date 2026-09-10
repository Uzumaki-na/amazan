"""Story 2.4 — Text embeddings (BGE-M3, dense 1024-d fp16).

Reads enriched.parquet and writes embeddings/text.parquet: one row per corpus
product with `asin` + `embedding` (raw fp16 bytes of the 1024-d dense vector).

Input reality (2026-08-01):
- The AC asks for "title + description", but the corpus has NO description
  column (raw metadata.parquet has 11 cols; title is the only free-text field).
  Description exists only in the McAuley meta files, which cover 28.6% of the
  corpus and were deleted after 2.1 (AD-12). Embedding is therefore TITLE-ONLY
  across the full 1.36M — uniform, complete, honest. Logged, not papered over.
- `imgUrl`/`title` are 100% present; 0 nulls.

Storage choice: `embedding` is a Binary column of L2-normalized fp16 dense
vectors (2 bytes/dim = 2 KB/row vs 4 KB for fp32). schema.json records
dims=1024, dtype=fp16, normalized=true so downstream (2.6 index build) decodes
unambiguously.

Runs from `dvc repro` (stage embed_text). Deps are DVC-tracked; model weights
download once to the HF cache on first run (needs network).
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
FEATURES = DATA / "features" / "enriched.parquet"
OUT_DIR = DATA / "embeddings"

MODEL_NAME = "BAAI/bge-m3"
DIMS = 1024
BATCH_SIZE = 32  # 6GB VRAM: model fp16 ~1.1GB, batch 32 at len<=256 fits
MAX_LEN = 256  # titles are short; long-context support is irrelevant here


def load_titles() -> pl.DataFrame:
    """asin + title for the full corpus (0 nulls on both)."""
    df = pl.read_parquet(FEATURES, columns=["asin", "title"])
    n = df.height
    nulls = df["title"].null_count()
    print(f"  {n:,} products, {nulls} null titles (must be 0)")
    return df


def main() -> None:
    df = load_titles()
    titles = df["title"].to_list()

    from FlagEmbedding import BGEM3FlagModel  # deferred: heavy import

    print(f"loading {MODEL_NAME} on cuda...", flush=True)
    model = BGEM3FlagModel(MODEL_NAME, use_fp16=True, device="cuda")

    # Dense-only pass (no sparse / colbert outputs — Qdrant indexes dense only).
    out = model.encode(
        titles,
        batch_size=BATCH_SIZE,
        max_length=MAX_LEN,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    dense = out["dense_vecs"]  # (N, 1024) fp16, already L2-normalized by FlagEmbedding

    if dense.shape != (df.height, DIMS):
        raise RuntimeError(f"unexpected dense shape {dense.shape}, expected ({df.height}, {DIMS})")
    if dense.dtype != np.float16:
        raise RuntimeError(f"expected fp16 dense vectors, got {dense.dtype}")

    # FlagEmbedding returns L2-normalized fp16 directly. Verify rather than re-normalize
    # (manual re-norm in fp16 arithmetic is precision-lossy, see slice test 2026-08-01).
    norms = np.linalg.norm(dense.astype(np.float32), axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise RuntimeError(
            f"dense vectors not normalized: norm range {norms.min():.4f}-{norms.max():.4f}"
        )

    result = df.select(["asin"]).with_columns(
        pl.Series("embedding", [v.tobytes() for v in dense], dtype=pl.Binary)
    )

    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "text.parquet"
    result.write_parquet(out_path)
    (OUT_DIR / "text.schema.json").write_text(
        json.dumps(
            {
                "file": "text.parquet",
                "model": MODEL_NAME,
                "dims": DIMS,
                "dtype": "fp16",
                "normalized": True,
                "input": "title-only (corpus has no description column)",
                "rows": df.height,
            },
            indent=2,
        )
    )

    print(f"text embeddings written: {out_path} ({result.height:,} rows x {DIMS}-d fp16)")
    print(f"SUMMARY: {result.height:,} products embedded, dense {DIMS}-d fp16, normalized")


if __name__ == "__main__":
    main()
