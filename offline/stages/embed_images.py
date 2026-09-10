"""Story 2.4 — Image embeddings (OpenCLIP ViT-B/16 dfn2b, dense 512-d fp16).

Reads enriched.parquet, HEAD-probes every imgUrl (10s timeout), then streams each
reachable image GET → decode → embed on GPU → discard bytes (AD-12/NFR-D1: no loose
image files ever touch disk). Writes embeddings/image.parquet (asin + 512-d fp16
binary vector, null embedding for dead URLs).

Reality (2026-08-02):
- imgUrl is 100% present, all `https://m.media-amazon.com/images/I/{id}._AC_UL320_.jpg`
  320px thumbnails (~5-30 KB each).
- Network is the bottleneck, not the GPU (6GB VRAM). Home link is the real ceiling.
- REUSE, not raw concurrency: the first attempts opened a fresh DNS + TLS connection
  per URL (urllib, no keep-alive). At 300-600 concurrent workers the local DNS
  resolver (10.173.149.167) started failing en masse (`gaierror 11001`), flooding the
  dead log with ~248k false deaths of reachable images. Fix: one urllib3.PoolManager
  with keep-alive — DNS resolves once per connection (~200 lookups, not 1.36M) and
  TLS handshakes amortize the same way. Retries (connect/read/5xx) with backoff soak
  up transient errors instead of marking URLs dead.
- A HEAD probe precedes every GET so unreachable URLs are logged (ASIN + status) and
  never waste a GET round-trip. Failures mid-stream are logged the same way.
- `dead_images.log` records every ASIN that failed probe or decode, with status/reason.

Storage: `embedding` is a Binary column of L2-normalized fp16 bytes (1024 B/row).
schema.json records dims=512, dtype=fp16, normalized=true for downstream (2.6 index).

Runs from `dvc repro` (stage embed_images). Model weights download once on first run.
"""

import io
import json
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import PIL.Image as Image
import polars as pl
import urllib3

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
FEATURES = DATA / "features" / "enriched.parquet"
OUT_DIR = DATA / "embeddings"

MODEL_NAME = "ViT-B-16"
PRETRAINED = "dfn2b"
DIMS = 512
HEAD_TIMEOUT = 10.0  # AC: HEAD probe timeout 10s
GET_TIMEOUT = 20.0
POOL_CONNECTIONS = 200  # keep-alive conns; DNS resolves once per conn, not per URL
PROBE_WORKERS = 200
DOWNLOAD_WORKERS = 200
GPU_BATCH = 128  # 6GB VRAM: ViT-B/16 fp16 ~0.2GB, batch 128 still fits comfortably
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    " (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

DEAD_LOG = OUT_DIR / "dead_images.log"

# Shared keep-alive pool: connection reuse collapses 1.36M DNS+TLS setups down to
# ~pool-size, which is what keeps the local resolver (and the CDN) from failing
# under load. Retry transient errors (connect/read/5xx) with backoff instead of
# writing the URL off as dead.
http = urllib3.PoolManager(
    maxsize=POOL_CONNECTIONS,
    block=True,
    retries=urllib3.Retry(
        total=4,
        connect=4,
        read=2,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        raise_on_status=False,
    ),
    timeout=urllib3.Timeout(connect=HEAD_TIMEOUT, read=HEAD_TIMEOUT),
)


def _head(url: str) -> tuple[str, int | None, str | None]:
    """HEAD probe. Returns (url, status_or_None, err_reason_or_None)."""
    try:
        resp = http.request("HEAD", url, headers={"User-Agent": UA}, preload_content=False)
        status = resp.status
        resp.release_conn()
        return url, status, None
    except urllib3.exceptions.HTTPError as e:
        return url, None, repr(e)


def probe_all(df: pl.DataFrame) -> tuple[pl.DataFrame, list[tuple[str, str]]]:
    """HEAD-probe every imgUrl in parallel. Returns (live_df, dead_log_entries)."""
    asins = df["asin"].to_list()
    urls = df["imgUrl"].to_list()
    live, dead = [], []
    with ThreadPoolExecutor(max_workers=PROBE_WORKERS) as pool:
        futs = {pool.submit(_head, u): (a, u) for a, u in zip(asins, urls)}
        for fut in as_completed(futs):
            a, u = futs[fut]
            url, status, err = fut.result()
            if status is not None and 200 <= status < 300:
                live.append((a, u))
            else:
                reason = f"HTTP {status}" if status is not None else err
                dead.append((a, reason))
                print(f"  dead {reason}: {a} {u}", flush=True)
    live_df = pl.DataFrame({"asin": [a for a, _ in live], "imgUrl": [u for _, u in live]})
    return live_df, dead


def _fetch_decode(url: str) -> Image.Image | None:
    """GET stream → decode to RGB PIL image. Returns PIL Image, or None on failure."""
    try:
        resp = http.request("GET", url, headers={"User-Agent": UA}, preload_content=True)
        data = resp.data
        resp.release_conn()
    except Exception:  # noqa: BLE001 — retries already soaked up transient errors
        return None
    try:
        from PIL import ImageFile

        ImageFile.MAX_IMAGE_PIXELS = None  # thumbnail; don't bomb on decode bombs
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:  # noqa: BLE001 — corrupt/truncated image
        return None


def _encode_batch(model, transform, batch: list[Image.Image]) -> np.ndarray:
    """Encode a list of RGB PIL images → (len, 512) fp16 L2-normalized."""
    import torch

    tensors = [transform(im) for im in batch]  # open_clip transform takes PIL Image
    x = torch.stack(tensors).to("cuda", non_blocking=True).half()
    with torch.no_grad():
        feats = model.encode_image(x, normalize=True)  # (B, 512) fp16
    return feats.cpu().numpy()


def main() -> None:
    import open_clip

    df = pl.read_parquet(FEATURES, columns=["asin", "imgUrl"])
    n = df.height
    nulls = df["imgUrl"].null_count()
    print(f"  {n:,} products, {nulls} null imgUrl (must be 0)")
    if n == 0:
        raise RuntimeError("empty input")

    print(
        f"probing {n:,} URLs (HEAD, {HEAD_TIMEOUT}s timeout, {PROBE_WORKERS} workers)...",
        flush=True,
    )
    t0 = time.time()
    live_df, dead = probe_all(df)
    dt = time.time() - t0
    print(
        f"  probe: {live_df.height:,} live, {len(dead):,} dead in {dt:.0f}s "
        f"({n / max(dt, 1e-9):.0f} req/s)"
    )

    print(f"loading {MODEL_NAME} ({PRETRAINED}) on cuda...", flush=True)
    # dfn2b pretrained config uses QuickGELU (True); open_clip's default (False)
    # would load wrong activations. force_quick_gelu matches the pretrained cfg.
    model, _, transform = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device="cuda", force_quick_gelu=True
    )
    model = model.half().eval()
    print(f"  model fp16: {sum(p.numel() for p in model.parameters()):,} params")

    # Producer-consumer: download workers → bounded queue → GPU batcher thread.
    out_dir = OUT_DIR
    out_dir.mkdir(exist_ok=True)
    out_q: queue.Queue[tuple[str, Image.Image | None]] = queue.Queue(maxsize=DOWNLOAD_WORKERS * 2)
    stop = threading.Event()
    emb: dict[str, np.ndarray] = {}
    fail_later: list[tuple[str, str]] = []

    def worker():
        while not stop.is_set():
            try:
                a, u = live_queue.get_nowait()
            except queue.Empty:
                return
            arr = _fetch_decode(u)
            out_q.put((a, arr))
            live_queue.task_done()

    def drain_gpu():
        buf: list[tuple[str, Image.Image]] = []
        while True:
            try:
                item = out_q.get(timeout=0.5)
            except queue.Empty:
                if stop.is_set() and out_q.empty():
                    break
                continue
            a, arr = item
            if arr is None:
                fail_later.append((a, "download/decode failed"))
                continue
            buf.append((a, arr))
            if len(buf) >= GPU_BATCH:
                asins_b = [x[0] for x in buf]
                feats = _encode_batch(model, transform, [x[1] for x in buf])
                for asi, vec in zip(asins_b, feats):
                    emb[asi] = vec
                buf.clear()
        if buf:  # flush tail
            asins_b = [x[0] for x in buf]
            feats = _encode_batch(model, transform, [x[1] for x in buf])
            for asi, vec in zip(asins_b, feats):
                emb[asi] = vec

    live_queue = queue.Queue()
    for a, u in zip(live_df["asin"].to_list(), live_df["imgUrl"].to_list()):
        live_queue.put((a, u))

    t0 = time.time()
    consumer = threading.Thread(target=drain_gpu, daemon=True)
    consumer.start()
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futs = [pool.submit(worker) for _ in range(DOWNLOAD_WORKERS)]
        live_queue.join()  # all fetches enqueued; consumer keeps out_q moving
        stop.set()
        for f in futs:
            f.result()  # workers exit
        consumer.join()  # drain tail + finish

    dt = time.time() - t0
    print(
        f"  embed: {len(emb):,} embedded, {len(fail_later):,} failed in {dt:.0f}s "
        f"({len(emb) / max(dt, 1e-9):.0f} img/s)"
    )

    # Assemble in corpus order; dead/failed rows get null embedding.
    asins = df["asin"].to_list()
    embed_list = [emb[a].astype(np.float16).tobytes() if a in emb else None for a in asins]
    result = df.select(["asin"]).with_columns(pl.Series("embedding", embed_list, dtype=pl.Binary))

    out_path = out_dir / "image.parquet"
    result.write_parquet(out_path)
    total_dead = len(dead) + len(fail_later)
    (out_dir / "image.schema.json").write_text(
        json.dumps(
            {
                "file": "image.parquet",
                "model": f"open_clip/{MODEL_NAME}/{PRETRAINED}",
                "dims": DIMS,
                "dtype": "fp16",
                "normalized": True,
                "rows": result.height,
                "embedded": len(emb),
                "dead": total_dead,
            },
            indent=2,
        )
    )

    # Dead log: ASIN + reason, one per line (probe failures + stream/decode failures).
    entries = [(a, r) for a, r in dead] + fail_later
    with DEAD_LOG.open("w", encoding="utf-8") as f:
        for a, r in entries:
            f.write(f"{a}\t{r}\n")

    print(f"image embeddings written: {out_path} ({result.height:,} rows x {DIMS}-d fp16)")
    print(f"SUMMARY: {len(emb):,} embedded, {total_dead:,} dead (logged to dead_images.log)")


if __name__ == "__main__":
    sys.exit(main())
