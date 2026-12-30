"""Fetch the pinned inference artifacts before starting the API."""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path

from core.config import SharedConfig

_TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
)
_ARTIFACTS = (
    (
        "BAAI/bge-m3",
        "5617a9f61b028005a4858fdac845db406aefb181",
        (*_TOKENIZER_FILES, "pytorch_model.bin", "colbert_linear.pt", "sparse_linear.pt"),
    ),
    (
        "apple/DFN2B-CLIP-ViT-B-16",
        "8b023e8bb8b0a27c17859af548c9fc3105d6c29c",
        ("LICENSE", "open_clip_config.json", "open_clip_pytorch_model.bin"),
    ),
    (
        "BAAI/bge-reranker-v2-m3",
        "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        (*_TOKENIZER_FILES, "model.safetensors"),
    ),
)
_CHECKPOINT_SHA256 = {
    "pytorch_model.bin": "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
    "open_clip_pytorch_model.bin": (
        "01832e9567e6f668928c6ef493fe9c0985f9df146e0212bdccc87f3e25e37084"
    ),
    "model.safetensors": "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
}


def _missing_files(directory: Path, names: Iterable[str]) -> list[str]:
    missing = []
    for name in names:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(name)
        elif expected := _CHECKPOINT_SHA256.get(name):
            with path.open("rb") as weights:
                if file_digest(weights, "sha256").hexdigest() != expected:
                    missing.append(name)
    return missing


def verify_reranker(directory: Path, repo: str) -> str | None:
    """Guard local torch loads too, including files already present before staging."""
    if repo != "BAAI/bge-reranker-v2-m3":
        return None
    name = "model.safetensors"
    if _missing_files(directory, [name]):
        raise RuntimeError(
            f"Missing or mismatched {repo} checkpoint. Run python -m core.config.stage_models"
        )
    return _CHECKPOINT_SHA256[name]


def stage_models(model_dir: Path, *, token: str | None = None) -> None:
    from huggingface_hub import snapshot_download

    def stage(repo: str, revision: str, files: tuple[str, ...]) -> None:
        target = model_dir / repo
        missing = _missing_files(target, files)
        if missing:
            snapshot_download(
                repo,
                revision=revision,
                allow_patterns=missing,
                local_dir=target,
                max_workers=2,
                token=token,
                force_download=any((target / name).is_file() for name in missing),
            )
            if unverified := _missing_files(target, missing):
                raise RuntimeError(f"Could not verify {repo}: {', '.join(unverified)}")
        print(f"{repo} ready at {target}", flush=True)

    with ThreadPoolExecutor(max_workers=len(_ARTIFACTS)) as pool:
        for future in [pool.submit(stage, *artifact) for artifact in _ARTIFACTS]:
            future.result()


if __name__ == "__main__":
    config = SharedConfig.create()
    stage_models(config.serving_model_dir, token=config.hf_token or None)
