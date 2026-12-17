"""Resolve serving artifacts from disk without contacting the Hub."""

from pathlib import Path


def local_hub_file(model_dir: Path, repo: str, filename: str) -> Path | None:
    staged = model_dir / repo / filename
    if staged.is_file():
        return staged

    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(repo, filename)
    return Path(cached) if isinstance(cached, str) else None


def local_transformers_model(model_dir: Path, name: str) -> str:
    path = Path(name)
    if path.is_dir():
        return str(path.resolve())
    staged = model_dir / name
    if staged.is_dir():
        return str(staged.resolve())
    cached = local_hub_file(model_dir, name, "config.json")
    if cached is not None:
        # Keep the snapshot directory so the tokenizer and weights remain adjacent.
        return str(cached.parent)
    raise FileNotFoundError(
        f"No local files for {name!r}. Run python -m core.config.stage_models "
        f"or place the model under {model_dir}."
    )
