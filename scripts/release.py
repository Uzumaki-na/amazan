"""Package backend sources and benchmark evidence without local models or credentials."""

import argparse
import subprocess
import zipfile
from pathlib import Path

FILES = {
    "README.md",
    "compose.yaml",
    "pyproject.toml",
    "uv.lock",
    "dvc.lock",
    "dvc.yaml",
    ".dockerignore",
    ".gitattributes",
    ".gitignore",
    "core/config/shared.yaml",
    "deploy/azure-student.md",
    "deploy/demo/Dockerfile",
    "deploy/demo/Dockerfile.dockerignore",
    ".github/workflows/checks.yml",
    "scripts/local.ps1",
    "scripts/release.py",
}


def included(path):
    if path.as_posix() in FILES:
        return True
    root = path.parts[0]
    return (
        root in {"api", "core", "offline"} and path.suffix in {".py", ".toml", ".json", ".md"}
    ) or (root == "benchmarks" and path.suffix in {".md", ".json", ".txt"})


def package(target, working_tree=False):
    paths = subprocess.check_output(
        ["git", "ls-files", "-co" if working_tree else "-c", "--exclude-standard", "-z"]
    )
    names = sorted({Path(p.decode()) for p in paths.split(b"\0") if p})
    with zipfile.ZipFile(target, "x") as archive:
        for path in names:
            if included(path) and path.is_file():
                if path.resolve() != Path.cwd() / path:
                    raise ValueError(f"Unexpected link {path}")
                archive.writestr(
                    zipfile.ZipInfo(path.as_posix()),
                    path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--working-tree", action="store_true", help="Include new nonignored source files"
    )
    args = parser.parse_args()
    package(args.output, args.working_tree)
