import zipfile
from pathlib import Path

import pytest

from scripts.release import package


def test_archive_is_reproducible_and_skips_private_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = ["api/main.py", "api/.env", "Data(amazan)/graph/x.npz", "benchmarks/test.json"]
    for name in names:
        p = Path(name)
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(b"sample")

    def listed(args):
        assert "-c" in args
        return b"\0".join(n.encode() for n in names)

    monkeypatch.setattr("scripts.release.subprocess.check_output", listed)
    package("a.zip")
    package("b.zip")
    assert Path("a.zip").read_bytes() == Path("b.zip").read_bytes()
    with zipfile.ZipFile("a.zip") as archive:
        assert archive.namelist() == ["api/main.py", "benchmarks/test.json"]
    with pytest.raises(FileExistsError):
        package("a.zip")
