"""Install the GenDust inference package from a file or download URL."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from download import ROOT, fetch

HASHES = {
    Path(path).name: h
    for h, path in (s.split() for s in (ROOT / "SHA256SUMS").read_text().splitlines())
}
ARCHIVE = "GenDust-v1.tar"
DEFAULT_URL = f"https://huggingface.co/zhangxutao/GenDust/resolve/main/{ARCHIVE}"


def check(path, key):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != HASHES[key]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def verify(folder):
    for name in HASHES:
        if name != ARCHIVE:
            check(folder / name, name)


def install(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        if source.startswith(("http://", "https://")):
            path = folder / ARCHIVE
            fetch(source, path)
        else:
            path = Path(source)
        check(path, ARCHIVE)
        with tarfile.open(path) as archive:
            for name in HASHES:
                if name != ARCHIVE:
                    with archive.extractfile(name) as f, (folder / name).open(
                        "wb"
                    ) as out:
                        shutil.copyfileobj(f, out, 1024 * 1024)
        verify(folder)
        for path in folder.glob("*.pt"):
            path.replace(dest / path.name)
    print(f"GenDust weights installed in {dest.resolve()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", nargs="?", default=DEFAULT_URL,
        help="URL or path to GenDust-v1.tar (default: download from Hugging Face)",
    )
    p.add_argument("--weights", type=Path, default=Path("weights"))
    args = p.parse_args()
    install(args.source, args.weights)
