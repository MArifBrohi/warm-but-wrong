"""Fetch the public pinned MMLU all/test Parquet and check its recorded bytes."""
import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

URL = (
    "https://huggingface.co/datasets/cais/mmlu/resolve/"
    "c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet"
)
SHA256 = "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"
SIZE = 3_504_718


def acquire(path):
    path = path.resolve()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wbw-mmlu-", dir=path.parent) as directory:
        downloaded = Path(directory) / "mmlu.parquet"
        with urlopen(URL, timeout=30) as response, downloaded.open("xb") as output:
            shutil.copyfileobj(response, output)
        with downloaded.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if downloaded.stat().st_size != SIZE or digest != SHA256:
            raise ValueError("pinned MMLU size or SHA-256 mismatch")
        path.hardlink_to(downloaded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new destination for the Parquet")
    args = parser.parse_args()
    acquire(args.output)
    print(f"Verified MMLU SHA-256 {SHA256}")


if __name__ == "__main__":
    main()
