"""Download and verify the KTH 77 GHz FMCW dataset (Zenodo 5896641).

The 1.6 GB ``.npy`` is an untrusted pickle-backed object array. This tool
only downloads and hashes it; loading is done by the whitelist-restricted
loader in ``echoeye.datasets.kth``.

Usage:
    python tools/download_kth.py --dest data/raw/KTH_77GHz_FMCW
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://zenodo.org/records/5896641/files/data_SAAB_SIRS_77GHz_FMCW.npy?download=1"
MD5 = "01d66ba7b1ccc04477a9e69b2813f251"
README_URL = "https://zenodo.org/records/5896641/files/ReadMe.txt?download=1"
README_MD5 = "efd7164e5855d2a0016c7a85d9006bc8"
LICENSE = "CC BY 4.0"
CITATION = (
    "A. Karlsson, 'Radar measurements on drones, birds and humans with a 77GHz "
    "FMCW sensor', Zenodo, v2.0, 2021. DOI 10.5281/zenodo.5896641. "
    "Associated paper: 2022 IEEE Radar Conference."
)


def md5sum(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, *, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"exists: {dest} ({dest.stat().st_size:,} bytes)")
    headers = {"User-Agent": "EchoEye-S9/1.0 (+KTH download)"}
    mode = "wb"
    start = 0
    if dest.exists() and not force:
        start = dest.stat().st_size
        if start:
            headers["Range"] = f"bytes={start}-"
            mode = "ab"

    request = Request(url, headers=headers)
    with urlopen(request) as response:
        status = getattr(response, "status", 200)
        if status == 200 and mode == "ab":
            # The server ignored the range request; restart from zero.
            mode = "wb"
            start = 0
        length = int(response.headers.get("Content-Length", 0))
        total = start + length if length else None
        print(f"downloading {url}\n  -> {dest} (resume at {start:,})")
        with dest.open(mode) as f:
            written = start
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                f.write(block)
                written += len(block)
                if total:
                    percent = 100.0 * written / total
                    print(f"\r  {written:,}/{total:,} bytes ({percent:5.1f}%)", end="")
                else:
                    print(f"\r  {written:,} bytes", end="")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/raw/KTH_77GHz_FMCW"))
    parser.add_argument("--url", default=URL)
    parser.add_argument("--md5", default=MD5)
    parser.add_argument("--readme-url", default=README_URL)
    parser.add_argument("--readme-md5", default=README_MD5)
    parser.add_argument("--force", action="store_true", help="restart the download")
    parser.add_argument("--skip-readme", action="store_true")
    args = parser.parse_args(argv)

    data_path = args.dest / "data_SAAB_SIRS_77GHz_FMCW.npy"
    if not (data_path.exists() and not args.force and md5sum(data_path) == args.md5):
        _download(args.url, data_path, force=args.force)
    else:
        print(f"verified existing file: {data_path}")

    actual = md5sum(data_path)
    if actual != args.md5:
        print(f"MD5 mismatch: expected {args.md5}, got {actual}", file=sys.stderr)
        return 1
    print(f"MD5 OK: {actual}")

    readme_verified = None
    if not args.skip_readme:
        readme_path = args.dest / "ReadMe.txt"
        if not readme_path.exists():
            _download(args.readme_url, readme_path)
        readme_verified = md5sum(readme_path) == args.readme_md5
        print(f"ReadMe MD5 {'OK' if readme_verified else 'MISMATCH'}")

    record = {
        "source_dataset": "kth_77ghz_fmcw",
        "url": args.url,
        "file": data_path.name,
        "size_bytes": data_path.stat().st_size,
        "md5": actual,
        "md5_expected": args.md5,
        "verified": True,
        "readme_md5_verified": readme_verified,
        "license": LICENSE,
        "citation": CITATION,
        "data_status": "MEASURED",
    }
    (args.dest / "download.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
