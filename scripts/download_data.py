"""Download the two RuSentiTweet splits from their official GitHub release."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path


BASE_URL = "https://raw.githubusercontent.com/sismetanin/rusentitweet/bb714550c20f29cdab8ed6378bae15f4790f1b6d"
FILES = {
    "rusentitweet_train.csv": "01472b304dc2fb8af177055809c38691abdc3df678c4b94be41a390ea42bf84e",
    "rusentitweet_test.csv": "21c4868f773736b7e574d7dd849a77e789ddd6bbc0c690057ed8cfc5c129e7a6",
}


def download(url: str, destination: Path, expected_hash: str) -> None:
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    actual_hash = hashlib.sha256(data).hexdigest()
    if actual_hash != expected_hash:
        raise RuntimeError(f"SHA-256 mismatch for {destination.name}: {actual_hash}")
    destination.write_bytes(data)
    print(f"Downloaded {destination.name}: {len(data):,} bytes; SHA-256 verified")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected_hash in FILES.items():
        path = args.data_dir / filename
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash:
            print(f"Using verified {filename}")
            continue
        download(f"{BASE_URL}/{filename}", path, expected_hash)


if __name__ == "__main__":
    main()
