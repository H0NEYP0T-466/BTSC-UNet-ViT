#!/usr/bin/env python3
"""Check a test set for overlap against the training images.

Two checks are run:
  1. SHA-256  -> exact duplicates (identical bytes)
  2. pHash    -> near duplicates (Hamming distance <= --threshold on a 64-bit
                 perceptual hash; catches resized / re-encoded / renamed copies)

Outputs an overlap report and a CSV listing the images that are clean,
so accuracy can be recomputed on the non-overlapping subset only.

Usage:
    python check_test_overlap.py --train /path/to/train_root --test /path/to/test_root
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import imagehash
except ImportError:  # pragma: no cover
    sys.exit("pip install imagehash  (needs Pillow)")

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(root: Path):
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in EXTS and p.is_file():
            yield p


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash_of(path: Path):
    try:
        with Image.open(path) as im:
            return imagehash.phash(im.convert("L"))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="training image directory (searched recursively)")
    ap.add_argument("--test", required=True, help="test image directory (searched recursively)")
    ap.add_argument("--threshold", type=int, default=5, help="pHash Hamming distance counted as a near-duplicate")
    ap.add_argument("--out", default="test_overlap_report.csv")
    args = ap.parse_args()

    train_dir, test_dir = Path(args.train), Path(args.test)
    train_files = list(iter_images(train_dir))
    test_files = list(iter_images(test_dir))
    if not train_files or not test_files:
        raise SystemExit(f"no images found (train={len(train_files)}, test={len(test_files)})")

    print(f"train images: {len(train_files)}")
    print(f"test  images: {len(test_files)}")

    print("\n[1/2] SHA-256 on the training set ...")
    train_sha = {}
    for i, p in enumerate(train_files, 1):
        train_sha.setdefault(sha256_of(p), str(p))
        if i % 5000 == 0:
            print(f"      {i}/{len(train_files)}")

    print("[2/2] pHash on the training set ...")
    train_hash, train_hashed = [], []
    for i, p in enumerate(train_files, 1):
        h = phash_of(p)
        if h is not None:
            train_hash.append(int(str(h), 16))
            train_hashed.append(str(p))
        if i % 5000 == 0:
            print(f"      {i}/{len(train_files)}")
    train_bits = np.array(train_hash, dtype=np.uint64)

    def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        x = np.bitwise_xor(a[:, None], b[None, :])
        # popcount for uint64
        return np.bitwise_count(x) if hasattr(np, "bitwise_count") else _popcount(x)

    def _popcount(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x, dtype=np.uint8)
        for _ in range(64):
            out += (x & np.uint64(1)).astype(np.uint8)
            x = x >> np.uint64(1)
        return out

    rows, n_exact, n_near, clean = [], 0, 0, []
    for j, p in enumerate(test_files, 1):
        sha = sha256_of(p)
        exact = sha in train_sha
        h = phash_of(p)
        best = None
        if h is not None and len(train_bits):
            d = hamming(np.array([int(str(h), 16)], dtype=np.uint64), train_bits)[0]
            k = int(np.argmin(d))
            best = int(d[k])
        near = (best is not None and best <= args.threshold)
        n_exact += int(exact)
        n_near += int(near and not exact)
        rows.append({"test_image": str(p), "exact_duplicate": int(exact),
                     "near_duplicate": int(near and not exact),
                     "min_phash_distance": "" if best is None else best,
                     "closest_train_image": "" if best is None else train_hashed[int(np.argmin(
                         hamming(np.array([int(str(h), 16)], dtype=np.uint64), train_bits)[0]))]})
        if not exact and not near:
            clean.append(str(p))
        if j % 200 == 0:
            print(f"      checked {j}/{len(test_files)}")

    out = Path(args.out)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    clean_csv = out.with_name(out.stem + "_clean.csv")
    with open(clean_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_image"])
        for p in clean:
            w.writerow([p])

    print("\n================ OVERLAP REPORT ================")
    print(f"test images                     : {len(test_files)}")
    print(f"exact duplicates (SHA-256)      : {n_exact}  ({100*n_exact/len(test_files):.2f}%)")
    print(f"near duplicates (pHash <= {args.threshold:>2})    : {n_near}  ({100*n_near/len(test_files):.2f}%)")
    print(f"clean images                    : {len(clean)}  ({100*len(clean)/len(test_files):.2f}%)")
    print(f"\nfull report : {out}")
    print(f"clean subset: {clean_csv}")
    print("\nRecompute accuracy on the clean subset only -- that is the number the paper should claim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
