"""Package gzipped corridor snapshots and delay profile into viewer/assets/ for browser WASM execution."""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "data" / "corridors"
OUT_DIR = ROOT / "viewer" / "assets"

SNAPSHOTS = [
    "howrah_division_full.bin",
    "sealdah_division.bin",
    "kharagpur_division.bin",
    "greater_kolkata_mega.bin",
]

DELAY_PROFILE = "hwh_bwn_delay_profile.json"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Copy empirical delay profile JSON
    dp_src = SRC_DIR / DELAY_PROFILE
    dp_dst = OUT_DIR / DELAY_PROFILE
    if not dp_src.exists():
        raise FileNotFoundError(f"Missing delay profile: {dp_src}")
    shutil.copy2(dp_src, dp_dst)

    total_gz = 0
    print(f"Exported browser assets to {OUT_DIR}:")
    print(f"  {dp_dst.name:<38} {dp_dst.stat().st_size:>10,} bytes ({dp_dst.stat().st_size / 1024:.1f} KiB)")

    for name in SNAPSHOTS:
        src = SRC_DIR / name
        if not src.exists():
            raise FileNotFoundError(f"Missing compiled snapshot: {src}")
        dst = OUT_DIR / f"{name}.gz"
        raw = src.read_bytes()
        with open(dst, "wb") as f_raw:
            with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=f_raw, mtime=0) as f:
                f.write(raw)
        gz_sz = dst.stat().st_size
        total_gz += gz_sz
        print(
            f"  {dst.name:<38} {gz_sz:>10,} bytes ({gz_sz / 1024:.1f} KiB, "
            f"ratio {gz_sz / len(raw) * 100:.1f}% of {len(raw) / 1024:.1f} KiB)"
        )

    weights = OUT_DIR / "best_multidiv_gnn.bin"
    if weights.exists():
        w_sz = weights.stat().st_size
        print(f"  {weights.name:<38} {w_sz:>10,} bytes ({w_sz / 1024:.1f} KiB)")

    print(f"\nTotal 4x .bin.gz size: {total_gz:,} bytes ({total_gz / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
