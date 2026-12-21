"""Tải dữ liệu gốc UCI (4424 x 37) về data/raw/data.csv."""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "data.csv"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"
UCI_ID = 697
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]


def _validate_raw(df: pd.DataFrame) -> None:
    if df.shape != (4424, 37):
        raise ValueError(f"Kích thước lạ {df.shape}, kỳ vọng (4424, 37) theo bản UCI chính thức.")
    if set(df.iloc[:, -1].astype(str).str.strip()) != set(CLASS_ORDER):
        raise ValueError("Nhãn Target không đúng (Dropout/Enrolled/Graduate).")


def download_data(force: bool = False, path: Path = RAW_PATH, verbose: bool = True) -> Path:
    """Tải dữ liệu gốc UCI (thử zip trực tiếp trước, fallback sang ucimlrepo)."""
    path = Path(path)
    if path.exists() and not force:
        if verbose:
            print(f"[download] File đã tồn tại: {path}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)

    def from_zip() -> pd.DataFrame:
        req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            with z.open(name) as f:
                return pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig")

    def from_ucimlrepo() -> pd.DataFrame:
        from ucimlrepo import fetch_ucirepo
        return fetch_ucirepo(id=UCI_ID).data.original

    errors = []
    for name, fn in (("UCI zip", from_zip), ("ucimlrepo", from_ucimlrepo)):
        try:
            df = fn()
            _validate_raw(df)
            df.to_csv(path, index=False, encoding="utf-8")
            if verbose:
                print(f"[download] OK ({name}) -> {path}")
            return path
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")

    raise RuntimeError(
        "Không tải được dữ liệu từ nguồn nào:\n  "
        + "\n  ".join(errors)
        + f"\nHãy tải thủ công từ https://archive.ics.uci.edu/dataset/{UCI_ID} và đặt vào {path}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải dữ liệu raw UCI (37 cột) về data/raw/data.csv.")
    parser.add_argument("-f", "--force", action="store_true", help="Tải lại và ghi đè nếu file đã tồn tại.")
    parser.add_argument("-o", "--output", type=Path, default=RAW_PATH, help="Đường dẫn lưu file.")
    args = parser.parse_args()
    download_data(force=args.force, path=args.output, verbose=True)


if __name__ == "__main__":
    main()
