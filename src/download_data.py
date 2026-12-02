"""
download_data.py - Tải dữ liệu gốc (UCI Student Dropout & Academic Success, 4424 x 37) về data/raw/data.csv.

Cách chạy:
  python src/download_data.py            # chỉ tải nếu chưa có file
  python src/download_data.py --force    # tải lại và ghi đè file cũ
"""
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
    """
    Tự động tải dữ liệu gốc UCI (4424 x 37: 36 thuộc tính + 1 target) về data/raw/data.csv.
    Thử lần lượt (nguồn nào được thì dùng):
      1. UCI zip trực tiếp (chính thức).
      2. Gói `ucimlrepo` (pip install ucimlrepo).
    File tải về được kiểm tra (4424 x 37, đủ 3 nhãn) trước khi lưu.
    Có file rồi thì bỏ qua (trừ khi force=True).
    """
    path = Path(path)
    say = print if verbose else (lambda *a, **k: None)

    if path.exists() and not force:
        say(f"[download] File đã tồn tại: {path} (dùng --force để tải lại).")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)

    def from_zip():
        req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            with z.open(name) as f:
                return pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig")

    def from_ucimlrepo():
        from ucimlrepo import fetch_ucirepo
        return fetch_ucirepo(id=UCI_ID).data.original

    errors = []
    for name, fn in [("UCI zip", from_zip), ("ucimlrepo", from_ucimlrepo)]:
        try:
            say(f"[download] Thử nguồn: {name} ...")
            df = fn()
            _validate_raw(df)
            df.to_csv(path, index=False, encoding="utf-8")
            say(f"[download] OK từ '{name}' -> {path}")
            return path
        except Exception as e:  # noqa: BLE001 - thử nguồn kế tiếp
            errors.append(f"{name}: {type(e).__name__}: {e}")
            say(f"[download]   Thất bại ({type(e).__name__}).")

    raise RuntimeError(
        "Không tải được dữ liệu từ nguồn nào:\n  "
        + "\n  ".join(errors)
        + f"\nHãy tải thủ công từ https://archive.ics.uci.edu/dataset/{UCI_ID} và đặt vào {path}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải dữ liệu raw UCI (37 cột) về data/raw/data.csv.")
    parser.add_argument("-f", "--force", action="store_true", help="Tải lại và ghi đè nếu file đã tồn tại.")
    parser.add_argument("-o", "--output", type=Path, default=RAW_PATH, help=f"Đường dẫn lưu file (mặc định: {RAW_PATH}).")
    args = parser.parse_args()
    download_data(force=args.force, path=args.output, verbose=True)


if __name__ == "__main__":
    main()
