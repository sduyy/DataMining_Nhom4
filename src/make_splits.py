"""Tạo dữ liệu sạch, tập Train/Val/Test cố định theo 3 mốc thời gian và kiểm tra chống rò rỉ."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as P


def main() -> None:
    lines: list[str] = []

    def add(*args) -> None:
        lines.append(" ".join(str(x) for x in args))

    df = P.clean(P.load_raw())
    P.PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(P.PROC_DIR / "clean_full.csv", index=False)

    sp = P.make_split_table(df)
    sp.to_csv(P.PROC_DIR / "splits.csv", index=False)
    df = df.merge(sp, on=P.ID_COL)

    for stage in P.STAGES:
        cols = P.stage_columns(stage, strict=False, engineered=True) + [P.ID_COL, P.TARGET_COL, P.TARGET_BIN]
        stage_dir = P.PROC_DIR / f"stage_{stage}"
        stage_dir.mkdir(exist_ok=True)
        for split_name in ("train", "val", "test"):
            df.loc[df.split == split_name, cols].to_csv(stage_dir / f"{split_name}.csv", index=False)

    with open(P.PROC_DIR / "feature_manifest.json", "w", encoding="utf-8") as f:
        json.dump(P.feature_manifest(), f, indent=2, ensure_ascii=False)

    # 1. Kiểm tra phân bố lớp theo tập
    add("=== 1. KÍCH THƯỚC & PHÂN BỐ LỚP THEO TẬP ===")
    tab = pd.crosstab(df.split, df[P.TARGET_COL]).loc[["train", "val", "test"]]
    tab["n"] = tab.sum(axis=1)
    add(tab.to_string())
    add("\nTỷ lệ (%) mỗi lớp trong từng tập:")
    pct_tab = (pd.crosstab(df.split, df[P.TARGET_COL], normalize="index").loc[["train", "val", "test"]] * 100).round(2)
    add(pct_tab.to_string())

    gap = (pd.crosstab(df.split, df[P.TARGET_COL], normalize="index") - df[P.TARGET_COL].value_counts(normalize=True)).abs().max().max()
    add(f"Lệch tối đa so với tỷ lệ toàn cục: {gap * 100:.2f} điểm % (stratified OK nếu < 0.5).")
    assert gap < 0.005

    # 2. Kiểm tra rò rỉ dữ liệu & toàn vẹn
    add("\n=== 2. KIỂM TRA RÒ RỈ (DATA LEAKAGE) ===")
    ids = {s: set(df.loc[df.split == s, P.ID_COL]) for s in ("train", "val", "test")}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    assert sum(len(v) for v in ids.values()) == len(df)
    add(f"[OK] Các tập không giao nhau, phủ hết {len(df)} sinh viên.")

    for stage in P.STAGES:
        feats = P.STAGE_FEATURES[stage]
        assert P.TARGET_COL not in feats and P.TARGET_BIN not in feats and P.ID_COL not in feats
    add("[OK] Target / target_binary / student_id không nằm trong features của bất kỳ mốc nào.")

    assert set(P.ENROLL_FEATURES) < set(P.SEM1_FEATURES) < set(P.SEM2_FEATURES)
    assert not any(c.startswith(("cu1", "cu2")) for c in P.ENROLL_FEATURES)
    assert not any(c.startswith("cu2") for c in P.SEM1_FEATURES)
    add("[OK] Ba mốc enroll < sem1 < sem2 lồng nhau đúng và không rò rỉ tương lai.")

    for stage in P.STAGES:
        for split_name in ("train", "val", "test"):
            X, y = P.load_split(stage, split_name)
            assert list(X.columns) == P.STAGE_FEATURES[stage] and len(X) == len(y) and X.isna().sum().sum() == 0
    add("[OK] load_split() cho 3 mốc x 3 tập: đúng cột, không NaN.")

    dup = int(df.drop(columns=[P.ID_COL, "split"]).duplicated().sum())
    add(f"[OK] Dòng trùng lặp hoàn toàn: {dup}.")

    # Quét rò rỉ đơn biến bằng cây depth=3 trên train -> chấm PR-AUC trên val.
    tr, va = df[df.split == "train"], df[df.split == "val"]
    rows = []
    for col in P.SEM2_FEATURES:
        clf = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=P.SEED)
        clf.fit(tr[[col]], tr[P.TARGET_BIN])
        rows.append((col, average_precision_score(va[P.TARGET_BIN], clf.predict_proba(va[[col]])[:, 1])))
    scan_df = pd.DataFrame(rows, columns=["feature", "PR_AUC_val"]).sort_values("PR_AUC_val", ascending=False)
    scan_df.to_csv(P.PROC_DIR / "single_feature_scan.csv", index=False)

    add(f"\nQuét đơn biến (cây depth=3, PR-AUC val; baseline ngẫu nhiên = {va[P.TARGET_BIN].mean():.3f}):")
    add(scan_df.head(8).round(3).to_string(index=False))
    add("-> Không biến nào đạt PR-AUC > 0.9:", bool(scan_df.PR_AUC_val.max() < 0.9))

    # 3. Kiểm tra preprocessor fit trên train và áp lên val/test
    add("\n=== 3. KIỂM TRA PREPROCESSOR (fit trên train, áp lên val/test) ===")
    for enc in ("onehot", "tree"):
        for stage in P.STAGES:
            pre = P.build_preprocessor(stage, enc)
            Xtr, _ = P.load_split(stage, "train")
            Xva, _ = P.load_split(stage, "val")
            Xte, _ = P.load_split(stage, "test")
            A, B, C = pre.fit_transform(Xtr), pre.transform(Xva), pre.transform(Xte)
            assert (
                A.shape[1] == B.shape[1] == C.shape[1]
                and not A.isna().any().any()
                and not B.isna().any().any()
                and not C.isna().any().any()
            )
            add(f"[OK] {enc:6s} | {stage:6s} | {Xtr.shape[1]:2d} cột -> {A.shape[1]:3d} đặc trưng")

    (P.PROC_DIR / "leakage_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[make_splits] OK ({len(df)} SV, max_stratify_gap={gap * 100:.2f}%) -> {P.PROC_DIR}")


if __name__ == "__main__":
    main()
