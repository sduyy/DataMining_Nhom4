"""
make_splits.py - Tạo dữ liệu sạch + tập Train/Val/Test cố định + 3 bộ đặc trưng theo mốc thời gian.
Chạy 1 lần:  python src/make_splits.py
Đầu ra (data/processed/):
  clean_full.csv                 toàn bộ dữ liệu sạch (student_id, features, target, target_binary)
  splits.csv                     student_id -> train/val/test
  stage_{enroll,sem1,sem2}/{train,val,test}.csv
  feature_manifest.json          danh sách cột theo loại + theo mốc
  leakage_report.txt             kết quả các phép kiểm tra rò rỉ / tính toàn vẹn
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).parent))
import preprocess as P

out = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

df = P.clean(P.load_raw())
P.PROC_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(P.PROC_DIR / "clean_full.csv", index=False)

sp = P.make_split_table(df)
sp.to_csv(P.PROC_DIR / "splits.csv", index=False)
df = df.merge(sp, on=P.ID_COL)

for stage in P.STAGES:
    cols = P.STAGE_FEATURES[stage] + [c for c in P.ENGINEERED_COLS] + [P.ID_COL, P.TARGET_COL, P.TARGET_BIN]
    cols = list(dict.fromkeys(cols))
    # Engineered của kỳ chưa xuất hiện ở mốc sớm sẽ bị loại.
    drop = []
    if stage == "enroll": drop = P.ENGINEERED_COLS
    if stage == "sem1": drop = ["approval_rate_2"]
    cols = [c for c in cols if c not in drop]
    d = Path(P.PROC_DIR / f"stage_{stage}"); d.mkdir(exist_ok=True)
    for s in ("train", "val", "test"):
        df.loc[df.split == s, cols].to_csv(d / f"{s}.csv", index=False)
json.dump(P.feature_manifest(), open(P.PROC_DIR / "feature_manifest.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# ---------------------------- KIỂM TRA ----------------------------
log("=== 1. KÍCH THƯỚC & PHÂN BỐ LỚP THEO TẬP ===")
tab = pd.crosstab(df.split, df[P.TARGET_COL]).loc[["train", "val", "test"]]
tab["n"] = tab.sum(axis=1)
log(tab.to_string())
log("\nTỷ lệ (%) mỗi lớp trong từng tập:")
log((pd.crosstab(df.split, df[P.TARGET_COL], normalize="index").loc[["train", "val", "test"]] * 100).round(2).to_string())
gap = (pd.crosstab(df.split, df[P.TARGET_COL], normalize="index") - df[P.TARGET_COL].value_counts(normalize=True)).abs().max().max()
log(f"Lệch tối đa so với tỷ lệ toàn cục: {gap*100:.2f} điểm % (stratified OK nếu < 0.5).")
assert gap < 0.005

log("\n=== 2. KIỂM TRA RÒ RỈ (DATA LEAKAGE) ===")
ids = {s: set(df.loc[df.split == s, P.ID_COL]) for s in ("train", "val", "test")}
assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
assert len(ids["train"]) + len(ids["val"]) + len(ids["test"]) == len(df)
log("[OK] Các tập không giao nhau, phủ hết 4424 sinh viên.")
for stage in P.STAGES:
    f = P.STAGE_FEATURES[stage]
    assert P.TARGET_COL not in f and P.TARGET_BIN not in f and P.ID_COL not in f
log("[OK] Target / target_binary / student_id không nằm trong features của bất kỳ mốc nào.")
assert set(P.ENROLL_FEATURES) < set(P.SEM1_FEATURES) < set(P.SEM2_FEATURES)
log("[OK] enroll < sem1 < sem2 (lồng nhau đúng).")
assert not any(c.startswith(("cu1", "cu2")) for c in P.ENROLL_FEATURES)
assert not any(c.startswith("cu2") for c in P.SEM1_FEATURES)
log("[OK] Mốc nhập học không chứa cột kỳ 1/kỳ 2; mốc kỳ 1 không chứa cột kỳ 2.")
for stage in P.STAGES:
    for s in ("train", "val", "test"):
        X, y = P.load_split(stage, s)
        assert list(X.columns) == P.STAGE_FEATURES[stage] and len(X) == len(y) and X.isna().sum().sum() == 0
log("[OK] load_split() cho 3 mốc x 3 tập: đúng cột, không NaN.")
dup = df.drop(columns=[P.ID_COL, "split"]).duplicated().sum()
log(f"[OK] Dòng trùng lặp hoàn toàn: {dup}.")

# Quét rò rỉ đơn biến: cây quyết định độ sâu 3 trên TỪNG biến, đo PR-AUC trên train->val.
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import average_precision_score
tr, va = df[df.split == "train"], df[df.split == "val"]
rows = []
for c in P.SEM2_FEATURES:
    t = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=P.SEED)
    t.fit(tr[[c]], tr[P.TARGET_BIN])
    rows.append((c, average_precision_score(va[P.TARGET_BIN], t.predict_proba(va[[c]])[:, 1])))
sc = pd.DataFrame(rows, columns=["feature", "PR_AUC_val"]).sort_values("PR_AUC_val", ascending=False)
base = va[P.TARGET_BIN].mean()
log(f"\nQuét đơn biến (cây depth=3, PR-AUC val; baseline ngẫu nhiên = {base:.3f}):")
log(sc.head(8).round(3).to_string(index=False))
log("-> Không biến nào đạt PR-AUC > 0.9 (ngưỡng nghi rò rỉ trực tiếp):", bool(sc.PR_AUC_val.max() < 0.9))
sc.to_csv(P.PROC_DIR / "single_feature_scan.csv", index=False)

log("\n=== 3. KIỂM TRA PREPROCESSOR (fit trên train, áp lên val/test) ===")
for enc in ("onehot", "tree"):
    for stage in P.STAGES:
        pre = P.build_preprocessor(stage, enc)
        Xtr, _ = P.load_split(stage, "train"); Xva, _ = P.load_split(stage, "val"); Xte, _ = P.load_split(stage, "test")
        A = pre.fit_transform(Xtr); B = pre.transform(Xva); C = pre.transform(Xte)
        assert A.shape[1] == B.shape[1] == C.shape[1] and not A.isna().any().any() and not C.isna().any().any()
        log(f"[OK] {enc:6s} | {stage:6s} | {Xtr.shape[1]:2d} cột -> {A.shape[1]:3d} đặc trưng")
open(P.PROC_DIR / "leakage_report.txt", "w", encoding="utf-8").write("\n".join(out))
