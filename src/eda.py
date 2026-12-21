"""Khảo sát dữ liệu (EDA): chất lượng dữ liệu trên toàn tập và thống kê liên quan target chỉ trên tập train."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score
from sklearn.pipeline import Pipeline

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as P

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)

OUT = P.ROOT / "outputs" / "eda"
TAB = OUT / "tables"
COL = {"Dropout": "#d1495b", "Enrolled": "#edae49", "Graduate": "#00798c"}


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    tab = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(tab)[0]
    n = tab.values.sum()
    r, k = tab.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(min(kc - 1, rc - 1), 1e-9)))


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def add(*args) -> None:
        lines.append(" ".join(str(x) for x in args))

    splits_path = P.PROC_DIR / "splits.csv"
    if not splits_path.exists():
        raise FileNotFoundError(f"Chưa có {splits_path}. Hãy chạy trước: python src/make_splits.py")

    full = P.load_clean().merge(pd.read_csv(splits_path), on=P.ID_COL)
    tr = full[full.split == "train"].copy()
    tr["course_name"] = tr.course.map(P.COURSE_LABELS)

    # A. Chất lượng dữ liệu (toàn bộ 4424 SV)
    add("=" * 70 + "\nA. CHẤT LƯỢNG DỮ LIỆU (toàn bộ 4424 SV)\n" + "=" * 70)
    n_orig_feats = len(P.NOMINAL_COLS) + len(P.BINARY_COLS) + len(P.ORDINAL_COLS) + len(P.NUMERIC_COLS)
    add(f"Kích thước: {full.shape[0]} dòng; {n_orig_feats} feature gốc + target (37 cột UCI chính thức).")
    add(f"Giá trị thiếu (NaN): {int(full[P.STAGE_FEATURES['sem2']].isna().sum().sum())}")
    add(f"Dòng trùng lặp: {int(full.drop(columns=[P.ID_COL, 'split']).duplicated().sum())}")

    hid_rows = []
    for s in (1, 2):
        z = full[f"cu{s}_enrolled"] == 0
        hid_rows.append((
            f"Kỳ {s}: SV không đăng ký môn nào (enrolled=0)",
            int(z.sum()),
            f"{z.mean() * 100:.1f}%",
            f"grade=0 trong {int((full.loc[z, f'cu{s}_grade'] == 0).sum())} ca",
        ))
        nz = (full[f"cu{s}_grade"] == 0) & (~z)
        hid_rows.append((
            f"Kỳ {s}: grade=0 dù có đăng ký môn",
            int(nz.sum()),
            f"{nz.mean() * 100:.1f}%",
            "khả nghi: chưa thi/bị 0 điểm",
        ))
    hid = pd.DataFrame(hid_rows, columns=["van_de", "so_ca", "ty_le", "ghi_chu"])
    hid.to_csv(TAB / "hidden_missing.csv", index=False, encoding="utf-8-sig")
    add("\nThiếu 'ẩn' (0 thay cho 'không có dữ liệu'):\n" + hid.to_string(index=False))
    add("-> grade=0 là 'không có điểm', KHÔNG phải điểm 0 thật. Không điền trung bình; giữ nguyên + có cột enrolled/approved để mô hình phân biệt.")

    dr0 = tr.assign(z1=tr.cu1_enrolled == 0, z2=tr.cu2_enrolled == 0)
    add(
        "Tỷ lệ Dropout của SV không đăng ký môn (tập train):",
        f"kỳ 1={dr0[dr0.z1][P.TARGET_BIN].mean() * 100:.1f}% (n={dr0.z1.sum()}), "
        f"kỳ 2={dr0[dr0.z2][P.TARGET_BIN].mean() * 100:.1f}% (n={dr0.z2.sum()}) | nền train={tr[P.TARGET_BIN].mean() * 100:.1f}%",
    )

    inc_rows = []
    for s in (1, 2):
        a, e, ev = full[f"cu{s}_approved"], full[f"cu{s}_enrolled"], full[f"cu{s}_evaluations"]
        neg_cols = [f"cu{s}_credited", f"cu{s}_enrolled", f"cu{s}_evaluations", f"cu{s}_approved", f"cu{s}_without_eval"]
        inc_rows.append((f"kỳ {s}: approved > enrolled", int((a > e).sum())))
        inc_rows.append((f"kỳ {s}: approved > evaluations", int((a > ev).sum())))
        inc_rows.append((f"kỳ {s}: grade ngoài [0, 20]", int(((full[f"cu{s}_grade"] < 0) | (full[f"cu{s}_grade"] > 20)).sum())))
        inc_rows.append((f"kỳ {s}: giá trị âm", int((full[neg_cols] < 0).sum().sum())))
    inc = pd.DataFrame(inc_rows, columns=["kiem_tra", "so_vi_pham"])
    inc.to_csv(TAB / "consistency.csv", index=False, encoding="utf-8-sig")
    add("\nKiểm tra nhất quán logic:\n" + inc.to_string(index=False))

    card = pd.DataFrame({
        "n_unique": full[P.NOMINAL_COLS].nunique(),
        "top1_%": [full[c].value_counts(normalize=True).iloc[0] * 100 for c in P.NOMINAL_COLS],
        "n_cat_<1%": [(full[c].value_counts(normalize=True) < 0.01).sum() for c in P.NOMINAL_COLS],
    }).round(1)
    card.to_csv(TAB / "nominal_cardinality.csv")
    add("\nBiến danh mục (nominal): số giá trị & mức hiếm\n" + card.to_string())

    near = [
        (c, f"{full[c].value_counts(normalize=True).iloc[0] * 100:.1f}%")
        for c in P.BINARY_COLS + P.NOMINAL_COLS + P.ORDINAL_COLS
        if full[c].value_counts(normalize=True).iloc[0] > 0.95
    ]
    add("Biến gần hằng số (>95% một giá trị):", near)

    out_rows = []
    for c in P.NUMERIC_COLS:
        q1, q3 = full[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((full[c] < q1 - 1.5 * iqr) | (full[c] > q3 + 1.5 * iqr)).sum())
        out_rows.append((c, n_out, f"{n_out / len(full) * 100:.1f}%", round(full[c].skew(), 2)))
    out_t = pd.DataFrame(out_rows, columns=["feature", "n_IQR_outlier", "ty_le", "skew"])
    out_t.to_csv(TAB / "outliers_skew.csv", index=False)
    add("\nNgoại lệ (IQR 1.5) & độ lệch:\n" + out_t.to_string(index=False))

    cm = full[P.NUMERIC_COLS].corr(method="spearman")
    pair_list = [
        (a, b, cm.loc[a, b])
        for i, a in enumerate(cm.columns)
        for b in cm.columns[i + 1:]
        if abs(cm.loc[a, b]) >= 0.85
    ]
    pairs = pd.DataFrame(sorted(pair_list, key=lambda x: -abs(x[2])), columns=["a", "b", "spearman"]).round(3)
    pairs.to_csv(TAB / "collinear_pairs.csv", index=False)
    add("\nCặp biến số tương quan |rho| >= 0.85 (đa cộng tuyến):\n" + pairs.to_string(index=False))

    # B. Phân bố target & mất cân bằng lớp (train)
    add("\n" + "=" * 70 + "\nB. TARGET & MẤT CÂN BẰNG LỚP (tập train)\n" + "=" * 70)
    vc = tr[P.TARGET_COL].value_counts().reindex(P.CLASS_ORDER)
    imb = pd.DataFrame({"n": vc, "%": (vc / vc.sum() * 100).round(2)})
    imb.to_csv(TAB / "class_balance_train.csv")
    add(imb.to_string())
    add(
        f"Tỷ lệ lớp lớn/lớp nhỏ (3 lớp) = {vc.max() / vc.min():.2f}:1 | "
        f"nhị phân Dropout vs còn lại = {(1 - tr[P.TARGET_BIN].mean()) / tr[P.TARGET_BIN].mean():.2f}:1"
    )
    w = P.class_weight_dict(tr[P.TARGET_COL].map(P.CLASS_TO_INT))
    add("class_weight 3 lớp (0=Dropout, 1=Enrolled, 2=Graduate):", {k: round(v, 3) for k, v in w.items()})
    add("Baseline Accuracy ngây thơ (luôn đoán Graduate) =", f"{vc['Graduate'] / vc.sum():.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].bar(vc.index, vc.values, color=[COL[c] for c in vc.index])
    ax[0].set_title("Phân bố 3 lớp (train)")
    for i, v in enumerate(vc.values):
        ax[0].text(i, v + 15, f"{v}\n({v / vc.sum() * 100:.1f}%)", ha="center", fontsize=8)
    b = tr[P.TARGET_BIN].value_counts().sort_index()
    ax[1].bar(["Khác", "Dropout"], b.values, color=["#00798c", "#d1495b"])
    ax[1].set_title("Nhị phân (train)")
    for i, v in enumerate(b.values):
        ax[1].text(i, v + 15, f"{v} ({v / b.sum() * 100:.1f}%)", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "01_target_distribution.png", dpi=140)
    plt.close()

    # C. Biến số (train)
    add("\n" + "=" * 70 + "\nC. BIẾN SỐ (tập train)\n" + "=" * 70)
    desc = tr[P.NUMERIC_COLS].describe().T.round(2)
    desc.to_csv(TAB / "numeric_describe.csv")
    add(desc.to_string())

    kw_rows = []
    for c in P.NUMERIC_COLS:
        groups = [tr.loc[tr[P.TARGET_COL] == k, c] for k in P.CLASS_ORDER]
        h_stat, p_val = stats.kruskal(*groups)
        eps2 = (h_stat - 2) / (len(tr) - 2) if len(tr) > 3 else np.nan
        meds = tr.groupby(P.TARGET_COL)[c].median().reindex(P.CLASS_ORDER)
        kw_rows.append((c, round(h_stat, 1), p_val, round(eps2, 3), *meds.round(2).values))
    kw = pd.DataFrame(
        kw_rows,
        columns=["feature", "H", "p", "eps2", "med_Dropout", "med_Enrolled", "med_Graduate"],
    ).sort_values("eps2", ascending=False)
    kw.to_csv(TAB / "numeric_vs_target_kruskal.csv", index=False)
    add("\nBiến số vs target (Kruskal-Wallis):\n" + kw.head(12).to_string(index=False))

    fig, axes = plt.subplots(3, 6, figsize=(18, 9.5))
    for ax, c in zip(axes.ravel(), kw.feature.tolist()[:18]):
        sns.boxplot(
            data=tr, x=P.TARGET_COL, y=c, hue=P.TARGET_COL,
            order=P.CLASS_ORDER, palette=COL, legend=False, ax=ax, fliersize=1.5, linewidth=0.8,
        )
        ax.set_xlabel("")
        ax.set_title(c, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
    plt.suptitle("Tất cả 18 biến số khác biệt theo lớp (xếp theo effect size)", y=1.0)
    plt.tight_layout()
    plt.savefig(OUT / "02_numeric_boxplots.png", dpi=130)
    plt.close()

    kde_cols = [
        "admission_grade", "previous_qualification_grade", "age_at_enrollment",
        "cu1_approved", "cu1_grade", "cu2_approved", "cu2_grade",
        "unemployment_rate", "inflation_rate", "gdp",
    ]
    fig, axes = plt.subplots(2, 5, figsize=(17, 6))
    for ax, c in zip(axes.ravel(), kde_cols):
        for k in P.CLASS_ORDER:
            sns.kdeplot(tr.loc[tr[P.TARGET_COL] == k, c], ax=ax, color=COL[k], label=k, fill=True, alpha=0.25, warn_singular=False)
        ax.set_title(c, fontsize=9)
        ax.set_ylabel("")
    axes.ravel()[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT / "03_numeric_kde.png", dpi=130)
    plt.close()

    plt.figure(figsize=(10, 8.5))
    mask = np.triu(np.ones_like(cm, dtype=bool))
    sns.heatmap(cm, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0, linewidths=0.3, cbar_kws={"shrink": 0.7})
    plt.title("Tương quan Spearman giữa các biến số")
    plt.tight_layout()
    plt.savefig(OUT / "04_corr_heatmap.png", dpi=130)
    plt.close()

    # D. Biến danh mục & nhị phân (train)
    add("\n" + "=" * 70 + "\nD. BIẾN DANH MỤC & NHỊ PHÂN (tập train) - tỷ lệ Dropout theo nhóm\n" + "=" * 70)
    cv = pd.DataFrame(
        [
            (c, cramers_v(tr[c], tr[P.TARGET_COL]), stats.chi2_contingency(pd.crosstab(tr[c], tr[P.TARGET_COL]))[1], tr[c].nunique())
            for c in P.NOMINAL_COLS + P.BINARY_COLS + P.ORDINAL_COLS
        ],
        columns=["feature", "cramers_v", "p_chi2", "n_levels"],
    ).sort_values("cramers_v", ascending=False).round(4)
    cv.to_csv(TAB / "categorical_vs_target_cramersV.csv", index=False)
    add("Cramer's V (biến danh mục vs target 3 lớp):\n" + cv.to_string(index=False))

    bin_rows = []
    for c in P.BINARY_COLS:
        g = tr.groupby(c)[P.TARGET_BIN].agg(["mean", "size"])
        for v, r in g.iterrows():
            bin_rows.append((c, v, int(r["size"]), round(r["mean"] * 100, 1)))
    brt = pd.DataFrame(bin_rows, columns=["feature", "value", "n", "dropout_%"])
    brt.to_csv(TAB / "binary_dropout_rate.csv", index=False)
    add("\nTỷ lệ Dropout (%) theo biến nhị phân:\n" + brt.to_string(index=False))

    base = tr[P.TARGET_BIN].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lab = [f"{r.feature}={r.value} (n={r.n})" for r in brt.itertuples()]
    ax.barh(lab, brt["dropout_%"], color=["#d1495b" if v > base else "#00798c" for v in brt["dropout_%"]])
    ax.axvline(base, color="k", ls="--", lw=1)
    ax.set_xlabel("% Dropout")
    ax.set_title("Tỷ lệ Dropout theo biến nhị phân (đường nét đứt = nền)")
    ax.tick_params(axis="y", labelsize=7)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT / "05_binary_dropout_rate.png", dpi=140)
    plt.close()

    cr = (
        tr.groupby("course_name")[P.TARGET_BIN]
        .agg(["mean", "size"])
        .rename(columns={"mean": "dropout", "size": "n"})
        .sort_values("dropout", ascending=False)
    )
    cr["dropout_%"] = (cr.dropout * 100).round(1)
    cr[["n", "dropout_%"]].to_csv(TAB / "course_dropout_rate.csv")
    add("\nTỷ lệ Dropout theo khoa/ngành:\n" + cr[["n", "dropout_%"]].to_string())

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(cr.index, cr["dropout_%"], color=["#d1495b" if v > base else "#00798c" for v in cr["dropout_%"]])
    ax.axvline(base, color="k", ls="--", lw=1)
    ax.set_xlabel("% Dropout")
    ax.set_title("Tỷ lệ Dropout theo ngành (train)")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT / "06_course_dropout_rate.png", dpi=140)
    plt.close()

    tr["age_group"] = pd.cut(tr.age_at_enrollment, [0, 19, 21, 24, 29, 100], labels=["<=19", "20-21", "22-24", "25-29", "30+"])
    ag = tr.groupby("age_group", observed=False)[P.TARGET_BIN].agg(["size", "mean"])
    ag["mean"] = (ag["mean"] * 100).round(1)
    ag.to_csv(TAB / "age_group_dropout.csv")
    add("\nTỷ lệ Dropout theo nhóm tuổi:\n" + ag.to_string())

    ao = tr.groupby("application_order")[P.TARGET_BIN].agg(["size", "mean"])
    ao["mean"] = (ao["mean"] * 100).round(1)
    add("\nTỷ lệ Dropout theo thứ tự nguyện vọng:\n" + ao.to_string())

    # E. Baseline tham chiếu theo 3 mốc thời gian (val)
    add("\n" + "=" * 70 + "\nE. KHẢO SÁT 3 MỐC THỜI GIAN - baseline tham chiếu (val)\n" + "=" * 70)
    bl_rows = []
    val_base = 0.0
    for stage in P.STAGES:
        Xtr_, ytr_ = P.load_split(stage, "train")
        Xva_, yva_ = P.load_split(stage, "val")
        val_base = float(yva_.mean())
        for name, enc, clf in (
            ("LogReg", "onehot", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ("RF", "tree", RandomForestClassifier(300, class_weight="balanced", min_samples_leaf=3, random_state=P.SEED, n_jobs=-1)),
        ):
            pipe = Pipeline([("pre", P.build_preprocessor(stage, enc)), ("clf", clf)]).fit(Xtr_, ytr_)
            pr = pipe.predict_proba(Xva_)[:, 1]
            pred = (pr >= 0.5).astype(int)
            bl_rows.append((
                stage, name,
                round(recall_score(yva_, pred), 3),
                round(f1_score(yva_, pred, average="macro"), 3),
                round(average_precision_score(yva_, pr), 3),
            ))
    bl = pd.DataFrame(bl_rows, columns=["moc", "model", "Recall_Dropout", "MacroF1_binary", "PR_AUC"])
    bl.to_csv(TAB / "baseline_by_stage_VAL.csv", index=False)
    add(bl.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    sns.barplot(data=bl, x="moc", y="PR_AUC", hue="model", ax=ax, palette=["#00798c", "#edae49"])
    ax.axhline(val_base, color="k", ls="--", lw=1)
    ax.set_title("Baseline PR-AUC theo mốc thời gian (val)")
    plt.tight_layout()
    plt.savefig(OUT / "07_baseline_by_stage.png", dpi=140)
    plt.close()

    tr["cu1_appr_bin"] = pd.cut(tr.cu1_approved, [-1, 0, 2, 4, 6, 100], labels=["0", "1-2", "3-4", "5-6", "7+"])
    ap = tr.groupby("cu1_appr_bin", observed=False)[P.TARGET_BIN].agg(["size", "mean"])
    ap["mean"] = (ap["mean"] * 100).round(1)
    add("\nTỷ lệ Dropout theo số môn đậu kỳ 1:\n" + ap.to_string())

    # F. Rủi ro rò rỉ theo thời gian & G. Nhiễu lớp Enrolled (train)
    add("\n" + "=" * 70 + "\nF. RỦI RO RÒ RỈ THEO THỜI GIAN (tập train)\n" + "=" * 70)
    dr, gr = tr[tr[P.TARGET_COL] == "Dropout"], tr[tr[P.TARGET_COL] == "Graduate"]
    add(f"[Kỳ 2] SV Dropout có cu2_approved=0: {(dr.cu2_approved == 0).mean() * 100:.1f}% (Graduate: {(gr.cu2_approved == 0).mean() * 100:.1f}%)")
    add(f"[Kỳ 2] SV Dropout có cu2_evaluations=0: {(dr.cu2_evaluations == 0).mean() * 100:.1f}%; median cu2_grade = {dr.cu2_grade.median():.1f}")

    st_rows = []
    for nm, strict_flag, n_cols in (
        ("enroll (đầy đủ)", False, len(P.ENROLL_FEATURES)),
        ("enroll STRICT (bỏ debtor, tuition_up_to_date)", True, len(P.STAGE_FEATURES_STRICT["enroll"])),
    ):
        Xa, ya = P.load_split("enroll", "train", strict=strict_flag)
        Xb, yb = P.load_split("enroll", "val", strict=strict_flag)
        m = Pipeline([
            ("pre", P.build_preprocessor("enroll", "tree", strict=strict_flag)),
            ("clf", RandomForestClassifier(300, class_weight="balanced", min_samples_leaf=3, random_state=P.SEED, n_jobs=-1)),
        ]).fit(Xa, ya)
        pr = m.predict_proba(Xb)[:, 1]
        st_rows.append((nm, n_cols, round(recall_score(yb, (pr >= 0.5).astype(int)), 3), round(average_precision_score(yb, pr), 3)))
    st = pd.DataFrame(st_rows, columns=["bo_dac_trung_nhap_hoc", "n_feat", "Recall_Dropout", "PR_AUC"])
    st.to_csv(TAB / "enroll_strict_vs_full_VAL.csv", index=False, encoding="utf-8-sig")
    add("\nẢnh hưởng 2 biến tài chính ở mốc nhập học (RF, val):\n" + st.to_string(index=False))

    tu0 = tr[tr.tuition_up_to_date == 0]
    add(f"-> tuition_up_to_date=0: {tu0[P.TARGET_BIN].mean() * 100:.1f}% Dropout (n={len(tu0)} trên train).")

    add("\n" + "=" * 70 + "\nG. LỚP 'ENROLLED' (đang học, kết quả chưa rõ)\n" + "=" * 70)
    mid = tr.groupby(P.TARGET_COL)[["cu1_approved", "cu2_approved", "cu1_grade", "cu2_grade", "age_at_enrollment"]].mean().round(2).reindex(P.CLASS_ORDER)
    add(mid.to_string())

    (OUT / "eda_findings.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[eda] OK -> {OUT} (7 PNG, 14 CSV, eda_findings.txt)")


if __name__ == "__main__":
    main()
