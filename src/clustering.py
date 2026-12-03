"""
clustering.py - Phân cụm & Xây dựng Chân dung Sinh viên (Người 2 - Dũng).
Chạy: python src/clustering.py

Phương pháp: K-Prototypes (chính, dữ liệu hỗn hợp) + đối chứng K-Means (thuần số) & Hierarchical-Gower.
Chống rò rỉ: mọi phép biến đổi (log1p, StandardScaler, mô hình, PCA, đặt tên cụm) CHỈ fit trên TRAIN;
val/test chỉ dự đoán ngoài mẫu. Cụm dùng đặc trưng mốc `sem2` -> KHÔNG join vào mô hình `enroll`/`sem1`.
"""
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
from kmodes.kprototypes import KPrototypes
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as P

for _w in (FutureWarning, UserWarning):
    warnings.filterwarnings("ignore", category=_w)
sns.set_theme(style="whitegrid", font_scale=0.92)

# ----------------------------------------------------------------------------
# 0. CẤU HÌNH & CHỌN ĐẶC TRƯNG (loại biến vĩ mô theo khóa & biến gần hằng số)
# ----------------------------------------------------------------------------
OUT_DIR = P.ROOT / "reports" / "clustering"
TAB_DIR = OUT_DIR / "tables"
CLUSTERS_OUT = P.PROC_DIR / "student_clusters.csv"

DROP_MACRO = ("unemployment_rate", "inflation_rate", "gdp")
DROP_CONST_CAT = ("nationality", "special_needs", "international")
NUM_COLS = [c for c in P.NUMERIC_COLS + P.ORDINAL_COLS if c not in DROP_MACRO]
NOM_COLS = [c for c in P.NOMINAL_COLS if c not in DROP_CONST_CAT]
BIN_COLS = [c for c in P.BINARY_COLS if c not in DROP_CONST_CAT] + ["no_cu_record"]
CAT_COLS = NOM_COLS + BIN_COLS

K_RANGE, BEST_K = range(2, 9), 6
KP_GAMMA, KP_INIT, KP_N_INIT, SKEW_THRES = 1.0, "Huang", 10, 1.5


# ----------------------------------------------------------------------------
# 1. TIỀN XỬ LÝ & MA TRẬN KHOẢNG CÁCH
# ----------------------------------------------------------------------------
def select_skewed_cols(df_tr: pd.DataFrame) -> list[str]:
    """Chọn cột số lệch phải > 1.5 trên TRAIN (bỏ biến thứ tự, giữ đối xứng cặp cu1/cu2)."""
    skewed = set()
    for c in NUM_COLS:
        if c not in P.ORDINAL_COLS and df_tr[c].min() >= 0 and float(df_tr[c].skew()) > SKEW_THRES:
            skewed.add(c)
            if c.startswith(("cu1_", "cu2_")):
                peer = ("cu2_" if c.startswith("cu1_") else "cu1_") + c[4:]
                if peer in NUM_COLS and df_tr[peer].min() >= 0:
                    skewed.add(peer)
    return [c for c in NUM_COLS if c in skewed]


def compute_distances(X_num_raw: np.ndarray, X_num_sc: np.ndarray, X_cat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính ma trận khoảng cách Gower (cộng từng cột để tiết kiệm RAM) & khoảng cách K-Prototypes."""
    n, p = X_num_raw.shape[0], X_num_raw.shape[1] + X_cat.shape[1]
    mins = X_num_raw.min(axis=0)
    rng = X_num_raw.max(axis=0) - mins
    rng[rng == 0] = 1.0
    num_01 = (X_num_raw - mins) / rng

    D_gow = np.zeros((n, n), dtype=np.float64)
    D_kp_sq = squareform(pdist(X_num_sc, metric="sqeuclidean"))
    for j in range(num_01.shape[1]):
        D_gow += np.abs(num_01[:, j : j + 1] - num_01[:, j : j + 1].T)
    for j in range(X_cat.shape[1]):
        diff = X_cat[:, j : j + 1] != X_cat[:, j : j + 1].T
        D_gow += diff
        D_kp_sq += KP_GAMMA * diff

    D_gow /= p
    np.fill_diagonal(D_gow, 0.0)
    np.fill_diagonal(D_kp_sq, 0.0)
    return D_gow, np.sqrt(D_kp_sq)


def remap_by_dropout(labels: np.ndarray, y_bin: np.ndarray) -> dict[int, int]:
    """Đánh số lại cụm theo tỷ lệ Dropout giảm dần (0 = rủi ro cao nhất)."""
    rates = {int(c): float(y_bin[labels == c].mean()) for c in np.unique(labels)}
    return {old: new for new, old in enumerate(sorted(rates, key=lambda c: (-rates[c], c)))}


# ----------------------------------------------------------------------------
# 2. ĐÁNH GIÁ K=2..8 & ĐẶT TÊN CHÂN DUNG ĐỘNG
# ----------------------------------------------------------------------------
def evaluate_k_grid(X_num_sc: np.ndarray, X_mix: np.ndarray, cat_idx: list[int],
                    D_gow: np.ndarray, D_kp: np.ndarray, y_tr: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Chạy K=2..8 cho K-Prototypes, K-Means và Hierarchical-Gower trên tập TRAIN."""
    Z_comp = linkage(squareform(D_gow), method="complete")
    Z_avg = linkage(squareform(D_gow), method="average")
    rows, art = [], {"Z_complete": Z_comp}

    def add_row(method: str, k: int, lbl: np.ndarray, sil_nat: float, cost=np.nan, sil_euc=np.nan):
        sz = np.bincount(lbl, minlength=k)
        dr = [float(y_tr[lbl == c].mean() * 100) for c in range(k) if (lbl == c).any()]
        rows.append({
            "method": method, "K": k,
            "objective_cost": round(float(cost), 2) if not np.isnan(cost) else np.nan,
            "silhouette_native": round(float(sil_nat), 4),
            "silhouette_gower": round(float(silhouette_score(D_gow, lbl, metric="precomputed")), 4),
            "silhouette_euclidean": round(float(sil_euc), 4) if not np.isnan(sil_euc) else np.nan,
            "min_cluster_size": int(sz.min()), "max_cluster_size": int(sz.max()),
            "dropout_spread_pp": round(max(dr) - min(dr), 1),
        })

    for k in K_RANGE:
        kp = KPrototypes(n_clusters=k, gamma=KP_GAMMA, init=KP_INIT, n_init=KP_N_INIT, random_state=P.SEED, n_jobs=-1)
        lbl_kp = kp.fit_predict(X_mix, categorical=cat_idx)
        add_row("K-Prototypes", k, lbl_kp, silhouette_score(D_kp, lbl_kp, metric="precomputed"),
                kp.cost_, silhouette_score(X_num_sc, lbl_kp))

        km = KMeans(n_clusters=k, n_init=20, random_state=P.SEED).fit(X_num_sc)
        sil_km = silhouette_score(X_num_sc, km.labels_)
        add_row("K-Means (numeric)", k, km.labels_, sil_km, km.inertia_, sil_km)

        if k == BEST_K:
            art.update({"kp_best": kp, "kp_labels": lbl_kp, "km_best": km, "km_labels": km.labels_})

        for name, Z in [("Hierarchical-Gower (complete)", Z_comp), ("Hierarchical-Gower (average)", Z_avg)]:
            lbl_hc = fcluster(Z, t=k, criterion="maxclust") - 1
            add_row(name, k, lbl_hc, silhouette_score(D_gow, lbl_hc, metric="precomputed"))

    return pd.DataFrame(rows), art


def resolve_personas(tr_df: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Gán tên và mô tả chân dung dựa theo chữ ký đặc trưng thực tế trên TRAIN."""
    meta, used = {}, set()
    grp = tr_df.groupby("cluster_id").mean(numeric_only=True)
    max_late, max_debt = (1.0 - grp["tuition_up_to_date"]).max(), grp["debtor"].max()

    for cid, m in grp.iterrows():
        anim_pct = (tr_df.loc[tr_df["cluster_id"] == cid, "course"] == 2).mean() * 100
        late = 1.0 - m["tuition_up_to_date"]
        if m["no_cu_record"] >= 0.90:
            key, name = "no_cu", "Animation thiếu dữ liệu môn học (enrolled=0)"
            desc = f"{anim_pct:.0f}% ngành Animation chưa ghi nhận tín chỉ kỳ 1-2 (enrolled=0), đầu vào TB {m['admission_grade']:.1f}, xa nhà {m['displaced']*100:.0f}%"
        elif m["cu1_approved"] < 1.5:
            key, name = "crisis", "Khủng hoảng học lực & tài chính sớm"
            pk = " cao nhất" if (late >= max_late - 1e-9 and m["debtor"] >= max_debt - 1e-9) else ""
            desc = f"Hầu như không đậu môn (TB {m['cu1_approved']:.1f} kỳ 1, {m['cu2_approved']:.1f} kỳ 2), chậm học phí ({late*100:.1f}%) & nợ ({m['debtor']*100:.1f}%){pk}"
        elif m["cu1_without_eval"] >= 0.8 or m["cu2_without_eval"] >= 0.8:
            key, name = "no_eval", "Bỏ thi / vắng đánh giá nhiều môn"
            desc = f"Vắng đánh giá rất cao (TB {m['cu1_without_eval']:.1f}-{m['cu2_without_eval']:.1f} môn/kỳ), điểm TB {m['cu1_grade']:.1f}, chậm học phí {late*100:.1f}%"
        elif m["cu1_credited"] >= 3.0:
            key, name = "transfer", "Chuyển ngành / miễn giảm tín chỉ"
            desc = f"Miễn giảm nhiều tín chỉ (TB {m['cu1_credited']:.1f} môn), tuổi TB ~{m['age_at_enrollment']:.1f}, học tối {(1-m['attendance'])*100:.0f}%"
        elif m["displaced"] < 0.5 and m["admission_grade"] >= 130.0:
            key, name = "local_hi", "Đầu vào cao & ổn định (chủ yếu tại chỗ)"
            desc = f"Đầu vào cao (TB {m['admission_grade']:.1f}), tuổi TB ~{m['age_at_enrollment']:.1f}, tại chỗ {(1-m['displaced'])*100:.0f}%, điểm TB {m['cu1_grade']:.1f}/20"
        else:
            key, name = "young_disp", "Sinh viên trẻ xa nhà ổn định"
            desc = f"Tuổi TB ~{m['age_at_enrollment']:.1f}, xa nhà {m['displaced']*100:.0f}%, ban ngày {m['attendance']*100:.0f}%, học bổng {m['scholarship_holder']*100:.0f}%"

        if key in used:
            raise ValueError(f"Chân dung '{key}' bị trùng giữa các cụm.")
        used.add(key)
        meta[int(cid)] = (name, desc)
    return meta


def build_persona_tables(df_all: pd.DataFrame, meta: dict[int, tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo bảng hồ sơ số/nhị phân (target chỉ tính trên TRAIN) và top 3 danh mục mỗi cụm."""
    tr = df_all[df_all["split"] == "train"]
    cids = sorted(meta)
    num_cols = [
        "age_at_enrollment", "admission_grade", "previous_qualification_grade", "application_order",
        "cu1_credited", "cu1_enrolled", "cu1_evaluations", "cu1_approved", "cu1_grade", "cu1_without_eval",
        "cu2_credited", "cu2_enrolled", "cu2_evaluations", "cu2_approved", "cu2_grade", "cu2_without_eval",
    ]
    bin_map = {
        "tuition_up_to_date": "tuition_up_to_date_pct", "debtor": "debtor_pct",
        "scholarship_holder": "scholarship_holder_pct", "attendance": "daytime_attendance_pct",
        "gender": "male_pct", "displaced": "displaced_pct", "no_cu_record": "no_cu_record_pct",
    }

    t_pct = (pd.crosstab(tr["cluster_id"], tr[P.TARGET_COL], normalize="index").reindex(cids)[P.CLASS_ORDER] * 100).round(1)
    n_tr, n_all = tr["cluster_id"].value_counts().reindex(cids), df_all["cluster_id"].value_counts().reindex(cids)
    prof = pd.DataFrame({
        "cluster_id": cids,
        "persona_name": [meta[c][0] for c in cids],
        "description": [meta[c][1] for c in cids],
        "n_train": n_tr.values, "pct_train": (n_tr.values / len(tr) * 100).round(1),
        "n_all": n_all.values, "pct_all": (n_all.values / len(df_all) * 100).round(1),
        "dropout_pct_train": t_pct["Dropout"].values,
        "enrolled_pct_train": t_pct["Enrolled"].values,
        "graduate_pct_train": t_pct["Graduate"].values,
    })
    means_num = tr.groupby("cluster_id")[num_cols].mean().reindex(cids).round(2).add_suffix("_mean").reset_index(drop=True)
    means_bin = (tr.groupby("cluster_id")[list(bin_map)].mean().reindex(cids) * 100).round(1).rename(columns=bin_map).reset_index(drop=True)
    grade_zero = pd.DataFrame({
        "cu1_grade0_pct": [(tr.loc[tr["cluster_id"] == c, "cu1_grade"] == 0).mean() * 100 for c in cids],
        "cu1_grade_pos_mean": [tr.loc[(tr["cluster_id"] == c) & (tr["cu1_grade"] > 0), "cu1_grade"].mean() for c in cids],
        "cu2_grade0_pct": [(tr.loc[tr["cluster_id"] == c, "cu2_grade"] == 0).mean() * 100 for c in cids],
        "cu2_grade_pos_mean": [tr.loc[(tr["cluster_id"] == c) & (tr["cu2_grade"] > 0), "cu2_grade"].mean() for c in cids],
    }).round({"cu1_grade0_pct": 1, "cu1_grade_pos_mean": 2, "cu2_grade0_pct": 1, "cu2_grade_pos_mean": 2})
    prof = pd.concat([prof, means_num, grade_zero, means_bin], axis=1)

    lmaps = {"course": P.COURSE_LABELS, "application_mode": P.APPLICATION_MODE_LABELS, "marital_status": P.MARITAL_LABELS}
    cat_rows = [
        {"cluster_id": c, "persona_name": meta[c][0], "feature": col,
         "top3_categories_train": "; ".join(f"{mp.get(int(k), k)} ({v*100:.1f}%)" for k, v in tr.loc[tr["cluster_id"] == c, col].value_counts(normalize=True).head(3).items())}
        for c in cids for col, mp in lmaps.items()
    ]
    return prof, pd.DataFrame(cat_rows)


# ----------------------------------------------------------------------------
# 3. XUẤT BỘ 6 BIỂU ĐỒ
# ----------------------------------------------------------------------------
def save_fig(fname: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT_DIR / fname, dpi=140)
    plt.close()


def plot_all(k_df: pd.DataFrame, Z_comp: np.ndarray, agree: dict[str, pd.DataFrame],
             df: pd.DataFrame, meta: dict[int, tuple[str, str]], X_pca: np.ndarray, pca_var: np.ndarray) -> None:
    cids = sorted(meta)

    # 01. Elbow (% Cost còn lại so với K=2) & Silhouette chung thước đo Gower
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.5))
    kp, km = k_df[k_df["method"] == "K-Prototypes"], k_df[k_df["method"] == "K-Means (numeric)"]
    ax[0].plot(kp["K"], kp["objective_cost"] / kp["objective_cost"].iloc[0] * 100, "o-", color="#d1495b", label="K-Prototypes Cost (% so với K=2)")
    ax[0].plot(km["K"], km["objective_cost"] / km["objective_cost"].iloc[0] * 100, "s--", color="#00798c", label="K-Means Inertia (% so với K=2)")
    ax[0].axvline(BEST_K, color="gray", ls=":", lw=1.2, label=f"Chọn K={BEST_K} (nghiệp vụ)")
    ax[0].set(title="Độ giảm Cost/Inertia chuẩn hóa theo K=2 (train)", xlabel="Số cụm K", ylabel="% Cost còn lại (K=2 = 100%)")
    ax[0].legend(loc="upper right", fontsize=8)

    styles = [
        ("K-Prototypes", "K-Prototypes", "#d1495b", "o-", 1.0),
        ("K-Means (numeric)", "K-Means (thuần số)", "#00798c", "s--", 1.0),
        ("Hierarchical-Gower (complete)", "Hierarchical-Gower (complete)", "#edae49", "^-.", 1.0),
        ("Hierarchical-Gower (average)", "HC-Gower average (suy biến min=1)", "#8d99ae", "x:", 0.55),
    ]
    for m, lbl, col, mk, alp in styles:
        sub = k_df[k_df["method"] == m]
        ax[1].plot(sub["K"], sub["silhouette_gower"], mk, color=col, alpha=alp, label=lbl)
    ax[1].axvline(BEST_K, color="gray", ls=":", lw=1.2)
    ax[1].set(title="Silhouette Score trên cùng thước đo Gower (train)", xlabel="Số cụm K", ylabel="Silhouette (Gower)")
    ax[1].legend(fontsize=7.8, loc="upper right")
    save_fig("01_k_selection_elbow_silhouette.png")

    # 02. Dendrogram Gower
    plt.figure(figsize=(10.5, 4.3))
    dendrogram(Z_comp, truncate_mode="lastp", p=25, leaf_rotation=45, leaf_font_size=8, show_contracted=True)
    plt.title("Dendrogram Hierarchical Clustering (Gower Distance, Complete Linkage - 25 nhánh cuối)")
    plt.xlabel("Nhánh cụm (số mẫu trong ngoặc)"); plt.ylabel("Khoảng cách Gower")
    save_fig("02_gower_dendrogram.png")

    # 03. Heatmap tương đồng giữa 3 phương pháp
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.5))
    for i, (key, title, xlab, cmap) in enumerate([
        ("kp_vs_km", f"Đối chiếu K-Prototypes vs K-Means (train, K={BEST_K})", "K-Means cluster (giảm dần Dropout)", "YlGnBu"),
        ("kp_vs_hc", f"Đối chiếu K-Prototypes vs Hierarchical+Gower (train, K={BEST_K})", "Hierarchical+Gower cluster (giảm dần Dropout)", "YlOrRd"),
    ]):
        sns.heatmap(agree[key], annot=True, fmt="d", cmap=cmap, ax=ax[i])
        ax[i].set(title=title, xlabel=xlab, ylabel="K-Prototypes cluster_id (giảm dần Dropout)")
    save_fig("03_method_agreement_heatmap.png")

    # 04. Cơ cấu Target & độ ổn định Train/Val/Test
    tr = df[df["split"] == "train"]
    base = float(tr[P.TARGET_BIN].mean() * 100)
    fig, ax = plt.subplots(1, 2, figsize=(13.8, 5.2))
    ct = pd.crosstab(tr["cluster_id"], tr[P.TARGET_COL], normalize="index").reindex(cids)[P.CLASS_ORDER] * 100
    cnt = tr.groupby("cluster_id").size()
    ct.index = [f"C{c}: {meta[c][0]}\n(n={cnt.get(c, 0)})" for c in cids]
    ct.plot(kind="barh", stacked=True, color=["#d1495b", "#edae49", "#00798c"], ax=ax[0])
    ax[0].invert_yaxis(); ax[0].set_xlim(0, 100); ax[0].set_xlabel("Tỷ lệ (%) trên tập train")
    ax[0].set_title("Cơ cấu Dropout / Enrolled / Graduate theo từng chân dung", pad=26)
    ax[0].legend(title=None, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=False, fontsize=8.5)
    for i, v in enumerate(ct["Dropout"]):
        ax[0].text(max(v / 2, 4.0), i, f"{v:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=8)

    df_tv = df[df["split"].isin(["train", "val"])]
    stab = df_tv.groupby(["cluster_id", "split"])[P.TARGET_BIN].mean().mul(100).reset_index(name="dropout_pct")
    stab["lbl"] = stab["cluster_id"].map(lambda c: f"C{c}")
    sns.barplot(data=stab, x="lbl", y="dropout_pct", hue="split", order=[f"C{c}" for c in cids],
                hue_order=["train", "val"], palette=["#264653", "#2a9d8f"], ax=ax[1])
    ax[1].axhline(base, color="#d1495b", ls="--", lw=1.1, label=f"Nền train ({base:.1f}%)")
    ax[1].set(xlabel="Cụm (cluster_id)", ylabel="Tỷ lệ Dropout (%)")
    ax[1].set_title("Độ ổn định tỷ lệ Dropout giữa Train / Val (không mở Test)", pad=26)
    ax[1].legend(fontsize=8, loc="upper right")
    save_fig("04_persona_risk_and_stability.png")

    # 05. Heatmap Z-score đặc trưng chân dung
    hcols = ["age_at_enrollment", "admission_grade", "cu1_credited", "cu1_enrolled", "cu1_approved", "cu1_grade",
             "cu1_without_eval", "cu2_approved", "cu2_grade", "cu2_without_eval", "no_cu_record",
             "tuition_up_to_date", "debtor", "scholarship_holder", "attendance", "gender", "displaced"]
    z = (tr[hcols] - tr[hcols].mean()) / tr[hcols].std().replace(0, 1.0)
    hm = z.assign(cluster_id=tr["cluster_id"]).groupby("cluster_id")[hcols].mean().reindex(cids)
    hm.index = [f"C{c}: {meta[c][0]} ({tr.loc[tr.cluster_id == c, P.TARGET_BIN].mean()*100:.1f}% Drop)" for c in cids]
    plt.figure(figsize=(14.0, 5.2))
    sns.heatmap(hm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1.8, vmax=1.8, linewidths=0.4)
    plt.title(f"Hồ sơ đặc trưng chuẩn hóa (Z-score trên train) của {len(cids)} nhóm chân dung sinh viên")
    plt.xticks(rotation=30, ha="right", fontsize=8.3); plt.yticks(fontsize=8.3)
    save_fig("05_persona_feature_heatmap.png")

    # 06. Chiếu PCA (PC1-PC2, PC1-PC3 làm rõ C4 vs C5, và Target)
    tr_m = (df["split"] == "train").values
    fig, ax = plt.subplots(1, 3, figsize=(16.8, 4.8))
    pal_c = ["#d1495b", "#e76f51", "#8d5b4c", "#edae49", "#3b528b", "#2a9d8f"]
    for i, c in enumerate(cids):
        m = tr_m & (df["cluster_id"].values == c)
        ax[0].scatter(X_pca[m, 0], X_pca[m, 1], s=10, alpha=0.45, color=pal_c[i % len(pal_c)], label=f"C{c}: {meta[c][0]}")
        ax[1].scatter(X_pca[m, 0], X_pca[m, 2], s=10, alpha=0.45, color=pal_c[i % len(pal_c)])
    ax[0].set(title=f"PC1 vs PC2 theo cluster (tổng {pca_var[:2].sum()*100:.1f}%)", xlabel=f"PC1 ({pca_var[0]*100:.1f}%)", ylabel=f"PC2 ({pca_var[1]*100:.1f}%)")
    hi_c = next((f"C{c}" for c, (nm, _) in meta.items() if "Đầu vào cao" in nm), None)
    disp_c = next((f"C{c}" for c, (nm, _) in meta.items() if "xa nhà" in nm), None)
    pc13_title = f"PC1 vs PC3 (tách {hi_c} đầu vào cao & {disp_c})" if (hi_c and disp_c) else "PC1 vs PC3 theo cluster"
    ax[1].set(title=pc13_title, xlabel=f"PC1 ({pca_var[0]*100:.1f}%)", ylabel=f"PC3 ({pca_var[2]*100:.1f}%)")
    ax[0].legend(fontsize=6.8, markerscale=1.6, loc="best")
    for t_lbl, col in [("Dropout", "#d1495b"), ("Enrolled", "#edae49"), ("Graduate", "#00798c")]:
        m = tr_m & (df[P.TARGET_COL].values == t_lbl)
        ax[2].scatter(X_pca[m, 0], X_pca[m, 1], s=10, alpha=0.45, color=col, label=t_lbl)
    ax[2].set(title="PC1 vs PC2 theo Target (train)", xlabel="PC1", ylabel="PC2")
    ax[2].legend(fontsize=8, markerscale=1.6)
    save_fig("06_clusters_pca_2d.png")


# ----------------------------------------------------------------------------
# 4. LUỒNG CHÍNH
# ----------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True); TAB_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    def log(*a): s = " ".join(str(x) for x in a); print(s); lines.append(s)

    splits_path = P.PROC_DIR / "splits.csv"
    if not splits_path.exists():
        raise FileNotFoundError(f"Chưa có {splits_path}. Hãy chạy trước: python src/make_splits.py")
    df = P.load_clean().merge(pd.read_csv(splits_path), on=P.ID_COL)
    df["no_cu_record"] = ((df["cu1_enrolled"] == 0) & (df["cu2_enrolled"] == 0)).astype(int)
    tr_mask = (df["split"] == "train").values
    df_tr = df[tr_mask].reset_index(drop=True)

    # Tiền xử lý chỉ fit trên TRAIN: log1p đối xứng -> StandardScaler
    skew_cols = select_skewed_cols(df_tr)
    df_tf = df.copy()
    for c in skew_cols:
        df_tf[c] = np.log1p(df_tf[c].to_numpy(dtype=np.float64))

    scaler = StandardScaler().fit(df_tf.loc[tr_mask, NUM_COLS].to_numpy(dtype=np.float64))
    X_num_all = scaler.transform(df_tf[NUM_COLS].to_numpy(dtype=np.float64))
    X_cat_all = df_tf[CAT_COLS].to_numpy(dtype=np.int32)
    X_mix_all = np.hstack([X_num_all.astype(object), X_cat_all.astype(object)])
    cat_idx = list(range(len(NUM_COLS), len(NUM_COLS) + len(CAT_COLS)))

    D_gow_tr, D_kp_tr = compute_distances(df_tf.loc[tr_mask, NUM_COLS].to_numpy(dtype=np.float64), X_num_all[tr_mask], X_cat_all[tr_mask])
    y_tr_bin = df_tr[P.TARGET_BIN].to_numpy()
    train_base = float(y_tr_bin.mean() * 100)

    log("=" * 76 + "\n0. TIỀN XỬ LÝ PHÂN CỤM (CHỈ FIT TRÊN TRAIN, SÀNG LỌC NHIỄU & LOG1P ĐỐI XỨNG)\n" + "=" * 76)
    log(f"- Tổng mẫu: {len(df)} (train={len(df_tr)}, val={(df['split']=='val').sum()}, test={(df['split']=='test').sum()})")
    log(f"- Đặc trưng dùng: {len(NUM_COLS)} số/thứ tự + {len(CAT_COLS)} danh mục/nhị phân (loại vĩ mô {list(DROP_MACRO)} & hằng số {list(DROP_CONST_CAT)}).")
    log(f"- Thiếu ẩn (no_cu_record=1): {int(df['no_cu_record'].sum())} SV (train={int(df_tr['no_cu_record'].sum())}), 100% Animation.")
    log(f"- Cột log1p đối xứng: {skew_cols}\n- Cảnh báo: cụm dùng đặc trưng `sem2` -> KHÔNG join vào bài toán `enroll`/`sem1`.")

    # Đánh giá K=2..8 trên TRAIN
    log("\n" + "=" * 76 + f"\n1. CHỌN SỐ CỤM & ĐỐI CHỨNG THUẬT TOÁN (TRAIN, n={len(df_tr)})\n" + "=" * 76)
    k_df, art = evaluate_k_grid(X_num_all[tr_mask], X_mix_all[tr_mask], cat_idx, D_gow_tr, D_kp_tr, y_tr_bin)
    k_df.to_csv(TAB_DIR / "k_selection_metrics.csv", index=False, encoding="utf-8-sig")
    log(k_df.to_string(index=False))

    # Gán cụm K=6 (giữ nguyên nhãn fit trên train, chỉ predict ngoài mẫu cho val/test), kiểm tra seed=99 & đối chiếu K-Means / HC-Gower
    kp_best, kp_tr_raw = art["kp_best"], art["kp_labels"]
    kp_alt = KPrototypes(n_clusters=BEST_K, gamma=KP_GAMMA, init=KP_INIT, n_init=KP_N_INIT, random_state=99, n_jobs=-1).fit_predict(X_mix_all[tr_mask], categorical=cat_idx)
    kp_raw_all = np.empty(len(df), dtype=int)
    kp_raw_all[tr_mask] = kp_tr_raw
    kp_raw_all[~tr_mask] = kp_best.predict(X_mix_all[~tr_mask], categorical=cat_idx)
    df["cluster_id"] = pd.Series(kp_raw_all).map(remap_by_dropout(kp_tr_raw, y_tr_bin)).astype(int).values
    meta = resolve_personas(df[tr_mask])
    df["persona_name"] = df["cluster_id"].map(lambda c: meta[c][0])

    km_best, km_tr_raw = art["km_best"], art["km_labels"]
    km_raw_all = np.empty(len(df), dtype=int)
    km_raw_all[tr_mask] = km_tr_raw
    km_raw_all[~tr_mask] = km_best.predict(X_num_all[~tr_mask])
    df["kmeans_cluster_id"] = pd.Series(km_raw_all).map(remap_by_dropout(km_tr_raw, y_tr_bin)).astype(int).values
    hc_tr_raw = fcluster(art["Z_complete"], t=BEST_K, criterion="maxclust") - 1
    hc_tr_id = pd.Series(hc_tr_raw).map(remap_by_dropout(hc_tr_raw, y_tr_bin)).astype(int).to_numpy()
    kp_tr_id, km_tr_id = df.loc[tr_mask, "cluster_id"].to_numpy(), df.loc[tr_mask, "kmeans_cluster_id"].to_numpy()

    pairs = [
        ("K-Prototypes (seed=42) vs K-Prototypes (seed=99)", kp_tr_raw, kp_alt),
        ("K-Prototypes vs K-Means (numeric)", kp_tr_id, km_tr_id),
        ("K-Prototypes vs Hierarchical-Gower (complete)", kp_tr_id, hc_tr_id),
        ("K-Means (numeric) vs Hierarchical-Gower (complete)", km_tr_id, hc_tr_id),
    ]
    comp_df = pd.DataFrame([
        {"pair": name, "ARI_train": round(adjusted_rand_score(a, b), 4), "NMI_train": round(normalized_mutual_info_score(a, b), 4)}
        for name, a, b in pairs
    ])
    comp_df.to_csv(TAB_DIR / f"method_comparison_k{BEST_K}.csv", index=False, encoding="utf-8-sig")
    log("\n" + "=" * 76 + f"\n2. ĐỘ ỔN ĐỊNH & TƯƠNG ĐỒNG Ở K={BEST_K} (TRAIN)\n" + "=" * 76 + "\n" + comp_df.to_string(index=False))

    # Kiểm tra tách sạch no_cu_record & cảnh báo nhóm mâu thuẫn với K-Means
    ct_tr = pd.crosstab(kp_tr_id, df.loc[tr_mask, "no_cu_record"])
    assert (ct_tr[1] > 0).sum() == 1 and int(ct_tr.loc[ct_tr[1] > 0, 0].iloc[0]) == 0
    ct_all = pd.crosstab(df["cluster_id"], df["no_cu_record"])
    log(f"\n[Kiểm tra thiếu ẩn] Tách sạch 100% trên toàn bộ {len(df)} SV: {(ct_all[1] > 0).sum() == 1 and int(ct_all.loc[ct_all[1] > 0, 0].iloc[0]) == 0}")

    safe_cids = [c for c in sorted(meta) if df.loc[tr_mask & (df["cluster_id"] == c), P.TARGET_BIN].mean() * 100 < train_base]
    blind = tr_mask & df["cluster_id"].isin(safe_cids) & (df["kmeans_cluster_id"] == 0)
    if blind.any():
        log(f"[Lưu ý XAI/Luật kết hợp] {int(blind.sum())} SV train thuộc cụm an toàn (K-Prototypes) nhưng rơi vào C0 (K-Means), Dropout = {df.loc[blind, P.TARGET_BIN].mean()*100:.1f}%.")

    # Độ ổn định qua splits (target chỉ xem trên train/val; test chỉ kiểm tra phân bổ kích thước cụm, không mở nhãn)
    stab_df = (df.groupby(["split", "cluster_id"]).size().reset_index(name="n")
               .assign(persona_name=lambda d: d["cluster_id"].map(lambda c: meta[c][0])))
    stab_df["pct_of_split"] = (stab_df["n"] / stab_df.groupby("split")["n"].transform("sum") * 100).round(1)
    tv_drop = (df[df["split"].isin(["train", "val"])].groupby(["split", "cluster_id"])[P.TARGET_BIN]
               .mean().mul(100).round(1).reset_index(name="dropout_pct"))
    stab_df = stab_df.merge(tv_drop, on=["split", "cluster_id"], how="left")
    stab_df = stab_df[["split", "cluster_id", "persona_name", "n", "pct_of_split", "dropout_pct"]]
    stab_df.to_csv(TAB_DIR / "cluster_stability_splits.csv", index=False, encoding="utf-8-sig")
    log("\n" + "=" * 76 + "\n3. ĐỘ ỔN ĐỊNH PHÂN BỔ CỤM (TRAIN/VAL/TEST) & DROPOUT (TRAIN/VAL)\n" + "=" * 76)
    log("Tỷ lệ kích thước cụm (%) trên từng tập (không dùng target):")
    log(stab_df.pivot(index=["cluster_id", "persona_name"], columns="split", values="pct_of_split")[["train", "val", "test"]].to_string())
    log("\nTỷ lệ Dropout (%) trên train vs val (giữ kín nhãn test theo Quy tắc 1):")
    log(stab_df[stab_df["split"].isin(["train", "val"])].pivot(index=["cluster_id", "persona_name"], columns="split", values="dropout_pct")[["train", "val"]].to_string())

    prof_df, cat_df = build_persona_tables(df, meta)
    prof_df.to_csv(TAB_DIR / "persona_profiles.csv", index=False, encoding="utf-8-sig")
    cat_df.to_csv(TAB_DIR / "persona_categorical_modes.csv", index=False, encoding="utf-8-sig")
    show = ["cluster_id", "persona_name", "n_train", "pct_train", "dropout_pct_train", "age_at_enrollment_mean",
            "admission_grade_mean", "cu1_credited_mean", "cu1_approved_mean", "cu1_grade_mean", "cu1_without_eval_mean",
            "cu2_approved_mean", "tuition_up_to_date_pct", "debtor_pct", "scholarship_holder_pct", "daytime_attendance_pct"]
    log("\n" + "=" * 76 + f"\n4. HỒ SƠ {len(meta)} CHÂN DUNG (TRAIN)\n" + "=" * 76 + "\n" + prof_df[show].to_string(index=False))
    log("\nPhân tách điểm bằng 0 (thiếu/chưa qua môn) vs trung bình khi grade > 0 (TRAIN):")
    log(prof_df[["cluster_id", "cu1_grade_mean", "cu1_grade0_pct", "cu1_grade_pos_mean", "cu2_grade_mean", "cu2_grade0_pct", "cu2_grade_pos_mean"]].to_string(index=False))
    log("\nTop danh mục đặc trưng:\n" + cat_df.to_string(index=False))

    # PCA 3D (fit trên train) & vẽ biểu đồ
    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.02, sparse_output=False)
    X_pca_in = np.hstack([X_num_all, ohe.fit(df_tf.loc[tr_mask, NOM_COLS]).transform(df_tf[NOM_COLS]), df_tf[BIN_COLS].to_numpy(dtype=np.float64)])
    pca = PCA(n_components=3, random_state=P.SEED).fit(X_pca_in[tr_mask])
    plot_all(k_df, art["Z_complete"], {"kp_vs_km": pd.crosstab(kp_tr_id, km_tr_id), "kp_vs_hc": pd.crosstab(kp_tr_id, hc_tr_id)},
             df, meta, pca.transform(X_pca_in), pca.explained_variance_ratio_)

    # Xuất file bàn giao
    df["feature_stage"] = "sem2"
    out_cols = [P.ID_COL, "split", "cluster_id", "persona_name", "kmeans_cluster_id", "no_cu_record", "feature_stage", P.TARGET_COL, P.TARGET_BIN]
    handoff = df[out_cols].sort_values(P.ID_COL).reset_index(drop=True)
    assert len(handoff) == len(df) and handoff[P.ID_COL].nunique() == len(df) and handoff["cluster_id"].isna().sum() == 0
    handoff.to_csv(CLUSTERS_OUT, index=False, encoding="utf-8-sig")

    log("\n" + "=" * 76 + "\n5. BÀN GIAO CHO NGƯỜI 3, 4 & 5\n" + "=" * 76)
    log(f"[OK] Đã lưu {CLUSTERS_OUT} ({len(handoff)} SV). Cụm rủi ro cao (> {train_base:.1f}%):")
    for _, r in prof_df[prof_df["dropout_pct_train"] > train_base].iterrows():
        log(f"   * cluster_id={int(r['cluster_id'])} ({r['persona_name']}): Dropout={r['dropout_pct_train']:.1f}% (n_train={int(r['n_train'])})")
    log("-> Lưu ý: Người 4 KHÔNG đưa `cluster_id` làm feature cho CV 5-fold trên train (vì cụm fit trên toàn train & xếp theo y_train); chỉ dùng cho Người 3 & Người 5 ở mốc `sem2`.")
    (OUT_DIR / "clustering_findings.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
