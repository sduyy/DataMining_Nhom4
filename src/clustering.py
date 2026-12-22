"""Phân cụm dữ liệu hỗn hợp (K-Prototypes K=6) và đối chứng K-Means / Hierarchical-Gower (chỉ fit trên train)."""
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

OUT_DIR = P.ROOT / "outputs" / "clustering"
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

# Từ điển nhãn UCI #697 cục bộ cho 5 biến học vấn/nghề nghiệp (chỉ phục vụ thống kê chân dung ở Phần 2)
QUALIFICATION_LABELS = {
    1: "Secondary education (12th yr)",
    2: "Higher ed - bachelor's degree",
    3: "Higher ed - degree",
    4: "Higher ed - master's",
    5: "Higher ed - doctorate",
    6: "Frequency of higher education",
    9: "12th yr of schooling - not completed",
    10: "11th yr of schooling - not completed",
    11: "7th year (old)",
    12: "Other - 11th yr of schooling",
    13: "2nd yr complementary high school",
    14: "10th yr of schooling",
    15: "10th yr of schooling - not completed",
    18: "General commerce course",
    19: "Basic ed 3rd cycle (9th-11th yr)",
    20: "Complementary high school course",
    22: "Technical-professional course",
    25: "Complementary high school - not concluded",
    26: "7th yr of schooling",
    27: "2nd cycle of general high school",
    29: "9th yr of schooling - not completed",
    30: "8th yr of schooling",
    31: "General admin & commerce course",
    33: "Supplementary accounting & admin",
    34: "Unknown",
    35: "Can't read or write",
    36: "Can read without 4th yr of schooling",
    37: "Basic ed 1st cycle (4th-5th yr)",
    38: "Basic ed 2nd cycle (6th-8th yr)",
    39: "Technological specialization course",
    40: "Higher ed - degree (1st cycle)",
    41: "Specialized higher studies course",
    42: "Professional higher technical course",
    43: "Higher ed - master (2nd cycle)",
    44: "Higher ed - doctorate (3rd cycle)",
}
OCCUPATION_LABELS = {
    0: "Student",
    1: "Legislative/executive directors & managers",
    2: "Intellectual & scientific specialists",
    3: "Intermediate level technicians",
    4: "Administrative staff",
    5: "Personal services, security & sellers",
    6: "Skilled agriculture/fisheries/forestry",
    7: "Skilled industry/construction/craftsmen",
    8: "Machine operators & assembly workers",
    9: "Unskilled workers",
    10: "Armed forces professions",
    90: "Other situation",
    99: "(blank)",
    101: "Armed forces officers",
    102: "Armed forces sergeants",
    103: "Other armed forces personnel",
    112: "Admin & commercial service directors",
    114: "Hotel, catering, trade & service directors",
    121: "Physical science/math/engineering specialists",
    122: "Health professionals",
    123: "Teachers",
    124: "Finance, accounting & admin specialists",
    125: "ICT specialists",
    131: "Science & engineering technicians",
    132: "Intermediate health technicians",
    134: "Legal, social, sports & cultural technicians",
    135: "ICT technicians",
    141: "Office workers, secretaries & data entry",
    143: "Data, accounting, stats & financial operators",
    144: "Other administrative support staff",
    151: "Personal service workers",
    152: "Sellers",
    153: "Personal care workers",
    154: "Protection & security services personnel",
    161: "Market-oriented skilled farmers",
    163: "Subsistence farmers, fishers & hunters",
    171: "Skilled construction workers (excl. electricians)",
    172: "Skilled metallurgy & metalworking workers",
    173: "Skilled printing, precision & craft workers",
    174: "Skilled electricity & electronics workers",
    175: "Food, woodworking, clothing & craft workers",
    181: "Fixed plant & machine operators",
    182: "Assembly workers",
    183: "Vehicle drivers & mobile equipment operators",
    191: "Cleaning workers",
    192: "Unskilled agriculture/fisheries/forestry",
    193: "Unskilled extractive/construction/manufacturing",
    194: "Meal preparation assistants",
    195: "Street vendors & street service providers",
}
NOMINAL_LABEL_MAPS = {
    "course": P.COURSE_LABELS,
    "application_mode": P.APPLICATION_MODE_LABELS,
    "marital_status": P.MARITAL_LABELS,
    "previous_qualification": QUALIFICATION_LABELS,
    "mother_qualification": QUALIFICATION_LABELS,
    "father_qualification": QUALIFICATION_LABELS,
    "mother_occupation": OCCUPATION_LABELS,
    "father_occupation": OCCUPATION_LABELS,
}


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


def compute_distances(X_num_tf: np.ndarray, X_num_sc: np.ndarray, X_cat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính ma trận khoảng cách Gower (X_num_tf đã log1p ở các cột lệch) & khoảng cách K-Prototypes."""
    n, p = X_num_tf.shape[0], X_num_tf.shape[1] + X_cat.shape[1]
    mins = X_num_tf.min(axis=0)
    rng = X_num_tf.max(axis=0) - mins
    rng[rng == 0] = 1.0
    num_01 = (X_num_tf - mins) / rng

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


def summarize_distance_weights(X_num_tf: np.ndarray, X_num_sc: np.ndarray, X_cat: np.ndarray) -> dict[str, float]:
    """Tính chính xác tỷ trọng đóng góp trung bình cặp (ngoài đường chéo) giữa nhóm số và danh mục trong O(n log n)."""
    n = X_num_tf.shape[0]
    mins = X_num_tf.min(axis=0)
    rng = X_num_tf.max(axis=0) - mins
    rng[rng == 0] = 1.0
    num_01 = (X_num_tf - mins) / rng
    coef = 2.0 * np.arange(n, dtype=np.float64) - (n - 1)
    denom = float(n * (n - 1))

    gow_num = sum(2.0 * float(np.dot(coef, np.sort(num_01[:, j]))) / denom for j in range(num_01.shape[1]))
    kp_num = sum(2.0 * float(np.var(X_num_sc[:, j], ddof=1)) for j in range(X_num_sc.shape[1]))
    cat_sum = 0.0
    for j in range(X_cat.shape[1]):
        _, cnts = np.unique(X_cat[:, j], return_counts=True)
        probs = cnts / n
        cat_sum += float((n / (n - 1)) * (1.0 - np.sum(probs * probs)))

    gow_cat = cat_sum
    kp_cat = KP_GAMMA * cat_sum
    gow_tot = gow_num + gow_cat
    kp_tot = kp_num + kp_cat
    return {
        "gow_num_pct": round(gow_num / gow_tot * 100.0, 1),
        "gow_cat_pct": round(gow_cat / gow_tot * 100.0, 1),
        "kp_num_pct": round(kp_num / kp_tot * 100.0, 1),
        "kp_cat_pct": round(kp_cat / kp_tot * 100.0, 1),
    }


def remap_by_dropout(labels: np.ndarray, y_bin: np.ndarray) -> dict[int, int]:
    """Đánh số lại cụm theo tỷ lệ Dropout giảm dần (0 = rủi ro cao nhất)."""
    rates = {int(c): float(y_bin[labels == c].mean()) for c in np.unique(labels)}
    return {old: new for new, old in enumerate(sorted(rates, key=lambda c: (-rates[c], c)))}


def evaluate_k_grid(X_num_sc: np.ndarray, X_mix: np.ndarray, cat_idx: list[int],
                    D_gow: np.ndarray, D_kp: np.ndarray, y_tr: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Chạy K=2..8 cho K-Prototypes, K-Means và Hierarchical-Gower trên tập TRAIN."""
    Z_comp = linkage(squareform(D_gow), method="complete")
    Z_avg = linkage(squareform(D_gow), method="average")
    rows, art = [], {"Z_complete": Z_comp, "kp_by_k": {}}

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
        if k in (3, 4, 5, 6):
            art["kp_by_k"][k] = lbl_kp

        km = KMeans(n_clusters=k, n_init=20, random_state=P.SEED).fit(X_num_sc)
        sil_km = silhouette_score(X_num_sc, km.labels_)
        add_row("K-Means (numeric)", k, km.labels_, sil_km, km.inertia_, sil_km)

        if k == BEST_K:
            art.update({"kp_best": kp, "kp_labels": lbl_kp, "km_best": km, "km_labels": km.labels_})

        for name, Z in [("Hierarchical-Gower (complete)", Z_comp), ("Hierarchical-Gower (average)", Z_avg)]:
            lbl_hc = fcluster(Z, t=k, criterion="maxclust") - 1
            add_row(name, k, lbl_hc, silhouette_score(D_gow, lbl_hc, metric="precomputed"),
                    sil_euc=silhouette_score(X_num_sc, lbl_hc))

    return pd.DataFrame(rows), art


def build_k_evolution_table(kp_by_k: dict[int, np.ndarray], kp6_id: np.ndarray,
                          meta: dict[int, tuple[str, str]], y_tr: np.ndarray) -> pd.DataFrame:
    """Truy vết diễn tiến tách cụm K-Prototypes từ K=3 đến K=6 đối chiếu sang các chân dung ở K=6 (train)."""
    n_tot = len(y_tr)
    evo_rows = []
    for k in (3, 4, 5, 6):
        if k not in kp_by_k:
            continue
        lbl_k = pd.Series(kp_by_k[k]).map(remap_by_dropout(kp_by_k[k], y_tr)).to_numpy(dtype=int)
        for c in range(k):
            mask = lbl_k == c
            n_c = int(mask.sum())
            vc = pd.Series(kp6_id[mask]).value_counts()
            mapped = sorted(
                [(int(cid), int(cnt), cnt / n_c * 100.0) for cid, cnt in vc.items() if cnt / n_c >= 0.10],
                key=lambda x: (-x[2], x[0]),
            )
            evo_rows.append({
                "K": k,
                "cluster_at_K": c,
                "n_train": n_c,
                "pct_train": round(n_c / n_tot * 100.0, 1),
                "dropout_pct_train": round(float(y_tr[mask].mean() * 100.0), 1),
                "mapped_k6_personas": "; ".join(f"C{cid} ({pct:.1f}%)" for cid, _, pct in mapped),
            })
    return pd.DataFrame(evo_rows)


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
            sub_c = tr_df.loc[tr_df["cluster_id"] == cid]
            g4_collapse_pct = ((sub_c["cu1_approved"] >= 4) & (sub_c["cu2_approved"] == 0)).mean() * 100
            desc = (f"Đa số rớt môn ngay từ kỳ 1 (TB {m['cu1_approved']:.1f} môn K1, {m['cu2_approved']:.1f} môn K2; "
                    f"hàm chứa ~{g4_collapse_pct:.1f}% ca gãy gánh K2 do phân cụm mốc sem2), "
                    f"chậm học phí ({late*100:.1f}%) & nợ ({m['debtor']*100:.1f}%){pk}")
        elif m["cu1_without_eval"] >= 0.8 or m["cu2_without_eval"] >= 0.8:
            key, name = "no_eval", "Bỏ thi / vắng đánh giá nhiều môn"
            sub_c = tr_df.loc[tr_df["cluster_id"] == cid]
            pos_g1 = sub_c.loc[sub_c["cu1_grade"] > 0, "cu1_grade"].mean()
            g0_pct = (sub_c["cu1_grade"] == 0).mean() * 100
            desc = (f"Vắng đánh giá rất cao (TB {m['cu1_without_eval']:.1f}-{m['cu2_without_eval']:.1f} môn/kỳ), "
                    f"điểm TB khi đậu {pos_g1:.1f}/20 ({g0_pct:.1f}% không qua môn K1), chậm học phí {late*100:.1f}%")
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
            key = f"{key}_{cid}"
            name = f"{name} (#{cid})"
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

    cat_rows = []
    for col, mp in NOMINAL_LABEL_MAPS.items():
        global_freq = tr[col].value_counts(normalize=True)
        for c in cids:
            sub_s = tr.loc[tr["cluster_id"] == c, col]
            n_c = len(sub_s)
            sub_vc = sub_s.value_counts()
            top_keys = sorted(
                sub_vc.index,
                key=lambda k: (-int(sub_vc[k]), -round(float((sub_vc[k] / n_c) / global_freq[k]), 8), int(k)),
            )[:3]
            cat_rows.append({
                "cluster_id": c,
                "persona_name": meta[c][0],
                "feature": col,
                "top3_categories_train": "; ".join(
                    f"{mp.get(int(k), f'code_{int(k)}')} ({sub_vc[k] / n_c * 100:.1f}%)" for k in top_keys
                ),
            })
    return prof, pd.DataFrame(cat_rows)


def save_fig(fname: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT_DIR / fname, dpi=140)
    plt.close()


def plot_all(k_df: pd.DataFrame, Z_comp: np.ndarray, agree: dict[str, pd.DataFrame],
             df: pd.DataFrame, meta: dict[int, tuple[str, str]], X_pca: np.ndarray,
             pca_var: np.ndarray, dw: dict[str, float]) -> None:
    cids = sorted(meta)

    # 01. Elbow (% Cost còn lại so với K=2), Silhouette không gian gốc & Silhouette Gower
    fig, ax = plt.subplots(1, 3, figsize=(17.0, 4.6))
    kp, km = k_df[k_df["method"] == "K-Prototypes"], k_df[k_df["method"] == "K-Means (numeric)"]
    ax[0].plot(kp["K"], kp["objective_cost"] / kp["objective_cost"].iloc[0] * 100, "o-", color="#d1495b", label="K-Prototypes Cost (% so với K=2)")
    ax[0].plot(km["K"], km["objective_cost"] / km["objective_cost"].iloc[0] * 100, "s--", color="#00798c", label="K-Means Inertia (% so với K=2)")
    ax[0].axvline(BEST_K, color="gray", ls=":", lw=1.2, label=f"Chọn K={BEST_K} (nghiệp vụ)")
    ax[0].set(title="Độ giảm Cost/Inertia chuẩn hóa theo K=2 (train)", xlabel="Số cụm K", ylabel="% Cost còn lại (K=2 = 100%)")
    ax[0].legend(loc="upper right", fontsize=7.8)

    styles = [
        ("K-Prototypes", "K-Prototypes", "#d1495b", "o-", 1.0),
        ("K-Means (numeric)", "K-Means (thuần số)", "#00798c", "s--", 1.0),
        ("Hierarchical-Gower (complete)", "Hierarchical-Gower (complete)", "#edae49", "^-.", 1.0),
        ("Hierarchical-Gower (average)", "HC-Gower average (suy biến min=1)", "#8d99ae", "x:", 0.55),
    ]
    for m, lbl, col, mk, alp in styles:
        sub = k_df[k_df["method"] == m]
        ax[1].plot(sub["K"], sub["silhouette_native"], mk, color=col, alpha=alp, label=lbl)
        ax[2].plot(sub["K"], sub["silhouette_gower"], mk, color=col, alpha=alp, label=lbl)
    ax[1].axvline(BEST_K, color="gray", ls=":", lw=1.2)
    ax[1].set(title="Silhouette trên không gian gốc từng thuật toán (train)", xlabel="Số cụm K", ylabel="Silhouette (thước đo gốc)")
    ax[1].legend(fontsize=7.4, loc="upper right")
    ax[2].axvline(BEST_K, color="gray", ls=":", lw=1.2)
    ax[2].set(title="Silhouette đối chứng trên thước đo Gower (train)", xlabel="Số cụm K",
              ylabel=f"Silhouette (Gower - ~{dw['gow_cat_pct']:.0f}% trọng số danh mục)")
    ax[2].legend(fontsize=7.4, loc="upper right")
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
    fig, ax_hm = plt.subplots(figsize=(14.2, 5.6))
    sns.heatmap(hm, annot=False, cmap="RdBu_r", center=0, vmin=-1.8, vmax=1.8, linewidths=0.4, ax=ax_hm)
    for r_idx, cid in enumerate(cids):
        is_anim_missing = meta[cid][0].startswith("Animation")
        for c_idx, col in enumerate(hcols):
            val = float(hm.iloc[r_idx, c_idx])
            txt = f"{val:.2f}*" if (is_anim_missing and col.startswith(("cu1_", "cu2_"))) else f"{val:.2f}"
            ax_hm.text(c_idx + 0.5, r_idx + 0.5, txt, ha="center", va="center",
                       color="white" if abs(val) >= 0.95 else "#1f2421", fontsize=8.2)
    ax_hm.set_title(f"Hồ sơ đặc trưng chuẩn hóa (Z-score trên train) của {len(cids)} nhóm chân dung sinh viên")
    plt.xticks(rotation=30, ha="right", fontsize=8.3)
    plt.yticks(fontsize=8.3)
    fig.text(
        0.5, 0.01,
        "(*) Cụm C2 (Animation enrolled=0) có 100% SV thiếu bản ghi môn học kỳ 1-2 (no_cu_record=1); "
        "Z-score âm ở cột điểm phản ánh mã 0 khuyết dữ liệu ẩn, không phải điểm thi 0/20.",
        ha="center", fontsize=8.2, style="italic", color="#333333",
    )
    plt.tight_layout(rect=[0, 0.035, 1, 1])
    plt.savefig(OUT_DIR / "05_persona_feature_heatmap.png", dpi=140)
    plt.close()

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
    ax[2].set(title="PC1 vs PC2 theo Target (train)", xlabel=f"PC1 ({pca_var[0]*100:.1f}%)", ylabel=f"PC2 ({pca_var[1]*100:.1f}%)")
    ax[2].legend(fontsize=8, markerscale=1.6)
    save_fig("06_clusters_pca_2d.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def add(*a) -> None:
        lines.append(" ".join(str(x) for x in a))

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

    X_num_tf_tr = df_tf.loc[tr_mask, NUM_COLS].to_numpy(dtype=np.float64)
    D_gow_tr, D_kp_tr = compute_distances(X_num_tf_tr, X_num_all[tr_mask], X_cat_all[tr_mask])
    dw = summarize_distance_weights(X_num_tf_tr, X_num_all[tr_mask], X_cat_all[tr_mask])
    y_tr_bin = df_tr[P.TARGET_BIN].to_numpy()
    train_base = float(y_tr_bin.mean() * 100)

    add("=" * 76 + "\n0. TIỀN XỬ LÝ PHÂN CỤM (CHỈ FIT TRÊN TRAIN, SÀNG LỌC NHIỄU & LOG1P ĐỐI XỨNG)\n" + "=" * 76)
    add(f"- Tổng mẫu: {len(df)} (train={len(df_tr)}, val={(df['split']=='val').sum()}, test={(df['split']=='test').sum()})")
    add(f"- Đặc trưng dùng: {len(NUM_COLS)} số/thứ tự + {len(CAT_COLS)} danh mục/nhị phân (loại vĩ mô {list(DROP_MACRO)} & hằng số {list(DROP_CONST_CAT)}).")
    add(f"- Thiếu ẩn (no_cu_record=1): {int(df['no_cu_record'].sum())} SV (train={int(df_tr['no_cu_record'].sum())}), 100% Animation.")
    add(f"- Cột log1p đối xứng: {skew_cols}")
    add(f"- Tỷ trọng đóng góp trung bình cặp (train): Gower = {dw['gow_num_pct']:.1f}% số / {dw['gow_cat_pct']:.1f}% danh mục | "
        f"K-Prototypes (gamma={KP_GAMMA}) = {dw['kp_num_pct']:.1f}% số / {dw['kp_cat_pct']:.1f}% danh mục.")
    add("- Cảnh báo: cụm dùng đặc trưng `sem2` -> KHÔNG join vào bài toán `enroll`/`sem1`.")

    add("\n" + "=" * 76 + f"\n1. CHỌN SỐ CỤM & ĐỐI CHỨNG THUẬT TOÁN (TRAIN, n={len(df_tr)})\n" + "=" * 76)
    k_df, art = evaluate_k_grid(X_num_all[tr_mask], X_mix_all[tr_mask], cat_idx, D_gow_tr, D_kp_tr, y_tr_bin)
    k_df.to_csv(TAB_DIR / "k_selection_metrics.csv", index=False, encoding="utf-8-sig")
    add(k_df.to_string(index=False))

    # Giữ nguyên nhãn fit trên train, chỉ predict ngoài mẫu cho val/test.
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

    evo_df = build_k_evolution_table(art["kp_by_k"], kp_tr_id, meta, y_tr_bin)
    evo_df.to_csv(TAB_DIR / "k_evolution_k3_to_k6.csv", index=False, encoding="utf-8-sig")
    add("\nDiễn tiến tách cụm K-Prototypes từ K=3 đến K=6 (train):")
    add(evo_df.to_string(index=False))
    kp_seed_ari = round(adjusted_rand_score(kp_tr_raw, kp_alt), 4)
    k_nat = k_df[k_df["method"] == "K-Prototypes"].set_index("K")
    add("\nLý do chọn K=6 (cân bằng giữa độ tách hình học & giá trị chân dung nghiệp vụ):")
    add(f"  * K=3 (sil_native={k_nat.loc[3, 'silhouette_native']:.4f}): tối ưu hình học nhưng gộp {int(k_nat.loc[3, 'max_cluster_size'])} SV vào 1 cụm, chưa tách thiếu dữ liệu Animation (C2) và mất nhóm Bỏ thi (C1).")
    add(f"  * K=4 (sil_native={k_nat.loc[4, 'silhouette_native']:.4f}): tách sạch 123 SV Animation enrolled=0 (C2), nhưng vẫn gộp {int(k_nat.loc[4, 'max_cluster_size'])} SV và mất nhóm Bỏ thi (C1).")
    add(f"  * K=5 (sil_native={k_nat.loc[5, 'silhouette_native']:.4f}): tách thêm nhóm Bỏ thi/vắng đánh giá C1 (Dropout=53.8%), đủ 3 cơ chế bỏ học rủi ro cao (C0, C1, C2).")
    add(f"  * K=6 (sil_native={k_nat.loc[6, 'silhouette_native']:.4f}, ARI seed 42 vs 99={kp_seed_ari:.4f}, min_size={int(k_nat.loc[6, 'min_cluster_size'])}): "
        f"tách tiếp khối {int(k_nat.loc[5, 'max_cluster_size'])} SV an toàn thành 2 chân dung nhân khẩu học rõ rệt (C4 đầu vào cao tại chỗ vs C5 trẻ xa nhà có học bổng).")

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
    add("\n" + "=" * 76 + f"\n2. ĐỘ ỔN ĐỊNH & TƯƠNG ĐỒNG Ở K={BEST_K} (TRAIN)\n" + "=" * 76 + "\n" + comp_df.to_string(index=False))

    ct_tr = pd.crosstab(kp_tr_id, df.loc[tr_mask, "no_cu_record"])
    assert (ct_tr[1] > 0).sum() == 1 and int(ct_tr.loc[ct_tr[1] > 0, 0].iloc[0]) == 0
    ct_all = pd.crosstab(df["cluster_id"], df["no_cu_record"])
    add(f"\n[Kiểm tra thiếu ẩn] Tách sạch 100% trên toàn bộ {len(df)} SV: {(ct_all[1] > 0).sum() == 1 and int(ct_all.loc[ct_all[1] > 0, 0].iloc[0]) == 0}")

    safe_cids = [c for c in sorted(meta) if df.loc[tr_mask & (df["cluster_id"] == c), P.TARGET_BIN].mean() * 100 < train_base]
    blind = tr_mask & df["cluster_id"].isin(safe_cids) & (df["kmeans_cluster_id"] == 0)
    if blind.any():
        add(f"[Lưu ý XAI/Luật kết hợp] {int(blind.sum())} SV train thuộc cụm an toàn (K-Prototypes) nhưng rơi vào C0 (K-Means), Dropout = {df.loc[blind, P.TARGET_BIN].mean()*100:.1f}%.")

    # Target chỉ xem trên train/val; test chỉ kiểm tra tỷ lệ kích thước cụm.
    stab_df = (df.groupby(["split", "cluster_id"]).size().reset_index(name="n")
               .assign(persona_name=lambda d: d["cluster_id"].map(lambda c: meta[c][0])))
    stab_df["pct_of_split"] = (stab_df["n"] / stab_df.groupby("split")["n"].transform("sum") * 100).round(1)
    tv_drop = (df[df["split"].isin(["train", "val"])].groupby(["split", "cluster_id"])[P.TARGET_BIN]
               .mean().mul(100).round(1).reset_index(name="dropout_pct"))
    stab_df = stab_df.merge(tv_drop, on=["split", "cluster_id"], how="left")
    stab_df = stab_df[["split", "cluster_id", "persona_name", "n", "pct_of_split", "dropout_pct"]]
    stab_df.to_csv(TAB_DIR / "cluster_stability_splits.csv", index=False, encoding="utf-8-sig")
    add("\n" + "=" * 76 + "\n3. ĐỘ ỔN ĐỊNH PHÂN BỔ CỤM (TRAIN/VAL/TEST) & DROPOUT (TRAIN/VAL)\n" + "=" * 76)
    add("Tỷ lệ kích thước cụm (%) trên từng tập (không dùng target):")
    add(stab_df.pivot(index=["cluster_id", "persona_name"], columns="split", values="pct_of_split")[["train", "val", "test"]].to_string())
    add("\nTỷ lệ Dropout (%) trên train vs val (giữ kín nhãn test theo Quy tắc 1):")
    add(stab_df[stab_df["split"].isin(["train", "val"])].pivot(index=["cluster_id", "persona_name"], columns="split", values="dropout_pct")[["train", "val"]].to_string())
    c2_val = stab_df[(stab_df["split"] == "val") & (stab_df["cluster_id"] == 2)].iloc[0]
    c2_tr = stab_df[(stab_df["split"] == "train") & (stab_df["cluster_id"] == 2)].iloc[0]
    p_c2_tr = float(c2_tr["dropout_pct"]) / 100.0
    c2_val_se = float(np.sqrt(p_c2_tr * (1.0 - p_c2_tr) / int(c2_val["n"])) * 100.0)
    c0_tr_df = df[tr_mask & (df["cluster_id"] == 0)]
    c0_fail1_pct = float((c0_tr_df["cu1_approved"] == 0).mean() * 100.0)
    c0_collapse_n = int(((c0_tr_df["cu1_approved"] >= 4) & (c0_tr_df["cu2_approved"] == 0)).sum())
    c0_collapse_pct = c0_collapse_n / len(c0_tr_df) * 100.0
    c2_grad_tr = float((df.loc[tr_mask & (df["cluster_id"] == 2), P.TARGET_COL] == "Graduate").mean() * 100.0)
    add(f"\n[Ghi chú thống kê]")
    add(f"  * Cụm C2 trên tập val giảm xuống {c2_val['dropout_pct']:.1f}% (so với {c2_tr['dropout_pct']:.1f}% trên train) do cỡ mẫu val nhỏ "
        f"(n_val={int(c2_val['n'])}, sai số chuẩn nhị thức SE ≈ ±{c2_val_se:.1f} điểm %) và bản chất C2 là thiếu dữ liệu ghi nhận môn học ({c2_grad_tr:.1f}% SV train vẫn Graduate).")
    add(f"  * Cụm C0 là chân dung hậu kiểm mốc `sem2`: {c0_fail1_pct:.1f}% SV train trượt sạch kỳ 1 (cu1_approved=0), "
        f"song có {c0_collapse_n} SV train ({c0_collapse_pct:.1f}%) đậu >=4 môn kỳ 1 rồi mới gãy gánh về 0 môn đậu ở kỳ 2.")

    prof_df, cat_df = build_persona_tables(df, meta)
    prof_df.to_csv(TAB_DIR / "persona_profiles.csv", index=False, encoding="utf-8-sig")
    cat_df.to_csv(TAB_DIR / "persona_categorical_modes.csv", index=False, encoding="utf-8-sig")
    show = ["cluster_id", "persona_name", "n_train", "pct_train", "dropout_pct_train", "age_at_enrollment_mean",
            "admission_grade_mean", "cu1_credited_mean", "cu1_approved_mean", "cu1_grade_mean", "cu1_without_eval_mean",
            "cu2_approved_mean", "tuition_up_to_date_pct", "debtor_pct", "scholarship_holder_pct", "daytime_attendance_pct"]
    add("\n" + "=" * 76 + f"\n4. HỒ SƠ {len(meta)} CHÂN DUNG (TRAIN)\n" + "=" * 76 + "\n" + prof_df[show].to_string(index=False))
    add("\nPhân tách điểm bằng 0 (thiếu/chưa qua môn) vs trung bình khi grade > 0 (TRAIN):")
    add(prof_df[["cluster_id", "cu1_grade_mean", "cu1_grade0_pct", "cu1_grade_pos_mean", "cu2_grade_mean", "cu2_grade0_pct", "cu2_grade_pos_mean"]].to_string(index=False))
    add("\nTop danh mục đặc trưng (đủ 8/8 biến danh mục, phá hòa tất định):\n" + cat_df.to_string(index=False))

    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.02, sparse_output=False)
    X_pca_in = np.hstack([X_num_all, ohe.fit(df_tf.loc[tr_mask, NOM_COLS]).transform(df_tf[NOM_COLS]), df_tf[BIN_COLS].to_numpy(dtype=np.float64)])
    pca = PCA(n_components=3, random_state=P.SEED).fit(X_pca_in[tr_mask])
    plot_all(k_df, art["Z_complete"], {"kp_vs_km": pd.crosstab(kp_tr_id, km_tr_id), "kp_vs_hc": pd.crosstab(kp_tr_id, hc_tr_id)},
             df, meta, pca.transform(X_pca_in), pca.explained_variance_ratio_, dw)

    df["feature_stage"] = "sem2"
    out_cols = [P.ID_COL, "split", "cluster_id", "persona_name", "kmeans_cluster_id", "no_cu_record", "feature_stage", P.TARGET_COL, P.TARGET_BIN]
    handoff = df[out_cols].sort_values(P.ID_COL).reset_index(drop=True)
    assert len(handoff) == len(df) and handoff[P.ID_COL].nunique() == len(df) and handoff["cluster_id"].isna().sum() == 0
    handoff.to_csv(CLUSTERS_OUT, index=False, encoding="utf-8-sig")

    clusters_rel = CLUSTERS_OUT.relative_to(P.ROOT).as_posix()
    out_rel = OUT_DIR.relative_to(P.ROOT).as_posix()
    add("\n" + "=" * 76 + "\n5. BÀN GIAO CHO NGƯỜI 3, 4 & 5\n" + "=" * 76)
    add(f"[OK] Đã lưu {clusters_rel} ({len(handoff)} SV). Cụm rủi ro cao (> {train_base:.1f}%):")
    for _, r in prof_df[prof_df["dropout_pct_train"] > train_base].iterrows():
        add(f"   * cluster_id={int(r['cluster_id'])} ({r['persona_name']}): Dropout={r['dropout_pct_train']:.1f}% (n_train={int(r['n_train'])})")
    add("-> Lưu ý: Người 4 KHÔNG đưa `cluster_id` làm feature cho CV 5-fold trên train (vì cụm fit trên toàn train & xếp theo y_train); chỉ dùng cho Người 3 & Người 5 ở mốc `sem2`.")
    (OUT_DIR / "clustering_findings.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[clustering] OK (K={BEST_K}, {len(handoff)} SV) -> {clusters_rel}, {out_rel}")


if __name__ == "__main__":
    main()
