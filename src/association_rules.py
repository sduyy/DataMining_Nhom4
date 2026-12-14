"""
association_rules.py - Khai phá Luật kết hợp (Class Association Rules -> Target=Dropout).
=========================================================================================
Chạy bằng .venv: .\\.venv\\Scripts\\python.exe src/association_rules.py

Quy tắc chống rò rỉ dữ liệu:
  * Mọi ngưỡng binning, gộp nhãn hiếm và khai phá luật CHỈ thực hiện trên tập TRAIN.
  * Tập VAL chỉ dùng để áp lại ngưỡng từ TRAIN và kiểm chứng độ ổn định của luật.
  * KHÔNG mở hoặc sử dụng tập TEST trong quá trình tìm/chọn luật.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as P

for _w in (FutureWarning, UserWarning):
    warnings.filterwarnings("ignore", category=_w)
sns.set_theme(style="whitegrid", font_scale=0.92)

COLOR_TRAIN = "#d1495b"
COLOR_VAL = "#00798c"
COLOR_BASE = "#4a4e69"

# ----------------------------------------------------------------------------
# 0. CẤU HÌNH & HẰNG SỐ
# ----------------------------------------------------------------------------
OUT_DIR = P.ROOT / "reports" / "association_rules"
TAB_DIR = OUT_DIR / "tables"
CLUSTERS_PATH = P.PROC_DIR / "student_clusters.csv"

# Chỉ chọn các cột metadata từ file phân cụm để tránh trùng cột target/target_binary.
CLUSTER_JOIN_COLS = [P.ID_COL, "split", "cluster_id", "persona_name", "kmeans_cluster_id", "no_cu_record"]
HIGH_RISK_CLUSTERS = (0, 1, 2)
TARGET_ITEM = "Target=Dropout"

DROP_MACRO = ("unemployment_rate", "inflation_rate", "gdp")
DROP_CONST_CAT = ("nationality", "special_needs", "international")
UNMAPPED_NOMINAL = (
    "previous_qualification",
    "mother_qualification",
    "father_qualification",
    "mother_occupation",
    "father_occupation",
)
RARE_MIN_FREQ = 0.03


# ----------------------------------------------------------------------------
# 1. NẠP & GHÉP DỮ LIỆU (CHỈ TRẢ VỀ TRAIN & VAL)
# ----------------------------------------------------------------------------
def load_joined_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Nạp dữ liệu sạch và ghép 1-1 với nhãn cụm theo `student_id`.
    Chỉ trả về `(df_train, df_val)`; tập `test` được giữ kín hoàn toàn.
    """
    if not CLUSTERS_PATH.exists():
        raise FileNotFoundError(
            f"Chưa có file phân cụm tại {CLUSTERS_PATH}. Hãy chạy trước: python src/clustering.py"
        )

    df_clean = P.load_clean()
    df_clusters = pd.read_csv(CLUSTERS_PATH, usecols=CLUSTER_JOIN_COLS)

    df = df_clean.merge(df_clusters, on=P.ID_COL, how="inner", validate="one_to_one")
    assert len(df) == 4424, f"Kỳ vọng 4424 dòng sau khi join, nhận {len(df)}."
    req_cols = ["split", "cluster_id", "persona_name", "kmeans_cluster_id", "no_cu_record"]
    assert int(df[req_cols].isna().sum().sum()) == 0, "Phát hiện giá trị NaN sau khi join nhãn cụm."

    df_train = df[df["split"] == "train"].copy().reset_index(drop=True)
    df_val = df[df["split"] == "val"].copy().reset_index(drop=True)
    return df_train, df_val


# ----------------------------------------------------------------------------
# 2. MA TRẬN GIAO DỊCH, KHAI PHÁ LUẬT & KIỂM CHỨNG TRÊN VAL
# ----------------------------------------------------------------------------
def build_transaction_matrix(item_df: pd.DataFrame, y_bin: pd.Series | None = None) -> pd.DataFrame:
    """Chuyển bảng các cột rời rạc (đã binning/gán nhãn) thành ma trận nhị phân bool cho FP-Growth."""
    clean_items = item_df.copy()
    for col in clean_items.columns:
        clean_items[col] = clean_items[col].astype("string")
    tx = pd.get_dummies(clean_items, prefix_sep="=", dtype=bool, dummy_na=False)
    bad_cols = [c for c in tx.columns if c.endswith(("=<NA>", "=nan", "=None"))]
    assert not bad_cols, f"Phát hiện cột dummy rỗng không hợp lệ: {bad_cols}"

    if y_bin is not None:
        if len(y_bin) != len(tx):
            raise ValueError(f"Độ dài y_bin ({len(y_bin)}) không khớp item_df ({len(tx)}).")
        tx[TARGET_ITEM] = y_bin.astype(bool).to_numpy()
    return tx


def _empty_rules_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "antecedents",
            "consequents",
            "antecedent support",
            "consequent support",
            "support",
            "confidence",
            "lift",
            "leverage",
            "conviction",
            "antecedents_str",
            "rule_len",
            "count_train",
            "support_count_train",
        ]
    )


def mine_dropout_rules(
    tx_df: pd.DataFrame,
    min_support: float = 0.03,
    min_confidence: float = 0.5,
    min_lift: float = 1.0,
    max_len: int = 4,
) -> pd.DataFrame:
    """
    Chạy FP-Growth trên ma trận giao dịch và lọc Class Association Rules có vế phải = Target=Dropout.
    Chỉ giữ các luật thỏa `lift > 1.0` và `confidence >= min_confidence`.
    """
    if TARGET_ITEM not in tx_df.columns:
        raise ValueError(f"Thiếu cột '{TARGET_ITEM}' trong ma trận giao dịch.")

    freq = fpgrowth(tx_df, min_support=min_support, use_colnames=True, max_len=max_len)
    if freq.empty:
        return _empty_rules_frame()

    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    if rules.empty:
        return _empty_rules_frame()

    target_set = frozenset({TARGET_ITEM})
    mask = (
        (rules["consequents"] == target_set)
        & (rules["lift"] > 1.0)
        & (rules["confidence"] >= min_confidence)
    )
    car = rules.loc[mask].copy()
    if car.empty:
        return _empty_rules_frame()

    n_rows = len(tx_df)
    car["antecedents_str"] = car["antecedents"].apply(lambda s: " & ".join(sorted(str(x) for x in s)))
    car["rule_len"] = car["antecedents"].apply(len)
    car["count_train"] = (car["antecedent support"] * n_rows).round().astype(int)
    car["support_count_train"] = (car["support"] * n_rows).round().astype(int)

    return car.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)


def validate_rules_on_val(rules_df: pd.DataFrame, tx_val: pd.DataFrame) -> pd.DataFrame:
    """
    Kiểm chứng lại danh sách luật tìm được trên tập VAL mà không fit lại bất kỳ thống kê nào.
    Tính: `ant_count_val`, `both_count_val`, `support_val`, `confidence_val`, `lift_val`.
    """
    if TARGET_ITEM not in tx_val.columns:
        raise ValueError(f"Thiếu cột '{TARGET_ITEM}' trong tx_val.")

    out = rules_df.copy()
    n_val = len(tx_val)
    if out.empty:
        for col in ("ant_count_val", "both_count_val", "support_val", "confidence_val", "lift_val"):
            out[col] = pd.Series(dtype=float if "val" in col and "count" not in col else int)
        return out

    y_val = tx_val[TARGET_ITEM].to_numpy(dtype=bool)
    base_val = float(y_val.mean()) if n_val > 0 else np.nan

    ant_counts, both_counts, sup_vals, conf_vals, lift_vals = [], [], [], [], []
    for ant in out["antecedents"]:
        if len(ant) == 0:
            ant_mask = np.ones(n_val, dtype=bool)
        else:
            ant_mask = np.ones(n_val, dtype=bool)
            for item in ant:
                if item in tx_val.columns:
                    ant_mask &= tx_val[item].to_numpy(dtype=bool)
                else:
                    ant_mask &= False

        ant_cnt = int(ant_mask.sum())
        both_cnt = int((ant_mask & y_val).sum())
        sup = both_cnt / n_val if n_val > 0 else np.nan
        conf = both_cnt / ant_cnt if ant_cnt > 0 else np.nan
        lift = (conf / base_val) if (ant_cnt > 0 and base_val and base_val > 0) else np.nan

        ant_counts.append(ant_cnt)
        both_counts.append(both_cnt)
        sup_vals.append(sup)
        conf_vals.append(conf)
        lift_vals.append(lift)

    out["ant_count_val"] = ant_counts
    out["both_count_val"] = both_counts
    out["support_val"] = sup_vals
    out["confidence_val"] = conf_vals
    out["lift_val"] = lift_vals
    return out


# ----------------------------------------------------------------------------
# 3. CHỌN LỌC & RỜI RẠC HÓA BIẾN (BƯỚC 1 - CHỈ FIT NGƯỠNG TRÊN TRAIN)
# ----------------------------------------------------------------------------
def _tertile_cutoffs(series: pd.Series) -> list[float]:
    q33, q67 = series.quantile([0.33, 0.67]).tolist()
    return [round(float(q33), 2), round(float(q67), 2)]


def _bin_tertile(series: pd.Series, cutoffs: list[float]) -> pd.Series:
    q33, q67 = cutoffs
    out = pd.Series("High", index=series.index, dtype="string")
    out = out.mask(series <= q67, "Mid")
    out = out.mask(series <= q33, "Low")
    return out


def _bin_approval(rate: pd.Series, no_cu: pd.Series) -> pd.Series:
    out = pd.Series("80_100pct", index=rate.index, dtype="string")
    out = out.mask(rate < 0.8, "50_79pct")
    out = out.mask(rate < 0.5, "1_49pct")
    out = out.mask(rate == 0, "0pct")
    return out.mask(no_cu == 1, pd.NA)


def _bin_sem_grade(grade: pd.Series, cutoffs: list[float]) -> pd.Series:
    binned = _bin_tertile(grade, cutoffs)
    return binned.mask(grade == 0, pd.NA)


def _map_rare(series: pd.Series, labels: dict[int, str], keep: list[str]) -> pd.Series:
    mapped = series.map(labels).fillna("Other").astype("string")
    return mapped.where(mapped.isin(keep), "Other")


def fit_binning_spec(df_train: pd.DataFrame) -> dict:
    """
    Học các ngưỡng rời rạc hóa biến liên tục và danh sách nhãn phổ biến (>= 3%)
    CHỈ từ `df_train`. Không chạm vào `val` hoặc `test`.
    """
    mapped_nominals = {
        "course": P.COURSE_LABELS,
        "application_mode": P.APPLICATION_MODE_LABELS,
        "marital_status": P.MARITAL_LABELS,
    }
    rare_keep: dict[str, list[str]] = {}
    for col, mapping in mapped_nominals.items():
        freq = df_train[col].map(mapping).value_counts(normalize=True)
        rare_keep[col] = sorted(str(k) for k in freq[freq >= RARE_MIN_FREQ].index)

    return {
        "n_train": int(len(df_train)),
        "rare_min_freq": RARE_MIN_FREQ,
        "excluded_cols": {
            "macro": list(DROP_MACRO),
            "near_constant": list(DROP_CONST_CAT),
            "unmapped_high_cardinality_nominal": list(UNMAPPED_NOMINAL),
            "collinear_cu_counts": [
                "cu1_enrolled",
                "cu1_evaluations",
                "cu1_approved",
                "cu2_credited",
                "cu2_enrolled",
                "cu2_evaluations",
                "cu2_approved",
            ],
        },
        "domain_bins": {
            "age_at_enrollment": {"<=19": "[-inf, 19]", "20_23": "(19, 23]", ">23": "(23, +inf)"},
            "application_order": {"1st": "<=1", "2_3": "2..3", "4plus": ">=4"},
            "approval_rate": {"0pct": "==0", "1_49pct": "(0, 0.5)", "50_79pct": "[0.5, 0.8)", "80_100pct": ">=0.8"},
            "grade_zero_handling": "cu*_grade==0 tách riêng (pd.NA) để tránh lặp 100% với approval=0pct/no_cu_record=Yes",
            "positive_only_flags": ["debtor", "no_cu_record", "sem1_without_eval", "sem2_without_eval", "sem1_credited"],
        },
        "quantile_cutoffs": {
            "admission_grade": _tertile_cutoffs(df_train["admission_grade"]),
            "previous_qualification_grade": _tertile_cutoffs(df_train["previous_qualification_grade"]),
            "cu1_grade_pos": _tertile_cutoffs(df_train.loc[df_train["cu1_grade"] > 0, "cu1_grade"]),
            "cu2_grade_pos": _tertile_cutoffs(df_train.loc[df_train["cu2_grade"] > 0, "cu2_grade"]),
        },
        "rare_category_keep": rare_keep,
    }


def apply_binning(df: pd.DataFrame, spec: dict, stage: str = "full") -> pd.DataFrame:
    """
    Áp dụng `spec` học từ `train` lên `df_train` hoặc `df_val`.
      - stage='early': chỉ dùng biến mốc nhập học + kỳ 1 (tuyệt đối không dùng biến kỳ 2).
      - stage='full' : dùng thêm biến kỳ 2.
    """
    if stage not in ("full", "early"):
        raise ValueError("stage phải là 'full' hoặc 'early'.")

    q = spec["quantile_cutoffs"]
    keep = spec["rare_category_keep"]
    idx = df.index

    out = pd.DataFrame(index=idx)
    # Nhóm nhập học (dùng cho cả 'early' và 'full')
    out["tuition"] = df["tuition_up_to_date"].map({0: "Late", 1: "UpToDate"}).astype("string")
    out["debtor"] = pd.Series(pd.NA, index=idx, dtype="string").mask(df["debtor"] == 1, "Yes")
    out["scholarship"] = df["scholarship_holder"].map({1: "Yes", 0: "No"}).astype("string")
    out["gender"] = df["gender"].map(P.GENDER_LABELS).astype("string")
    out["attendance"] = df["attendance"].map({0: "Evening", 1: "Daytime"}).astype("string")
    out["displaced"] = df["displaced"].map({1: "Yes", 0: "No"}).astype("string")

    age = pd.Series(">23", index=idx, dtype="string")
    age = age.mask(df["age_at_enrollment"] <= 23, "20_23")
    age = age.mask(df["age_at_enrollment"] <= 19, "<=19")
    out["age"] = age

    order = pd.Series("4plus", index=idx, dtype="string")
    order = order.mask(df["application_order"] <= 3, "2_3")
    order = order.mask(df["application_order"] <= 1, "1st")
    out["app_order"] = order

    out["admission_grade"] = _bin_tertile(df["admission_grade"], q["admission_grade"])
    out["prev_qual_grade"] = _bin_tertile(df["previous_qualification_grade"], q["previous_qualification_grade"])
    out["course"] = _map_rare(df["course"], P.COURSE_LABELS, keep["course"])
    out["app_mode"] = _map_rare(df["application_mode"], P.APPLICATION_MODE_LABELS, keep["application_mode"])
    out["marital"] = _map_rare(df["marital_status"], P.MARITAL_LABELS, keep["marital_status"])

    # Nhóm kỳ 1 (dùng cho cả 'early' và 'full'; ở 'early' chỉ dùng cu1_enrolled để không phụ thuộc kỳ 2)
    no_cu_flag = (df["cu1_enrolled"] == 0).astype(int) if stage == "early" else df["no_cu_record"]
    out["no_cu_record"] = pd.Series(pd.NA, index=idx, dtype="string").mask(no_cu_flag == 1, "Yes")
    out["sem1_approval"] = _bin_approval(df["approval_rate_1"], no_cu_flag)
    out["sem1_grade"] = _bin_sem_grade(df["cu1_grade"], q["cu1_grade_pos"])
    out["sem1_without_eval"] = pd.Series(pd.NA, index=idx, dtype="string").mask(df["cu1_without_eval"] > 0, ">=1")
    out["sem1_credited"] = pd.Series(pd.NA, index=idx, dtype="string").mask(df["cu1_credited"] > 0, ">=1")

    # Nhóm kỳ 2 (CHỈ thêm khi stage='full')
    if stage == "full":
        out["sem2_approval"] = _bin_approval(df["approval_rate_2"], df["no_cu_record"])
        out["sem2_grade"] = _bin_sem_grade(df["cu2_grade"], q["cu2_grade_pos"])
        out["sem2_without_eval"] = pd.Series(pd.NA, index=idx, dtype="string").mask(df["cu2_without_eval"] > 0, ">=1")

    return out


# ----------------------------------------------------------------------------
# 4. LỌC LUẬT THỪA & ĐỐI CHỨNG APRIORI VS FP-GROWTH (BƯỚC 2)
# ----------------------------------------------------------------------------
def prune_redundant_rules(rules_df: pd.DataFrame, min_conf_gain: float = 0.02) -> pd.DataFrame:
    """
    Loại bỏ luật dài X -> Dropout nếu tồn tại tập con thực sự S < X trong cùng bảng
    mà Confidence(S) >= Confidence(X) - min_conf_gain.
    """
    if rules_df.empty:
        return rules_df.copy()

    ant_list = rules_df["antecedents"].tolist()
    conf_list = rules_df["confidence"].tolist()
    keep_mask = []
    for i, (ant_x, conf_x) in enumerate(zip(ant_list, conf_list)):
        if len(ant_x) <= 1:
            keep_mask.append(True)
            continue
        redundant = any(
            (j != i) and (ant_s < ant_x) and (conf_s >= conf_x - min_conf_gain)
            for j, (ant_s, conf_s) in enumerate(zip(ant_list, conf_list))
        )
        keep_mask.append(not redundant)

    return (
        rules_df.loc[keep_mask]
        .sort_values(["lift", "confidence", "support"], ascending=False)
        .reset_index(drop=True)
    )


def verify_apriori_vs_fpgrowth(
    tx_df: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.50,
    min_lift: float = 1.2,
    max_len: int = 4,
) -> pd.DataFrame:
    """Chạy đối chứng Apriori và FP-Growth trên cùng ngưỡng để kiểm tra khớp hoàn toàn tập luật."""
    target_set = frozenset({TARGET_ITEM})

    def _run(algo_fn) -> tuple[pd.DataFrame, float]:
        t0 = time.perf_counter()
        freq = algo_fn(tx_df, min_support=min_support, use_colnames=True, max_len=max_len)
        elapsed = time.perf_counter() - t0
        if freq.empty:
            return _empty_rules_frame(), elapsed
        rules = association_rules(freq, metric="lift", min_threshold=min_lift)
        mask = (
            (rules["consequents"] == target_set)
            & (rules["lift"] > 1.0)
            & (rules["lift"] >= min_lift)
            & (rules["confidence"] >= min_confidence)
        )
        return rules.loc[mask].copy(), elapsed

    fp_rules, fp_sec = _run(fpgrowth)
    ap_rules, ap_sec = _run(apriori)

    fp_ants = set(fp_rules["antecedents"])
    ap_ants = set(ap_rules["antecedents"])
    exact_match = fp_ants == ap_ants

    if exact_match and not fp_rules.empty:
        merged = fp_rules[["antecedents", "confidence", "lift"]].merge(
            ap_rules[["antecedents", "confidence", "lift"]],
            on="antecedents",
            suffixes=("_fp", "_ap"),
        )
        max_diff_conf = float((merged["confidence_fp"] - merged["confidence_ap"]).abs().max())
        max_diff_lift = float((merged["lift_fp"] - merged["lift_ap"]).abs().max())
    else:
        max_diff_conf = np.nan
        max_diff_lift = np.nan

    return pd.DataFrame(
        [
            {
                "algorithm": "FP-Growth",
                "min_support": min_support,
                "min_confidence": min_confidence,
                "min_lift": min_lift,
                "n_rules": int(len(fp_rules)),
                "runtime_sec": round(fp_sec, 4),
                "exact_rule_set_match": exact_match,
                "max_abs_diff_conf": max_diff_conf,
                "max_abs_diff_lift": max_diff_lift,
            },
            {
                "algorithm": "Apriori",
                "min_support": min_support,
                "min_confidence": min_confidence,
                "min_lift": min_lift,
                "n_rules": int(len(ap_rules)),
                "runtime_sec": round(ap_sec, 4),
                "exact_rule_set_match": exact_match,
                "max_abs_diff_conf": max_diff_conf,
                "max_abs_diff_lift": max_diff_lift,
            },
        ]
    )


def annotate_val_stability(rules_df: pd.DataFrame, min_ant_val: int) -> pd.DataFrame:
    """Phân loại độ ổn định của từng luật trên tập VAL theo ngưỡng mẫu và Lift."""
    out = rules_df.copy()
    if out.empty:
        out["conf_gap_abs"] = pd.Series(dtype=float)
        out["val_status"] = pd.Series(dtype="string")
        out["robust_on_val"] = pd.Series(dtype=bool)
        return out

    out["conf_gap_abs"] = (out["confidence"] - out["confidence_val"]).abs()
    ant_cnt = out["ant_count_val"]
    lift_val = out["lift_val"]
    consistent = lift_val.notna() & (lift_val > 1.0)

    status = pd.Series("Unstable", index=out.index, dtype="string")
    status = status.mask(ant_cnt == 0, "NoSupport_Val")
    status = status.mask((ant_cnt >= 1) & (ant_cnt < min_ant_val) & consistent, "SmallSample_Consistent")
    status = status.mask((ant_cnt >= min_ant_val) & consistent, "Robust")

    out["val_status"] = status
    out["robust_on_val"] = status == "Robust"
    return out


def _format_rules_for_csv(rules_df: pd.DataFrame, extra_cols: list[str] | None = None) -> pd.DataFrame:
    base_cols = [
        "antecedents_str",
        "rule_len",
        "count_train",
        "support_count_train",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
        "ant_count_val",
        "both_count_val",
        "support_val",
        "confidence_val",
        "lift_val",
        "conf_gap_abs",
        "val_status",
        "robust_on_val",
    ]
    cols = (extra_cols or []) + base_cols
    out = rules_df[cols].copy()
    float_cols = [
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
        "support_val",
        "confidence_val",
        "lift_val",
        "conf_gap_abs",
        "cluster_base_dropout_train",
        "cluster_base_dropout_val",
        "lift_in_cluster_train",
        "lift_vs_global_train",
        "lift_in_cluster_val",
        "lift_vs_global_val",
    ]
    for c in float_cols:
        if c in out.columns:
            out[c] = out[c].round(4)
    return out


def _build_validation_summary_row(
    scope: str,
    n_train: int,
    base_tr: float,
    n_val: int,
    base_va: float,
    n_raw: int,
    val_rules: pd.DataFrame,
) -> dict:
    """Tổng hợp chỉ số kiểm chứng trên tập VAL cho từng phạm vi khai phá."""
    n_pruned = int(len(val_rules))
    if n_pruned == 0:
        return {
            "scope": scope,
            "n_train": int(n_train),
            "base_dropout_train_pct": round(base_tr * 100, 1),
            "n_val": int(n_val),
            "base_dropout_val_pct": round(base_va * 100, 1),
            "n_rules_raw": int(n_raw),
            "n_rules_pruned": 0,
            "n_robust_val": 0,
            "n_small_consistent_val": 0,
            "n_unstable_val": 0,
            "n_nosupport_val": 0,
            "pct_consistent_val": 0.0,
            "mean_conf_train": np.nan,
            "mean_conf_val": np.nan,
            "mean_abs_conf_gap": np.nan,
        }

    st = val_rules["val_status"]
    n_rob = int((st == "Robust").sum())
    n_small = int((st == "SmallSample_Consistent").sum())
    n_unst = int((st == "Unstable").sum())
    n_nosup = int((st == "NoSupport_Val").sum())
    return {
        "scope": scope,
        "n_train": int(n_train),
        "base_dropout_train_pct": round(base_tr * 100, 1),
        "n_val": int(n_val),
        "base_dropout_val_pct": round(base_va * 100, 1),
        "n_rules_raw": int(n_raw),
        "n_rules_pruned": n_pruned,
        "n_robust_val": n_rob,
        "n_small_consistent_val": n_small,
        "n_unstable_val": n_unst,
        "n_nosupport_val": n_nosup,
        "pct_consistent_val": round((n_rob + n_small) / n_pruned * 100, 1),
        "mean_conf_train": round(float(val_rules["confidence"].mean()), 4),
        "mean_conf_val": round(float(val_rules["confidence_val"].dropna().mean()), 4),
        "mean_abs_conf_gap": round(float(val_rules["conf_gap_abs"].dropna().mean()), 4),
    }


# ----------------------------------------------------------------------------
# 5. KHAI PHÁ LUẬT ĐẶC THÙ 3 CỤM RỦI RO CAO & NHÓM RỦI RO ẨN (BƯỚC 3 & 4)
# ----------------------------------------------------------------------------
CLUSTER_MINING_CFG = {
    0: {"min_support": 0.10, "min_confidence": 0.95, "min_lift": 1.01, "max_len": 4, "min_conf_gain": 0.015},
    1: {"min_support": 0.10, "min_confidence": 0.70, "min_lift": 1.20, "max_len": 4, "min_conf_gain": 0.03},
    2: {"min_support": 0.10, "min_confidence": 0.60, "min_lift": 1.20, "max_len": 4, "min_conf_gain": 0.03},
}


def mine_high_risk_cluster_rules(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    items_full_tr: pd.DataFrame,
    items_full_va: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Khai phá luật kết hợp riêng trên từng cụm rủi ro cao (0, 1, 2):
      - Tự động loại item hằng số/gần hằng số (>= 98% hoặc 0%) trong phạm vi cụm trên TRAIN.
      - Tính đồng thời Lift nội bộ cụm và Lift so với toàn trường.
      - Kiểm chứng từng cụm trên tập VAL tương ứng.
    """
    global_base_tr = float(df_train[P.TARGET_BIN].mean())
    global_base_va = float(df_val[P.TARGET_BIN].mean())
    frames, summaries = [], []

    for cid in HIGH_RISK_CLUSTERS:
        cfg = CLUSTER_MINING_CFG[cid]
        sub_tr = df_train["cluster_id"] == cid
        sub_va = df_val["cluster_id"] == cid
        persona = str(df_train.loc[sub_tr, "persona_name"].iloc[0])

        tx_tr = build_transaction_matrix(items_full_tr.loc[sub_tr], df_train.loc[sub_tr, P.TARGET_BIN])
        tx_va = build_transaction_matrix(items_full_va.loc[sub_va], df_val.loc[sub_va, P.TARGET_BIN])

        feat_cols = [c for c in tx_tr.columns if c != TARGET_ITEM and 0.0 < tx_tr[c].mean() < 0.98]
        tx_tr_f = tx_tr[feat_cols + [TARGET_ITEM]]

        raw_rules = mine_dropout_rules(
            tx_tr_f,
            min_support=cfg["min_support"],
            min_confidence=cfg["min_confidence"],
            min_lift=cfg["min_lift"],
            max_len=cfg["max_len"],
        )
        pruned_rules = prune_redundant_rules(raw_rules, min_conf_gain=cfg["min_conf_gain"])
        val_rules = validate_rules_on_val(pruned_rules, tx_va)
        val_rules = annotate_val_stability(val_rules, min_ant_val=3)

        base_c_tr = float(tx_tr_f[TARGET_ITEM].mean())
        base_c_va = float(tx_va[TARGET_ITEM].mean())

        val_rules["cluster_id"] = cid
        val_rules["persona_name"] = persona
        val_rules["kept_items_in_cluster"] = len(feat_cols)
        val_rules["cluster_base_dropout_train"] = base_c_tr
        val_rules["cluster_base_dropout_val"] = base_c_va
        val_rules["lift_in_cluster_train"] = val_rules["lift"]
        val_rules["lift_vs_global_train"] = val_rules["confidence"] / global_base_tr
        val_rules["lift_in_cluster_val"] = val_rules["lift_val"]
        val_rules["lift_vs_global_val"] = val_rules["confidence_val"] / global_base_va

        frames.append(val_rules)
        summaries.append(
            _build_validation_summary_row(
                scope=f"Cluster {cid} ({persona})",
                n_train=int(sub_tr.sum()),
                base_tr=base_c_tr,
                n_val=int(sub_va.sum()),
                base_va=base_c_va,
                n_raw=len(raw_rules),
                val_rules=val_rules,
            )
        )

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(
        ["cluster_id", "robust_on_val", "lift_in_cluster_train", "confidence", "support"],
        ascending=[True, False, False, False, False],
    ).reset_index(drop=True)

    extra_cols = [
        "cluster_id",
        "persona_name",
        "kept_items_in_cluster",
        "cluster_base_dropout_train",
        "cluster_base_dropout_val",
        "lift_in_cluster_train",
        "lift_vs_global_train",
        "lift_in_cluster_val",
        "lift_vs_global_val",
    ]
    return _format_rules_for_csv(combined, extra_cols=extra_cols), summaries


def analyze_hidden_risk_group(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    items_full_tr: pd.DataFrame,
    items_full_va: pd.DataFrame,
) -> pd.DataFrame:
    """
    Soi nhóm SV rủi ro ẩn được Dũng cảnh báo: thuộc cụm an toàn (3, 4, 5) theo K-Prototypes
    nhưng rơi vào cụm rủi ro C0 theo K-Means.
    """
    blind_tr = df_train["cluster_id"].isin([3, 4, 5]) & (df_train["kmeans_cluster_id"] == 0)
    rest_tr = df_train["cluster_id"].isin([3, 4, 5]) & (df_train["kmeans_cluster_id"] != 0)
    blind_va = df_val["cluster_id"].isin([3, 4, 5]) & (df_val["kmeans_cluster_id"] == 0)
    rest_va = df_val["cluster_id"].isin([3, 4, 5]) & (df_val["kmeans_cluster_id"] != 0)

    def _item_pct(mask: pd.Series, items_df: pd.DataFrame, col: str, cond_fn) -> float:
        sub = items_df.loc[mask, col]
        return round(float(cond_fn(sub).fillna(False).mean() * 100), 1) if len(sub) else np.nan

    checks = [
        ("sem2_approval=0pct", "sem2_approval", lambda s: s == "0pct"),
        ("sem1_approval!=0pct", "sem1_approval", lambda s: s.notna() & (s != "0pct")),
        ("tuition=UpToDate", "tuition", lambda s: s == "UpToDate"),
        ("tuition=Late", "tuition", lambda s: s == "Late"),
        ("scholarship=No", "scholarship", lambda s: s == "No"),
        ("age=<=19", "age", lambda s: s == "<=19"),
        ("gender=female", "gender", lambda s: s == "female"),
        ("debtor=Yes", "debtor", lambda s: s == "Yes"),
    ]

    rows = [
        {
            "metric": "n_students",
            "hidden_c0_train": int(blind_tr.sum()),
            "safe_rest_train": int(rest_tr.sum()),
            "hidden_c0_val": int(blind_va.sum()),
            "safe_rest_val": int(rest_va.sum()),
        },
        {
            "metric": "dropout_rate_pct",
            "hidden_c0_train": round(float(df_train.loc[blind_tr, P.TARGET_BIN].mean() * 100), 1),
            "safe_rest_train": round(float(df_train.loc[rest_tr, P.TARGET_BIN].mean() * 100), 1),
            "hidden_c0_val": round(float(df_val.loc[blind_va, P.TARGET_BIN].mean() * 100), 1),
            "safe_rest_val": round(float(df_val.loc[rest_va, P.TARGET_BIN].mean() * 100), 1),
        },
    ]
    for label, col, fn in checks:
        rows.append(
            {
                "metric": f"pct_{label}",
                "hidden_c0_train": _item_pct(blind_tr, items_full_tr, col, fn),
                "safe_rest_train": _item_pct(rest_tr, items_full_tr, col, fn),
                "hidden_c0_val": _item_pct(blind_va, items_full_va, col, fn),
                "safe_rest_val": _item_pct(rest_va, items_full_va, col, fn),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 6. TRỰC QUAN HÓA & XUẤT BÁO CÁO TÓM TẮT (BƯỚC 5)
# ----------------------------------------------------------------------------
_LABEL_REPLACEMENTS = (
    ("Over 23 years old", "Over 23"),
    ("Technological specialization diploma holders", "Tech diploma"),
    ("Holders of other higher courses", "Other degree"),
    ("1st phase - general contingent", "1st phase"),
    ("2nd phase - general contingent", "2nd phase"),
    ("admission_grade=", "adm_grade="),
    ("prev_qual_grade=", "prev_grade="),
    ("sem1_without_eval=", "sem1_noEval="),
    ("sem2_without_eval=", "sem2_noEval="),
    ("sem1_approval=", "sem1_appr="),
    ("sem2_approval=", "sem2_appr="),
    ("scholarship=", "scholar="),
    ("attendance=", "attend="),
)


def _shorten_rule_label(rule_str: str, max_len: int = 44) -> str:
    s = str(rule_str)
    for old, new in _LABEL_REPLACEMENTS:
        s = s.replace(old, new)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _plot_paired_conf_barh(
    ax: plt.Axes,
    df: pd.DataFrame,
    title: str,
    base_pct: float,
    lift_col: str,
    lift_prefix: str = "Lift",
    show_n_val: bool = False,
    title_pad: int = 22,
) -> None:
    """Vẽ biểu đồ cột ngang so sánh Confidence Train vs Val cho danh sách luật."""
    if df.empty:
        ax.text(0.5, 0.5, "Không có luật đạt ngưỡng", ha="center", va="center")
        ax.set_title(title, fontweight="bold")
        return

    plot_df = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_df))
    h = 0.36

    conf_tr = plot_df["confidence"].to_numpy() * 100.0
    conf_va = plot_df["confidence_val"].fillna(0.0).to_numpy() * 100.0
    labels = [_shorten_rule_label(s) for s in plot_df["antecedents_str"]]

    ax.barh(y + h / 2, conf_tr, height=h, color=COLOR_TRAIN, alpha=0.90, label="Train (%)")
    ax.barh(y - h / 2, conf_va, height=h, color=COLOR_VAL, alpha=0.88, label="Val (%)")
    ax.axvline(base_pct, color=COLOR_BASE, linestyle="--", linewidth=1.1, label=f"Nền Dropout ({base_pct:.1f}%)")

    for i, row in plot_df.iterrows():
        x_pos = max(conf_tr[i], conf_va[i]) + 1.5
        if show_n_val:
            txt = f"{lift_prefix}={row[lift_col]:.2f} | n={int(row['count_train'])}/{int(row['ant_count_val'])}"
        else:
            txt = f"{lift_prefix}={row[lift_col]:.2f} (n={int(row['count_train'])})"
        ax.text(x_pos, y[i], txt, va="center", ha="left", fontsize=7.8, color="#22223b")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.set_xlim(0, 128 if show_n_val else 124)
    ax.set_xlabel("Confidence (% bỏ học)")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=title_pad)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.grid(axis="y", visible=False)


def plot_all(
    df_train: pd.DataFrame,
    items_full_tr: pd.DataFrame,
    global_full_df: pd.DataFrame,
    global_early_df: pd.DataFrame,
    cluster_rules_df: pd.DataFrame,
    out_dir: Path = OUT_DIR,
) -> pd.DataFrame:
    """Sinh 4 biểu đồ trực quan cho phần Luật kết hợp và trả về bảng profile Dropout theo cụm."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_base_pct = float(df_train[P.TARGET_BIN].mean() * 100.0)

    # 1. 01_global_rules_scatter.png
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    panels = [
        (axes[0], global_full_df, f"Global Full - đến kỳ 2 ({len(global_full_df)} luật)"),
        (axes[1], global_early_df, f"Global Early - nhập học + kỳ 1 ({len(global_early_df)} luật)"),
    ]
    all_lifts = pd.concat([global_full_df["lift"], global_early_df["lift"]])
    vmin, vmax = float(all_lifts.min()), float(all_lifts.max())

    sc_last = None
    for ax, rdf, title in panels:
        x = rdf["support"].to_numpy() * 100.0
        y = rdf["confidence"].to_numpy() * 100.0
        c = rdf["lift"].to_numpy()
        sizes = np.clip(rdf["count_train"].to_numpy() * 0.45, 35, 260)
        sc_last = ax.scatter(x, y, c=c, s=sizes, cmap="YlOrRd", vmin=vmin, vmax=vmax, alpha=0.84, edgecolors="#333333", linewidths=0.6)
        ax.axhline(tr_base_pct, color=COLOR_BASE, linestyle="--", linewidth=1.1, label=f"Nền Dropout train ({tr_base_pct:.1f}%)")

        # Chú thích 3 điểm nổi bật nhất: Lift cao nhất, Support cao nhất, và (Support * Lift) cao nhất
        pick_idx = list(dict.fromkeys([
            int(rdf["lift"].idxmax()),
            int(rdf["support"].idxmax()),
            int((rdf["support"] * rdf["lift"]).idxmax()),
        ]))
        for k, idx in enumerate(pick_idx):
            row = rdf.loc[idx]
            px, py = row["support"] * 100.0, row["confidence"] * 100.0
            if px > 9.5:
                dx, ha = -14, "right"
                dy = -26 if py > 85 else (-18 if k % 2 == 0 else 16)
            else:
                dx, ha = 14, "left"
                dy = -16 if py > 90 else 12
            lbl = _shorten_rule_label(row["antecedents_str"], max_len=34)
            ax.annotate(
                f"{lbl}\n(Conf={py:.1f}%, Lift={row['lift']:.2f})",
                xy=(px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Support trên tập Train (%)")
        ax.set_xlim(2.0, 16.5)
        ax.set_ylim(25, 106)
        ax.legend(loc="lower right", fontsize=8.2)
        ax.grid(True, linestyle=":", alpha=0.6)

    axes[0].set_ylabel("Confidence (% bỏ học trên Train)")
    fig.subplots_adjust(right=0.90, wspace=0.10)
    cbar_ax = fig.add_axes([0.92, 0.16, 0.016, 0.68])
    fig.colorbar(sc_last, cax=cbar_ax, label="Lift (so với nền 32.1%)")
    fig.suptitle("Phân bố Support - Confidence - Lift của các Luật kết hợp toàn cục (Target = Dropout)", fontsize=12, fontweight="bold", y=1.01)
    fig.savefig(out_dir / "01_global_rules_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. 02_top_global_rules_train_vs_val.png
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4))
    _plot_paired_conf_barh(axes[0], global_full_df.head(10), "Top 10 Global Full (đến kỳ 2) - Train vs Val", tr_base_pct, "lift")
    _plot_paired_conf_barh(axes[1], global_early_df.head(10), "Top 10 Global Early (nhập học + kỳ 1) - Train vs Val", tr_base_pct, "lift")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=True, fontsize=9)
    fig.suptitle("Đối chiếu độ ổn định Top 10 Luật toàn cục giữa Train và Val", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.5)
    fig.savefig(out_dir / "02_top_global_rules_train_vs_val.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. 03_cluster_specific_rules.png
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 12.6))
    for ax, cid in zip(axes, HIGH_RISK_CLUSTERS):
        sub_all = cluster_rules_df[cluster_rules_df["cluster_id"] == cid].copy()
        persona = str(sub_all["persona_name"].iloc[0])
        base_c = float(sub_all["cluster_base_dropout_train"].iloc[0] * 100.0)
        n_unstable = int((sub_all["val_status"] == "Unstable").sum())
        sub_pick = sub_all[sub_all["val_status"].isin(["Robust", "SmallSample_Consistent"])].head(6)
        title = (
            f"Cụm {cid}: {persona} | Nền Dropout cụm = {base_c:.1f}% "
            f"({len(sub_all)} luật, loại {n_unstable} luật Unstable khỏi top)"
        )
        _plot_paired_conf_barh(
            ax, sub_pick, title, base_c, lift_col="lift_in_cluster_train", lift_prefix="Lift_c", show_n_val=True, title_pad=34
        )
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, frameon=True, fontsize=8.0)

    fig.suptitle("Luật rủi ro đặc thù theo từng Cụm rủi ro cao (Train vs Val)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout(h_pad=2.8)
    fig.savefig(out_dir / "03_cluster_specific_rules.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. 04_dropout_profile_by_cluster.png + lưu bảng csv nền
    is_drop = df_train[P.TARGET_BIN] == 1
    cohorts = [
        ("Toàn trường", is_drop),
        ("Cụm 0\n(Khủng hoảng)", is_drop & (df_train["cluster_id"] == 0)),
        ("Cụm 1\n(Bỏ thi)", is_drop & (df_train["cluster_id"] == 1)),
        ("Cụm 2\n(Animation 0-CU)", is_drop & (df_train["cluster_id"] == 2)),
        ("Rủi ro ẩn C0\n(An toàn->C0)", is_drop & df_train["cluster_id"].isin([3, 4, 5]) & (df_train["kmeans_cluster_id"] == 0)),
    ]
    indicators = [
        ("tuition=Late", "tuition", lambda s: s == "Late"),
        ("debtor=Yes", "debtor", lambda s: s == "Yes"),
        ("scholarship=No", "scholarship", lambda s: s == "No"),
        ("age=>23", "age", lambda s: s == ">23"),
        ("gender=male", "gender", lambda s: s == "male"),
        ("attendance=Evening", "attendance", lambda s: s == "Evening"),
        ("admission_grade=Low", "admission_grade", lambda s: s == "Low"),
        ("sem1_approval=0pct", "sem1_approval", lambda s: s == "0pct"),
        ("sem2_approval=0pct", "sem2_approval", lambda s: s == "0pct"),
        ("sem1_without_eval>=1", "sem1_without_eval", lambda s: s == ">=1"),
        ("sem2_without_eval>=1", "sem2_without_eval", lambda s: s == ">=1"),
        ("no_cu_record=Yes", "no_cu_record", lambda s: s == "Yes"),
    ]

    col_labels = [f"{name}\n(n={int(m.sum())})" for name, m in cohorts]
    mat = pd.DataFrame(index=[ind[0] for ind in indicators], columns=col_labels, dtype=float)
    for ind_label, col, fn in indicators:
        for col_label, (_, mask) in zip(col_labels, cohorts):
            vals = fn(items_full_tr.loc[mask, col]).fillna(False)
            mat.loc[ind_label, col_label] = round(float(vals.mean() * 100.0), 1) if len(vals) else 0.0

    csv_mat = mat.copy()
    csv_mat.columns = [c.replace("\n", " ") for c in csv_mat.columns]
    csv_mat.index.name = "risk_indicator"
    csv_mat.to_csv(TAB_DIR / "dropout_profile_by_cluster.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Tỷ lệ xuất hiện trong nhóm Dropout (%)"},
        ax=ax,
    )
    ax.set_title("So sánh tỷ lệ các yếu tố rủi ro trong nhóm Dropout giữa các phân khúc (TRAIN)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Yếu tố rủi ro")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out_dir / "04_dropout_profile_by_cluster.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return csv_mat


def write_findings_report(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    spec: dict,
    tx_full_tr: pd.DataFrame,
    tx_early_tr: pd.DataFrame,
    global_full_df: pd.DataFrame,
    global_early_df: pd.DataFrame,
    cmp_df: pd.DataFrame,
    cluster_rules_df: pd.DataFrame,
    hidden_df: pd.DataFrame,
    val_summary_df: pd.DataFrame,
    dropout_profile_df: pd.DataFrame,
    out_dir: Path = OUT_DIR,
) -> Path:
    """Ghi báo cáo tổng hợp association_findings.txt (UTF-8) phục vụ Người 4 & Người 5."""
    lines: list[str] = []
    tr_base = float(df_train[P.TARGET_BIN].mean() * 100.0)
    va_base = float(df_val[P.TARGET_BIN].mean() * 100.0)

    lines.append("=" * 80)
    lines.append("0. CẤU HÌNH, CHỐNG RÒ RỈ & RỜI RẠC HÓA BIẾN (BƯỚC 1)")
    lines.append("=" * 80)
    lines.append(f"- Tập TRAIN: n={len(df_train)}, Dropout={int(df_train[P.TARGET_BIN].sum())} ({tr_base:.2f}%)")
    lines.append(f"- Tập VAL  : n={len(df_val)}, Dropout={int(df_val[P.TARGET_BIN].sum())} ({va_base:.2f}%) | Tập TEST được giữ kín.")
    lines.append(f"- Join 1-1 với student_clusters.csv theo student_id (4424 SV, 0 NaN).")
    lines.append(f"- Ngưỡng phân vị 33%/67% fit CHỈ trên TRAIN: {spec['quantile_cutoffs']}")
    lines.append(f"- Loại bỏ: vĩ mô {spec['excluded_cols']['macro']}, gần hằng số {spec['excluded_cols']['near_constant']}, "
                 f"danh mục chưa gán nhãn & cột đếm cộng tuyến cu*_approved/enrolled.")
    lines.append(f"- Cờ dương tính (chỉ phát sinh item khi có rủi ro, tránh luật nghịch lý như debtor=No): "
                 f"{spec['domain_bins']['positive_only_flags']}")
    lines.append(f"- Số item nhị phân: FULL={tx_full_tr.shape[1] - 1} items | EARLY={tx_early_tr.shape[1] - 1} items (0 cột sem2_*).")

    lines.append("\n" + "=" * 80)
    lines.append("1. ĐỐI CHỨNG FP-GROWTH VS APRIORI (TRÊN GLOBAL EARLY, min_support=0.05)")
    lines.append("=" * 80)
    lines.append(cmp_df.to_string(index=False))

    lines.append("\n" + "=" * 80)
    lines.append("2. LUẬT KẾT HỢP TOÀN CỤC - GLOBAL FULL & GLOBAL EARLY (BƯỚC 2)")
    lines.append("=" * 80)
    g_cols = ["antecedents_str", "count_train", "support", "confidence", "lift", "ant_count_val", "confidence_val", "lift_val", "val_status"]
    full_rob = int(global_full_df["robust_on_val"].sum())
    full_rob_pct = (full_rob / len(global_full_df) * 100.0) if len(global_full_df) else 0.0
    early_rob = int(global_early_df["robust_on_val"].sum())
    early_rob_pct = (early_rob / len(global_early_df) * 100.0) if len(global_early_df) else 0.0
    lines.append(f"\n[Global Full - đến kỳ 2] {len(global_full_df)} luật sau lọc thừa | {full_rob}/{len(global_full_df)} ({full_rob_pct:.1f}%) Robust trên VAL. Top 10:")
    lines.append(global_full_df[g_cols].head(10).to_string(index=False))
    lines.append(f"\n[Global Early - nhập học + kỳ 1] {len(global_early_df)} luật sau lọc thừa | {early_rob}/{len(global_early_df)} ({early_rob_pct:.1f}%) Robust trên VAL. Top 10:")
    lines.append(global_early_df[g_cols].head(10).to_string(index=False))
    lines.append("\n-> Diễn giải toàn cục:")
    if not global_early_df.empty:
        top_e = global_early_df.iloc[0]
        lines.append(
            f"   * Ngay từ sau kỳ 1 (Global Early), tổ hợp [{top_e['antecedents_str']}] dẫn đầu với "
            f"Confidence {top_e['confidence']*100:.1f}% ({int(top_e['support_count_train'])}/{int(top_e['count_train'])} SV train, "
            f"{int(top_e['both_count_val'])}/{int(top_e['ant_count_val'])} SV val, Lift={top_e['lift']:.2f})."
        )
    if len(global_early_df) >= 3:
        r2, r3 = global_early_df.iloc[1], global_early_df.iloc[2]
        lines.append(
            f"   * Nhóm yếu tố tài chính + học vụ kỳ 1 như [{r2['antecedents_str']}] "
            f"({r2['confidence']*100:.1f}% train, {r2['confidence_val']*100:.1f}% val) và [{r3['antecedents_str']}] "
            f"({r3['confidence']*100:.1f}% train, {r3['confidence_val']*100:.1f}% val) cho thấy cảnh báo sớm khả thi ngay sau kỳ 1."
        )
    sem2_zero = global_full_df[global_full_df["antecedents_str"] == "sem2_approval=0pct"]
    if not sem2_zero.empty:
        s2r = sem2_zero.iloc[0]
        lines.append(
            f"   * Ở cuối kỳ 2 (Global Full), chỉ riêng [sem2_approval=0pct] đã bao phủ {int(s2r['count_train'])} SV train "
            f"với Confidence {s2r['confidence']*100:.1f}% (val {s2r['confidence_val']*100:.1f}%)."
        )

    lines.append("\n" + "=" * 80)
    lines.append("3. LUẬT ĐẶC THÙ CHO 3 CỤM RỦI RO CAO (BƯỚC 3)")
    lines.append("=" * 80)
    c_cols = ["antecedents_str", "count_train", "confidence", "lift_in_cluster_train", "lift_vs_global_train",
              "ant_count_val", "confidence_val", "lift_in_cluster_val", "val_status"]
    for cid in HIGH_RISK_CLUSTERS:
        sub = cluster_rules_df[cluster_rules_df["cluster_id"] == cid]
        pname = sub["persona_name"].iloc[0]
        b_tr = sub["cluster_base_dropout_train"].iloc[0] * 100.0
        b_va = sub["cluster_base_dropout_val"].iloc[0] * 100.0
        lines.append(f"\n--- Cụm {cid}: {pname} (Dropout train={b_tr:.1f}%, val={b_va:.1f}%, {len(sub)} luật) ---")
        lines.append(sub[c_cols].head(8).to_string(index=False))

    lines.append("\n-> Diễn giải cơ chế riêng của từng cụm:")
    c0_sub = cluster_rules_df[cluster_rules_df["cluster_id"] == 0]
    c1_sub = cluster_rules_df[cluster_rules_df["cluster_id"] == 1]
    c2_sub = cluster_rules_df[cluster_rules_df["cluster_id"] == 2]
    if not c0_sub.empty:
        c0_base = c0_sub["cluster_base_dropout_train"].iloc[0] * 100.0
        c0_rob = int(c0_sub["robust_on_val"].sum())
        lines.append(
            f"   * Cụm 0 ({c0_base:.1f}% Dropout): Đã rơi vào khủng hoảng kép học lực + tài chính rất sớm; các luật kết hợp đầu vào thấp + tuổi >23 "
            f"+ rớt hết kỳ 1 hoặc chậm học phí đẩy rủi ro lên 98-100% ({c0_rob}/{len(c0_sub)} luật Robust trên VAL)."
        )
    if not c1_sub.empty:
        c1_base = c1_sub["cluster_base_dropout_train"].iloc[0] * 100.0
        c1_s2 = c1_sub[c1_sub["antecedents_str"] == "sem2_approval=0pct"]
        s2_note = (
            f" (sem2_approval=0pct đạt {c1_s2.iloc[0]['confidence']*100:.1f}% train, {c1_s2.iloc[0]['confidence_val']*100:.1f}% val)"
            if not c1_s2.empty else ""
        )
        lines.append(
            f"   * Cụm 1 ({c1_base:.1f}% Dropout): Nhóm vắng thi/bỏ đánh giá chỉ thực sự bỏ học hẳn khi sang kỳ 2 trượt về 0 môn đậu"
            f"{s2_note}, nhất là ở SV >23 tuổi hoặc không có học bổng."
        )
    if not c2_sub.empty:
        c2_base = c2_sub["cluster_base_dropout_train"].iloc[0] * 100.0
        c2_tui = c2_sub[c2_sub["antecedents_str"] == "tuition=Late"]
        tui_note = (
            f" (tuition=Late: {c2_tui.iloc[0]['confidence']*100:.1f}% train, {c2_tui.iloc[0]['confidence_val']*100:.1f}% val, "
            f"Lift_c train={c2_tui.iloc[0]['lift_in_cluster_train']:.2f}, val={c2_tui.iloc[0]['lift_in_cluster_val']:.2f})"
            if not c2_tui.empty else ""
        )
        lines.append(
            f"   * Cụm 2 ({c2_base:.1f}% Dropout - Animation thiếu dữ liệu môn học): 180 SV ngành Animation có toàn bộ 12 cột kỳ 1-2 bằng 0 trong dữ liệu gốc UCI "
            f"(nhưng 75 SV vẫn Graduate -> thiếu dữ liệu ghi nhận). Khi tự động loại cột học tập hằng số, yếu tố rủi ro bền vững thực sự là "
            f"chậm học phí{tui_note}, nợ (debtor=Yes) và không học bổng; ngược lại các luật không ổn định như displaced=No bị gắn nhãn Unstable trên VAL."
        )

    h_idx = hidden_df.set_index("metric")
    n_hid_tr = int(h_idx.loc["n_students", "hidden_c0_train"])
    lines.append("\n" + "=" * 80)
    lines.append(f"4. GIẢI MÃ NHÓM RỦI RO ẨN ({n_hid_tr} SV AN TOÀN K-PROTOTYPES NHƯNG C0 K-MEANS)")
    lines.append("=" * 80)
    lines.append(hidden_df.to_string(index=False))
    lines.append(
        f"\n-> Kết luận: {h_idx.loc['pct_sem1_approval!=0pct', 'hidden_c0_train']:.1f}% có đậu môn bình thường ở kỳ 1 và "
        f"{h_idx.loc['pct_tuition=UpToDate', 'hidden_c0_train']:.1f}% đóng học phí đúng hạn, nhưng "
        f"{h_idx.loc['pct_sem2_approval=0pct', 'hidden_c0_train']:.1f}% bị sem2_approval=0pct "
        f"(so với chỉ {h_idx.loc['pct_sem2_approval=0pct', 'safe_rest_train']:.1f}% ở nhóm an toàn còn lại) -> "
        f"đây là nhóm 'gãy gánh đột ngột ở kỳ 2' (Dropout {h_idx.loc['dropout_rate_pct', 'hidden_c0_train']:.1f}% train, "
        f"{h_idx.loc['dropout_rate_pct', 'hidden_c0_val']:.1f}% val)."
    )

    lines.append("\n" + "=" * 80)
    lines.append("5. TỔNG HỢP KIỂM CHỨNG VAL (BƯỚC 4) & PROFILE DROPOUT THEO CỤM")
    lines.append("=" * 80)
    lines.append(val_summary_df.to_string(index=False))
    lines.append("\nTỷ lệ xuất hiện (%) các yếu tố rủi ro trong nhóm Dropout theo từng phân khúc (TRAIN):")
    lines.append(dropout_profile_df.to_string())

    lines.append("\n" + "=" * 80)
    lines.append("6. BÀN GIAO CHO NGƯỜI 4 (PHÂN LỚP) & NGƯỜI 5 (XAI + BÁO CÁO)")
    lines.append("=" * 80)
    lines.append("- Bảng CSV: reports/association_rules/tables/{binning_spec.json, global_rules_full.csv, global_rules_early.csv, "
                 "apriori_vs_fpgrowth_check.csv, cluster_high_risk_rules.csv, hidden_risk_c0_profile.csv, validation_summary.csv, dropout_profile_by_cluster.csv}")
    lines.append("- Biểu đồ PNG: reports/association_rules/01..04_*.png")
    lines.append("- Lưu ý Người 4 (Hào): KHÔNG đưa cluster_id hay các luật/bin ở trên vào feature huấn luyện mô hình phân lớp cảnh báo sớm.")
    lines.append("- Lưu ý Người 5 (Duy): Kết hợp bộ luật Global Early + 3 cụm rủi ro cao + nhóm gãy gánh kỳ 2 (23 SV) với biểu đồ SHAP & Error Analysis để viết khuyến nghị can thiệp theo từng giai đoạn.")

    out_path = out_dir / "association_findings.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# ----------------------------------------------------------------------------
# 7. CHẠY TOÀN BỘ PIPELINE LUẬT KẾT HỢP (BƯỚC 1 -> BƯỚC 5)
# ----------------------------------------------------------------------------
def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df_train, df_val = load_joined_splits()

    tr_base = float(df_train[P.TARGET_BIN].mean())
    va_base = float(df_val[P.TARGET_BIN].mean())
    print("=" * 80)
    print("BƯỚC 1 -> BƯỚC 5: LUẬT KẾT HỢP TOÀN CỤC, 3 CỤM RỦI RO CAO, KIỂM CHỨNG & BÁO CÁO")
    print("=" * 80)
    print(f"Train: n={len(df_train)}, Dropout={int(df_train[P.TARGET_BIN].sum())} ({tr_base*100:.2f}%)")
    print(f"Val  : n={len(df_val)}, Dropout={int(df_val[P.TARGET_BIN].sum())} ({va_base*100:.2f}%)")

    # Bước 1: Fit ngưỡng CHỈ trên TRAIN, lưu binning_spec.json, transform train/val
    spec = fit_binning_spec(df_train)
    spec_path = TAB_DIR / "binning_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

    items_full_tr = apply_binning(df_train, spec, stage="full")
    items_full_va = apply_binning(df_val, spec, stage="full")
    items_early_tr = apply_binning(df_train, spec, stage="early")
    items_early_va = apply_binning(df_val, spec, stage="early")

    assert not any(c.startswith("sem2_") for c in items_early_tr.columns), "Early không được chứa cột sem2_*!"

    tx_full_tr = build_transaction_matrix(items_full_tr, df_train[P.TARGET_BIN])
    tx_full_va = build_transaction_matrix(items_full_va, df_val[P.TARGET_BIN])
    tx_early_tr = build_transaction_matrix(items_early_tr, df_train[P.TARGET_BIN])
    tx_early_va = build_transaction_matrix(items_early_va, df_val[P.TARGET_BIN])

    print(f"\n[Bước 1] Ngưỡng binning lưu tại: {spec_path}")
    print(f"Ma trận FULL : {tx_full_tr.shape[1] - 1} items | Ma trận EARLY: {tx_early_tr.shape[1] - 1} items")

    # Bước 2: Khai phá Global Full & Global Early -> Prune redundant -> Validate on VAL
    summary_rows = []

    def _run_global(name: str, tx_tr: pd.DataFrame, tx_va: pd.DataFrame, min_conf: float, out_name: str) -> pd.DataFrame:
        raw_rules = mine_dropout_rules(
            tx_tr, min_support=0.03, min_confidence=min_conf, min_lift=1.2, max_len=4
        )
        pruned_rules = prune_redundant_rules(raw_rules, min_conf_gain=0.02)
        val_rules = validate_rules_on_val(pruned_rules, tx_va)
        val_rules = annotate_val_stability(val_rules, min_ant_val=10)

        out_df = _format_rules_for_csv(val_rules)
        out_df.to_csv(TAB_DIR / out_name, index=False, encoding="utf-8-sig")
        summary_rows.append(
            _build_validation_summary_row(name, len(df_train), tr_base, len(df_val), va_base, len(raw_rules), val_rules)
        )

        n_robust = int(val_rules["robust_on_val"].sum())
        pct_robust = (n_robust / len(val_rules) * 100) if len(val_rules) else 0.0
        print(
            f"[Bước 2 - {name}] Trước lọc thừa: {len(raw_rules)} -> Sau lọc thừa: {len(val_rules)} "
            f"| Robust trên VAL: {n_robust}/{len(val_rules)} ({pct_robust:.1f}%)"
        )
        return out_df

    global_full_df = _run_global(
        "Global Full (đến kỳ 2)", tx_full_tr, tx_full_va, min_conf=0.55, out_name="global_rules_full.csv"
    )
    global_early_df = _run_global(
        "Global Early (nhập học + kỳ 1)", tx_early_tr, tx_early_va, min_conf=0.50, out_name="global_rules_early.csv"
    )

    cmp_df = verify_apriori_vs_fpgrowth(tx_early_tr, min_support=0.05, min_confidence=0.50, min_lift=1.2, max_len=4)
    cmp_df.to_csv(TAB_DIR / "apriori_vs_fpgrowth_check.csv", index=False, encoding="utf-8-sig")
    print(f"[Bước 2 - Đối chứng Apriori vs FP-Growth] exact_rule_set_match = {bool(cmp_df['exact_rule_set_match'].all())}")

    # Bước 3 & 4: Khai phá riêng 3 cụm rủi ro cao (0, 1, 2) + Nhóm rủi ro ẩn C0 + Tổng hợp kiểm chứng VAL
    cluster_rules_df, cluster_summaries = mine_high_risk_cluster_rules(df_train, df_val, items_full_tr, items_full_va)
    cluster_rules_df.to_csv(TAB_DIR / "cluster_high_risk_rules.csv", index=False, encoding="utf-8-sig")

    hidden_df = analyze_hidden_risk_group(df_train, df_val, items_full_tr, items_full_va)
    hidden_df.to_csv(TAB_DIR / "hidden_risk_c0_profile.csv", index=False, encoding="utf-8-sig")

    val_summary_df = pd.DataFrame(summary_rows + cluster_summaries)
    val_summary_df.to_csv(TAB_DIR / "validation_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[Bước 3 & 4 - Tổng hợp kiểm chứng trên tập VAL]:")
    print(val_summary_df.to_string(index=False))

    # Bước 5: Vẽ 4 biểu đồ & xuất association_findings.txt
    dropout_profile_df = plot_all(
        df_train, items_full_tr, global_full_df, global_early_df, cluster_rules_df, out_dir=OUT_DIR
    )
    findings_path = write_findings_report(
        df_train=df_train,
        df_val=df_val,
        spec=spec,
        tx_full_tr=tx_full_tr,
        tx_early_tr=tx_early_tr,
        global_full_df=global_full_df,
        global_early_df=global_early_df,
        cmp_df=cmp_df,
        cluster_rules_df=cluster_rules_df,
        hidden_df=hidden_df,
        val_summary_df=val_summary_df,
        dropout_profile_df=dropout_profile_df,
        out_dir=OUT_DIR,
    )

    pngs = sorted(OUT_DIR.glob("*.png"))
    csvs = sorted(TAB_DIR.glob("*"))
    print(f"\n[Bước 5] Đã xuất {len(pngs)} biểu đồ PNG tại {OUT_DIR}: {[p.name for p in pngs]}")
    print(f"[Bước 5] Đã xuất {len(csvs)} bảng/spec tại {TAB_DIR}: {[p.name for p in csvs]}")
    print(f"[Bước 5] Đã xuất báo cáo tóm tắt: {findings_path}")
    print("\n[HOÀN THÀNH TOÀN BỘ PHẦN CỦA HUY - SẴN SÀNG CHUYỂN SANG PHẦN PHÂN LỚP CỦA HÀO]")


if __name__ == "__main__":
    main()
