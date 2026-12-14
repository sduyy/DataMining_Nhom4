"""
classification.py - Phân lớp & Thực nghiệm cảnh báo sớm nguy cơ sinh viên bỏ học (Hào).
=========================================================================================
Chạy bằng .venv: .\\.venv\\Scripts\\python.exe src/classification.py

Quy tắc chống rò rỉ dữ liệu:
  * Mọi tiền xử lý (OneHot, StandardScaler, OrdinalEncoder) nằm trong Pipeline và CHỈ fit trên TRAIN.
  * KHÔNG dùng `cluster_id` làm feature (vì cụm dùng dữ liệu `sem2` và fit trên toàn `train`).
  * Tập `test` được khóa kín hoàn toàn ở Bước 1..3; chỉ đánh giá 1 lần duy nhất ở Bước 4.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as P

for _w in (FutureWarning, UserWarning):
    warnings.filterwarnings("ignore", category=_w)
sns.set_theme(style="whitegrid", font_scale=0.92)

# ----------------------------------------------------------------------------
# 0. CẤU HÌNH & HẰNG SỐ
# ----------------------------------------------------------------------------
OUT_DIR = P.ROOT / "reports" / "classification"
TAB_DIR = OUT_DIR / "tables"
MODEL_DIR = P.ROOT / "models"

STAGE_CONFIGS = [
    ("enroll_strict", "enroll", True),
    ("enroll_full", "enroll", False),
    ("sem1", "sem1", False),
    ("sem2", "sem2", False),
]
EXPECTED_N_FEATURES = {
    "enroll_strict": 22,
    "enroll_full": 24,
    "sem1": 30,
    "sem2": 36,
}
EXPECTED_ENGINEERED_FEATURES = {
    "enroll_strict": 24,
    "enroll_full": 26,
    "sem1": 36,
    "sem2": 48,
}
ENGINEERED_BIN_COLS = {
    "is_mature_23plus",
    "no_cu_record_1",
    "sem1_zero_approved",
    "sem2_zero_approved",
}
STEP2_FEATURE_DECISION = {("binary", "sem2"): "engineered"}
TARGETS = ("binary", "multi")
FORBIDDEN_COLS = {P.TARGET_COL, P.TARGET_BIN, P.ID_COL, "cluster_id"}
METRIC_KEYS = (
    "recall_dropout",
    "precision_dropout",
    "f1_dropout",
    "macro_f1",
    "pr_auc_dropout",
    "roc_auc_dropout",
)


# ----------------------------------------------------------------------------
# 1. ĐỘ ĐO ĐÁNH GIÁ & KHỞI TẠO 5 MÔ HÌNH BASELINE
# ----------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, dropout_proba: np.ndarray, target: str) -> dict[str, float]:
    """
    Tính bộ độ đo chuẩn cho cả bài toán nhị phân (Dropout=1) và 3 lớp (Dropout=0).
    Ưu tiên Recall của lớp Dropout, Macro-F1 và PR-AUC.
    """
    drop_cls = 1 if target == "binary" else P.CLASS_TO_INT["Dropout"]
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    y_drop_bin = (y_true_arr == drop_cls).astype(int)
    pred_drop_bin = (y_pred_arr == drop_cls).astype(int)

    return {
        "recall_dropout": float(recall_score(y_drop_bin, pred_drop_bin, zero_division=0)),
        "precision_dropout": float(precision_score(y_drop_bin, pred_drop_bin, zero_division=0)),
        "f1_dropout": float(f1_score(y_drop_bin, pred_drop_bin, zero_division=0)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "pr_auc_dropout": float(average_precision_score(y_drop_bin, dropout_proba)),
        "roc_auc_dropout": float(roc_auc_score(y_drop_bin, dropout_proba)),
    }


def build_baseline_models(target: str) -> list[tuple[str, str, object, bool]]:
    """Trả về danh sách (tên_model, kiểu_encoding, estimator, có_dùng_sample_weight)."""
    eval_metric = "logloss" if target == "binary" else "mlogloss"
    return [
        (
            "LogReg",
            "onehot",
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=P.SEED),
            False,
        ),
        (
            "DecisionTree",
            "tree",
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=P.SEED),
            False,
        ),
        (
            "RandomForest",
            "tree",
            RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=P.SEED),
            False,
        ),
        (
            "XGBoost",
            "tree",
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric=eval_metric,
                n_jobs=-1,
                random_state=P.SEED,
            ),
            True,
        ),
        (
            "LightGBM",
            "tree",
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                n_jobs=-1,
                random_state=P.SEED,
                verbose=-1,
            ),
            False,
        ),
    ]


def build_ablation_models(target: str, balanced: bool) -> list[tuple[str, str, object, bool]]:
    """4 mô hình chính cho Bước 2 với tùy chọn bật/tắt cân bằng trọng số lớp."""
    eval_metric = "logloss" if target == "binary" else "mlogloss"
    cw = "balanced" if balanced else None
    return [
        (
            "LogReg",
            "onehot",
            LogisticRegression(max_iter=2000, class_weight=cw, random_state=P.SEED),
            False,
        ),
        (
            "RandomForest",
            "tree",
            RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=-1, random_state=P.SEED),
            False,
        ),
        (
            "XGBoost",
            "tree",
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric=eval_metric,
                n_jobs=-1,
                random_state=P.SEED,
            ),
            balanced,
        ),
        (
            "LightGBM",
            "tree",
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                class_weight=cw,
                n_jobs=-1,
                random_state=P.SEED,
                verbose=-1,
            ),
            False,
        ),
    ]


# ----------------------------------------------------------------------------
# 2. ĐẶC TRƯNG NGHIỆP VỤ & PREPROCESSOR MỞ RỘNG (CHỐNG RÒ RỈ THEO MỐC)
# ----------------------------------------------------------------------------
def add_domain_features(X: pd.DataFrame, stage: str) -> pd.DataFrame:
    """
    Tạo thêm đặc trưng nghiệp vụ theo từng dòng và CHỈ dùng cột hợp lệ của `stage`:
      - enroll: grade_diff_adm_prev, is_mature_23plus
      - sem1  : thêm approval_rate_1, eval_per_enrolled_1, no_cu_record_1, sem1_zero_approved
      - sem2  : thêm approval_rate_2, eval_per_enrolled_2, sem2_zero_approved,
                delta_approval_2_1, delta_grade_2_1, total_approved_12
    """
    if stage not in P.STAGES:
        raise ValueError(f"stage không hợp lệ: {stage}")

    out = X.copy()
    out["grade_diff_adm_prev"] = out["admission_grade"] - out["previous_qualification_grade"]
    out["is_mature_23plus"] = (out["age_at_enrollment"] > 23).astype(int)

    if stage in ("sem1", "sem2"):
        enr1 = out["cu1_enrolled"].replace(0, np.nan)
        out["approval_rate_1"] = (out["cu1_approved"] / enr1).fillna(0.0).clip(0.0, 1.5)
        out["eval_per_enrolled_1"] = (out["cu1_evaluations"] / enr1).fillna(0.0).clip(0.0, 5.0)
        out["no_cu_record_1"] = (out["cu1_enrolled"] == 0).astype(int)
        out["sem1_zero_approved"] = ((out["cu1_enrolled"] > 0) & (out["cu1_approved"] == 0)).astype(int)

    if stage == "sem2":
        enr2 = out["cu2_enrolled"].replace(0, np.nan)
        out["approval_rate_2"] = (out["cu2_approved"] / enr2).fillna(0.0).clip(0.0, 1.5)
        out["eval_per_enrolled_2"] = (out["cu2_evaluations"] / enr2).fillna(0.0).clip(0.0, 5.0)
        out["sem2_zero_approved"] = ((out["cu2_enrolled"] > 0) & (out["cu2_approved"] == 0)).astype(int)
        out["delta_approval_2_1"] = out["approval_rate_2"] - out["approval_rate_1"]
        out["delta_grade_2_1"] = out["cu2_grade"] - out["cu1_grade"]
        out["total_approved_12"] = out["cu1_approved"] + out["cu2_approved"]

    assert np.isfinite(out.to_numpy(dtype=np.float64)).all(), "Phát hiện NaN/Inf sau khi tạo đặc trưng!"
    if stage == "enroll":
        bad = [c for c in out.columns if c.startswith(("cu1_", "cu2_", "sem1_", "sem2_", "approval_rate_", "delta_"))]
        assert not bad, f"Rò rỉ đặc trưng tương lai vào mốc enroll: {bad}"
    elif stage == "sem1":
        bad = [c for c in out.columns if c.startswith(("cu2_", "sem2_", "delta_", "approval_rate_2", "total_approved_12"))]
        assert not bad, f"Rò rỉ đặc trưng kỳ 2 vào mốc sem1: {bad}"

    return out


def build_preprocessor_for_columns(
    cols: list[str],
    encoding: str = "tree",
    min_freq: float = 0.01,
) -> ColumnTransformer:
    """Bộ tiền xử lý khớp hoàn toàn `preprocess.build_preprocessor` nhưng hỗ trợ thêm cột phát sinh."""
    nom = [c for c in P.NOMINAL_COLS if c in cols]
    binr = [c for c in cols if c in P.BINARY_COLS or c in ENGINEERED_BIN_COLS]
    ordi = [c for c in P.ORDINAL_COLS if c in cols]
    num = [c for c in cols if c not in nom and c not in binr and c not in ordi]

    if encoding == "onehot":
        transformers = [
            ("nom", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq, sparse_output=False), nom),
            ("num", StandardScaler(), num + ordi),
            ("bin", "passthrough", binr),
        ]
    elif encoding == "tree":
        transformers = [
            ("nom", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), nom),
            ("num", "passthrough", num + ordi),
            ("bin", "passthrough", binr),
        ]
    else:
        raise ValueError("encoding phải là 'onehot' hoặc 'tree'.")

    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


# ----------------------------------------------------------------------------
# 3. ĐÁNH GIÁ 5-FOLD CV (CHỈ TRÊN TRAIN) + ĐÁNH GIÁ TRÊN VAL
# ----------------------------------------------------------------------------
def _fit_and_predict_flex(
    cols: list[str],
    target: str,
    encoding: str,
    estimator: object,
    uses_sw: bool,
    imbalance_strategy: str,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_eval: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit Pipeline (hoặc ImbPipeline với SMOTE bên trong fold) trên (X_fit, y_fit)
    và trả về (y_pred, dropout_proba) trên X_eval.
    """
    eff_encoding = "onehot" if imbalance_strategy == "smote_onehot" else encoding
    pre = build_preprocessor_for_columns(cols, encoding=eff_encoding)
    clf = clone(estimator)

    if imbalance_strategy == "smote_onehot":
        pipe = ImbPipeline([("pre", pre), ("smote", SMOTE(random_state=P.SEED)), ("clf", clf)])
        pipe.fit(X_fit, y_fit)
    elif imbalance_strategy == "class_weight":
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        if uses_sw:
            sw = compute_sample_weight("balanced", y_fit)
            pipe.fit(X_fit, y_fit, clf__sample_weight=sw)
        else:
            pipe.fit(X_fit, y_fit)
    elif imbalance_strategy == "none":
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_fit, y_fit)
    else:
        raise ValueError(f"imbalance_strategy không hợp lệ: {imbalance_strategy}")

    y_pred = pipe.predict(X_eval)
    proba = pipe.predict_proba(X_eval)
    classes = list(pipe.named_steps["clf"].classes_)
    drop_cls = 1 if target == "binary" else P.CLASS_TO_INT["Dropout"]
    drop_proba = proba[:, classes.index(drop_cls)]
    assert 0.0 <= float(drop_proba.min()) and float(drop_proba.max()) <= 1.0, "Xác suất Dropout ngoài [0, 1]!"
    return y_pred, drop_proba


def evaluate_experiment(
    stage_key: str,
    stage: str,
    strict: bool,
    target: str,
    model_name: str,
    encoding: str,
    estimator: object,
    uses_sw: bool,
    imbalance_strategy: str,
    feature_set: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    cv,
) -> dict:
    """Chấm điểm 1 cấu hình thí nghiệm qua 5-fold CV trên TRAIN và 1 lần thi thử trên VAL."""
    t0 = time.perf_counter()
    cols = list(X_tr.columns)
    eff_encoding = "onehot" if imbalance_strategy == "smote_onehot" else encoding

    fold_rows = []
    for tr_idx, va_idx in cv.split(X_tr, y_tr):
        X_f_tr, y_f_tr = X_tr.iloc[tr_idx], y_tr.iloc[tr_idx]
        X_f_va, y_f_va = X_tr.iloc[va_idx], y_tr.iloc[va_idx]
        pred_f, prob_f = _fit_and_predict_flex(
            cols, target, eff_encoding, estimator, uses_sw, imbalance_strategy, X_f_tr, y_f_tr, X_f_va
        )
        fold_rows.append(compute_metrics(y_f_va, pred_f, prob_f, target))
    fold_df = pd.DataFrame(fold_rows)

    pred_va, prob_va = _fit_and_predict_flex(
        cols, target, eff_encoding, estimator, uses_sw, imbalance_strategy, X_tr, y_tr, X_va
    )
    val_metrics = compute_metrics(y_va, pred_va, prob_va, target)

    row = {
        "target": target,
        "stage_key": stage_key,
        "stage": stage,
        "strict": strict,
        "feature_set": feature_set,
        "n_features": int(X_tr.shape[1]),
        "model": model_name,
        "encoding": eff_encoding,
        "imbalance_strategy": imbalance_strategy,
    }
    for k in METRIC_KEYS:
        row[f"cv_{k}_mean"] = round(float(fold_df[k].mean()), 4)
        row[f"cv_{k}_std"] = round(float(fold_df[k].std(ddof=1)), 4)
    for k in METRIC_KEYS:
        row[f"val_{k}"] = round(float(val_metrics[k]), 4)
    row["runtime_sec"] = round(time.perf_counter() - t0, 2)
    return row


def evaluate_single_model(
    stage_key: str,
    stage: str,
    strict: bool,
    target: str,
    model_name: str,
    encoding: str,
    estimator: object,
    uses_sw: bool,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    cv,
) -> dict:
    """Wrapper tương thích cho Bước 1 (dùng class_weight + raw features)."""
    return evaluate_experiment(
        stage_key=stage_key,
        stage=stage,
        strict=strict,
        target=target,
        model_name=model_name,
        encoding=encoding,
        estimator=estimator,
        uses_sw=uses_sw,
        imbalance_strategy="class_weight",
        feature_set="raw",
        X_tr=X_tr,
        y_tr=y_tr,
        X_va=X_va,
        y_va=y_va,
        cv=cv,
    )


# ----------------------------------------------------------------------------
# 3. KIỂM TRA TỰ ĐỘNG (SANITY CHECKS) & CHẠY BƯỚC 1
# ----------------------------------------------------------------------------
def run_step1_sanity_checks(res_df: pd.DataFrame) -> None:
    """Kiểm tra toàn vẹn kết quả Bước 1 và đảm bảo không có bất thường / rò rỉ."""
    assert len(res_df) == 40, f"Kỳ vọng 40 lượt chạy (5 model x 4 mốc x 2 bài toán), nhận {len(res_df)}."

    metric_cols = [c for c in res_df.columns if c.startswith(("cv_", "val_"))]
    assert int(res_df[metric_cols].isna().sum().sum()) == 0, "Phát hiện giá trị NaN trong bảng kết quả!"
    assert float(res_df[metric_cols].min().min()) >= 0.0 and float(res_df[metric_cols].max().max()) <= 1.0, (
        "Có chỉ số nằm ngoài đoạn [0, 1]!"
    )

    # Mọi mô hình phải vượt mức đoán ngẫu nhiên PR-AUC (~0.321)
    assert (res_df["cv_pr_auc_dropout_mean"] > 0.321).all() and (res_df["val_pr_auc_dropout"] > 0.321).all(), (
        "Có mô hình không vượt mức PR-AUC ngẫu nhiên (0.321)!"
    )

    # Kiểm tra tiến triển đơn điệu qua 4 mốc: enroll_strict < enroll_full < sem1 < sem2
    stage_order = [s[0] for s in STAGE_CONFIGS]
    for tgt in TARGETS:
        best_pr = (
            res_df[res_df["target"] == tgt]
            .groupby("stage_key")["val_pr_auc_dropout"]
            .max()
            .reindex(stage_order)
        )
        assert best_pr.is_monotonic_increasing, (
            f"PR-AUC tốt nhất không tăng dần qua 4 mốc ở bài toán '{tgt}': {best_pr.to_dict()}"
        )

    print("\n" + "-" * 80)
    print("[TEST PASS] Kiểm tra toàn vẹn dữ liệu: 3096 train / 664 val, đúng 22/24/30/36 cột, 0 NaN, 0 cột cấm.")
    print("[TEST PASS] Kiểm tra đủ 40 lượt chạy (5 model x 4 mốc x 2 bài toán), toàn bộ chỉ số hợp lệ trong [0, 1].")
    print("[TEST PASS] Mọi mô hình vượt baseline ngẫu nhiên (PR-AUC > 0.321) và PR-AUC tăng dần theo 4 mốc thời gian.")
    print("[TEST PASS] Tập TEST (664 SV) vẫn khóa kín hoàn toàn; cluster_id không được đưa vào feature.")
    print("-" * 80)


def run_step1_baseline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy toàn bộ benchmark Bước 1 trên TRAIN (5-fold CV) & VAL, lưu bảng kết quả."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    cv = P.get_cv(5)
    rows = []

    t_start = time.perf_counter()
    for target in TARGETS:
        models = build_baseline_models(target)
        for stage_key, stage, strict in STAGE_CONFIGS:
            X_tr, y_tr = P.load_split(stage, "train", target=target, strict=strict)
            X_va, y_va = P.load_split(stage, "val", target=target, strict=strict)

            assert len(X_tr) == 3096 and len(X_va) == 664, f"Kích thước tập bất thường ở {stage_key}!"
            assert X_tr.shape[1] == EXPECTED_N_FEATURES[stage_key], (
                f"Kỳ vọng {EXPECTED_N_FEATURES[stage_key]} cột ở {stage_key}, nhận {X_tr.shape[1]}."
            )
            assert not (set(X_tr.columns) & FORBIDDEN_COLS), "Phát hiện cột cấm rò rỉ trong tập feature!"
            assert int(X_tr.isna().sum().sum()) == 0 and int(X_va.isna().sum().sum()) == 0, "Có NaN trong dữ liệu!"

            for model_name, encoding, estimator, uses_sw in models:
                rows.append(
                    evaluate_single_model(
                        stage_key, stage, strict, target, model_name, encoding, estimator, uses_sw,
                        X_tr, y_tr, X_va, y_va, cv,
                    )
                )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TAB_DIR / "step1_baseline_results.csv", index=False, encoding="utf-8-sig")

    stage_rank = {s[0]: i for i, s in enumerate(STAGE_CONFIGS)}
    best_df = (
        res_df.sort_values(["target", "stage_key", "val_pr_auc_dropout", "val_recall_dropout"], ascending=[True, True, False, False])
        .groupby(["target", "stage_key"], as_index=False)
        .first()
    )
    best_df["_ord"] = best_df["stage_key"].map(stage_order_map := stage_rank)
    best_df = best_df.sort_values(["target", "_ord"]).drop(columns="_ord").reset_index(drop=True)
    best_df.to_csv(TAB_DIR / "step1_best_by_stage.csv", index=False, encoding="utf-8-sig")

    run_step1_sanity_checks(res_df)
    total_sec = round(time.perf_counter() - t_start, 2)
    print(f"Tổng thời gian chạy Bước 1: {total_sec:.2f} giây")
    return res_df, best_df


# ----------------------------------------------------------------------------
# 4. BƯỚC 3: TINH CHỈNH THAM SỐ (5-FOLD CV) & NGƯỠNG CẢNH BÁO 3 MỨC ĐỎ/VÀNG/XANH
# ----------------------------------------------------------------------------
MODEL_ENCODING = {
    "LogReg": "onehot",
    "RandomForest": "tree",
    "XGBoost": "tree",
    "LightGBM": "tree",
}

TUNING_PARAM_GRIDS = {
    "LogReg": [
        {"C": 1.0},
        {"C": 0.03},
        {"C": 0.1},
        {"C": 0.3},
        {"C": 3.0},
        {"C": 10.0},
    ],
    "RandomForest": [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"n_estimators": 400, "max_depth": 15, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 400, "max_depth": 12, "min_samples_leaf": 3, "max_features": "sqrt"},
        {"n_estimators": 400, "max_depth": 12, "min_samples_leaf": 3, "max_features": 0.4},
        {"n_estimators": 400, "max_depth": 10, "min_samples_leaf": 5, "max_features": 0.4},
        {"n_estimators": 400, "max_depth": 8, "min_samples_leaf": 5, "max_features": 0.5},
    ],
    "XGBoost": [
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.75, "reg_lambda": 2.0},
        {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 2, "subsample": 0.8, "colsample_bytree": 0.75, "reg_lambda": 2.0},
        {"n_estimators": 400, "learning_rate": 0.02, "max_depth": 4, "min_child_weight": 5, "subsample": 0.75, "colsample_bytree": 0.7, "reg_lambda": 3.0},
        {"n_estimators": 250, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.8, "reg_lambda": 5.0},
        {"n_estimators": 400, "learning_rate": 0.02, "max_depth": 5, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 1.5},
    ],
    "LightGBM": [
        {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.0},
        {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.75, "reg_lambda": 2.0},
        {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 20, "min_child_samples": 25, "subsample": 0.85, "colsample_bytree": 0.8, "reg_lambda": 2.0},
        {"n_estimators": 400, "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 3.0},
        {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 23, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.75, "reg_lambda": 5.0},
        {"n_estimators": 300, "learning_rate": 0.04, "num_leaves": 20, "min_child_samples": 20, "subsample": 0.85, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    ],
}


def make_tuned_estimator(model_name: str, params: dict, target: str) -> tuple[object, bool]:
    """Khởi tạo estimator từ tên model + dict siêu tham số (có bật cân bằng lớp)."""
    if model_name == "LogReg":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=P.SEED, **params), False
    if model_name == "RandomForest":
        return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=P.SEED, **params), False
    if model_name == "XGBoost":
        eval_metric = "logloss" if target == "binary" else "mlogloss"
        return XGBClassifier(eval_metric=eval_metric, n_jobs=-1, random_state=P.SEED, **params), True
    if model_name == "LightGBM":
        return LGBMClassifier(class_weight="balanced", n_jobs=-1, random_state=P.SEED, verbose=-1, **params), False
    raise ValueError(f"model_name không hợp lệ: {model_name}")


def _extract_dropout_proba(clf: object, proba: np.ndarray, target: str) -> np.ndarray:
    classes = list(clf.classes_)
    drop_cls = 1 if target == "binary" else P.CLASS_TO_INT["Dropout"]
    drop_proba = proba[:, classes.index(drop_cls)]
    assert 0.0 <= float(drop_proba.min()) and float(drop_proba.max()) <= 1.0, "Xác suất Dropout ngoài [0, 1]!"
    return drop_proba


def tune_models_for_stage(
    stage_key: str,
    stage: str,
    strict: bool,
    target: str,
    feature_set: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    cv,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """
    Tinh chỉnh tham số cho 4 họ mô hình bằng 5-fold CV CHỈ trên TRAIN,
    chọn cấu hình tốt nhất theo `cv_pr_auc_dropout_mean`, sau đó fit lại toàn TRAIN và chấm trên VAL.
    """
    cols = list(X_tr.columns)
    folds = list(cv.split(X_tr, y_tr))

    # Tiền xử lý sẵn từng fold và toàn train 1 lần cho mỗi kiểu encoding (fit riêng hoàn toàn trên phần train)
    prepared: dict[str, dict] = {}
    for enc in ("onehot", "tree"):
        fold_data = []
        for tr_idx, va_idx in folds:
            pre_f = build_preprocessor_for_columns(cols, encoding=enc)
            X_f_tr = pre_f.fit_transform(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
            X_f_va = pre_f.transform(X_tr.iloc[va_idx])
            y_f_tr = y_tr.iloc[tr_idx]
            y_f_va = y_tr.iloc[va_idx]
            sw_f_tr = compute_sample_weight("balanced", y_f_tr)
            fold_data.append((X_f_tr, y_f_tr, sw_f_tr, X_f_va, y_f_va))

        pre_full = build_preprocessor_for_columns(cols, encoding=enc)
        X_tr_t = pre_full.fit_transform(X_tr, y_tr)
        X_va_t = pre_full.transform(X_va)
        sw_full = compute_sample_weight("balanced", y_tr)
        prepared[enc] = {"folds": fold_data, "full": (X_tr_t, y_tr, sw_full, X_va_t)}

    rows: list[dict] = []
    val_probas: dict[str, np.ndarray] = {}

    for model_name, grid in TUNING_PARAM_GRIDS.items():
        t0 = time.perf_counter()
        enc = MODEL_ENCODING[model_name]
        fold_data = prepared[enc]["folds"]
        X_tr_t, y_full_tr, sw_full, X_va_t = prepared[enc]["full"]

        best_score = (-1.0, -1.0)
        best_params: dict | None = None
        best_fold_df: pd.DataFrame | None = None

        for params in grid:
            fold_rows = []
            for X_f_tr, y_f_tr, sw_f_tr, X_f_va, y_f_va in fold_data:
                clf, uses_sw = make_tuned_estimator(model_name, params, target)
                if uses_sw:
                    clf.fit(X_f_tr, y_f_tr, sample_weight=sw_f_tr)
                else:
                    clf.fit(X_f_tr, y_f_tr)
                pred_f = clf.predict(X_f_va)
                prob_f = _extract_dropout_proba(clf, clf.predict_proba(X_f_va), target)
                fold_rows.append(compute_metrics(y_f_va, pred_f, prob_f, target))
            fold_df = pd.DataFrame(fold_rows)
            score = (float(fold_df["pr_auc_dropout"].mean()), float(fold_df["macro_f1"].mean()))
            if score > best_score:
                best_score = score
                best_params = params
                best_fold_df = fold_df

        # Fit lại cấu hình tốt nhất trên toàn TRAIN -> chấm 1 lần trên VAL
        clf_best, uses_sw = make_tuned_estimator(model_name, best_params, target)
        if uses_sw:
            clf_best.fit(X_tr_t, y_full_tr, sample_weight=sw_full)
        else:
            clf_best.fit(X_tr_t, y_full_tr)
        pred_va = clf_best.predict(X_va_t)
        prob_va = _extract_dropout_proba(clf_best, clf_best.predict_proba(X_va_t), target)
        val_metrics = compute_metrics(y_va, pred_va, prob_va, target)
        val_probas[model_name] = prob_va

        row = {
            "target": target,
            "stage_key": stage_key,
            "stage": stage,
            "strict": strict,
            "feature_set": feature_set,
            "n_features": int(X_tr.shape[1]),
            "model": model_name,
            "encoding": enc,
            "n_candidates_cv": len(grid),
            "best_params_json": json.dumps(best_params, ensure_ascii=False),
        }
        for k in METRIC_KEYS:
            row[f"cv_{k}_mean"] = round(float(best_fold_df[k].mean()), 4)
            row[f"cv_{k}_std"] = round(float(best_fold_df[k].std(ddof=1)), 4)
        for k in METRIC_KEYS:
            row[f"val_{k}"] = round(float(val_metrics[k]), 4)
        row["runtime_sec"] = round(time.perf_counter() - t0, 2)
        rows.append(row)

    return rows, val_probas


def calibrate_thresholds_and_tiers(
    stage_key: str,
    model_name: str,
    y_va: pd.Series,
    prob_va: np.ndarray,
) -> tuple[list[dict], list[dict], dict]:
    """
    Bước 3B (trên VAL):
      - So sánh 3 điểm ngưỡng: default_0.50, f2_optimal, recall_85_target.
      - Thiết kế ngưỡng 3 vùng cảnh báo: Xanh (An toàn), Vàng (Theo dõi), Đỏ (Can thiệp ngay).
    """
    y_arr = np.asarray(y_va, dtype=int)
    n_total = len(y_arr)
    n_drop_total = int(y_arr.sum())

    grid = [round(float(t), 2) for t in np.arange(0.15, 0.851, 0.01)]
    sweep = []
    for t in grid:
        pred = (prob_va >= t).astype(int)
        rec = float(recall_score(y_arr, pred, zero_division=0))
        prec = float(precision_score(y_arr, pred, zero_division=0))
        f1 = float(f1_score(y_arr, pred, zero_division=0))
        f2 = float(fbeta_score(y_arr, pred, beta=2, zero_division=0))
        mf1 = float(f1_score(y_arr, pred, average="macro", zero_division=0))
        alert_rate = float(pred.mean())
        sweep.append({
            "threshold": t,
            "recall": rec,
            "precision": prec,
            "f1": f1,
            "f2": f2,
            "macro_f1": mf1,
            "alert_rate": alert_rate,
            "n_alert": int(pred.sum()),
        })
    sw_df = pd.DataFrame(sweep)

    row_def = sw_df.loc[sw_df["threshold"] == 0.50].iloc[0]
    row_f2 = sw_df.sort_values(["f2", "recall"], ascending=False).iloc[0]
    cand_r85 = sw_df[sw_df["recall"] >= 0.85]
    if not cand_r85.empty:
        row_r85 = cand_r85.sort_values(["threshold", "precision"], ascending=False).iloc[0]
    else:
        row_r85 = sw_df.sort_values(["recall", "precision"], ascending=False).iloc[0]

    thresh_rows = []
    for op_name, r in (
        ("default_0.50", row_def),
        ("f2_optimal", row_f2),
        ("recall_85_target", row_r85),
    ):
        thresh_rows.append({
            "stage_key": stage_key,
            "model": model_name,
            "operating_point": op_name,
            "threshold": round(float(r["threshold"]), 2),
            "val_recall_dropout": round(float(r["recall"]), 4),
            "val_precision_dropout": round(float(r["precision"]), 4),
            "val_f1_dropout": round(float(r["f1"]), 4),
            "val_f2_dropout": round(float(r["f2"]), 4),
            "val_macro_f1": round(float(r["macro_f1"]), 4),
            "alert_rate_pct": round(float(r["alert_rate"]) * 100.0, 1),
            "n_alert_val": int(r["n_alert"]),
        })

    # Hiệu chỉnh ngưỡng 3 mức Đỏ / Vàng / Xanh
    t_yellow = float(row_r85["threshold"])
    red_cands = sw_df[(sw_df["threshold"] > t_yellow + 0.05) & (sw_df["precision"] >= 0.80) & (sw_df["alert_rate"] >= 0.05)]
    if red_cands.empty:
        red_cands = sw_df[(sw_df["threshold"] > t_yellow + 0.08) & (sw_df["precision"] >= 0.65) & (sw_df["alert_rate"] >= 0.05)]
    if not red_cands.empty:
        t_red = float(red_cands.sort_values(["recall", "threshold"], ascending=[False, True]).iloc[0]["threshold"])
    else:
        t_red = round(min(0.80, max(t_yellow + 0.15, float(np.quantile(prob_va, 0.80)))), 2)

    assert 0.05 < t_yellow < t_red < 0.95, f"Ngưỡng phân tầng bất thường tại {stage_key}: {t_yellow}, {t_red}"

    tier_defs = [
        ("Đỏ (Nguy cơ rất cao)", prob_va >= t_red, f">= {t_red:.2f}"),
        ("Vàng (Cần theo dõi)", (prob_va >= t_yellow) & (prob_va < t_red), f"[{t_yellow:.2f}, {t_red:.2f})"),
        ("Xanh (An toàn)", prob_va < t_yellow, f"< {t_yellow:.2f}"),
    ]
    tier_rows = []
    for tier_name, mask, rule_str in tier_defs:
        n_sv = int(mask.sum())
        n_dr = int(y_arr[mask].sum())
        tier_rows.append({
            "stage_key": stage_key,
            "model": model_name,
            "tier": tier_name,
            "prob_range": rule_str,
            "n_students": n_sv,
            "pct_students": round(n_sv / n_total * 100.0, 1),
            "n_dropout": n_dr,
            "actual_dropout_pct": round(n_dr / n_sv * 100.0, 1) if n_sv else 0.0,
            "capture_of_total_dropouts_pct": round(n_dr / n_drop_total * 100.0, 1),
        })

    thresholds_meta = {
        "t_f2": round(float(row_f2["threshold"]), 2),
        "t_yellow": round(t_yellow, 2),
        "t_red": round(t_red, 2),
    }
    return thresh_rows, tier_rows, thresholds_meta


def run_step3_sanity_checks(
    df_3a: pd.DataFrame,
    winners_df: pd.DataFrame,
    df_3b_thresh: pd.DataFrame,
    df_3b_tiers: pd.DataFrame,
    frozen_configs: dict,
) -> None:
    """Kiểm tra toàn vẹn Bước 3A & 3B và tính đơn điệu của thang cảnh báo 3 mức."""
    assert len(df_3a) == 32, f"Kỳ vọng 32 dòng ở step3a_tuned_models, nhận {len(df_3a)}."
    assert len(winners_df) == 8, f"Kỳ vọng 8 mô hình chiến thắng, nhận {len(winners_df)}."
    assert len(df_3b_thresh) == 12, f"Kỳ vọng 12 dòng ngưỡng (4 mốc x 3 điểm), nhận {len(df_3b_thresh)}."
    assert len(df_3b_tiers) == 12, f"Kỳ vọng 12 dòng tầng rủi ro (4 mốc x 3 mức), nhận {len(df_3b_tiers)}."

    mcols = [c for c in df_3a.columns if c.startswith(("cv_", "val_"))]
    assert int(df_3a[mcols].isna().sum().sum()) == 0, "Có NaN ở bảng step3a_tuned_models!"
    assert float(df_3a[mcols].min().min()) >= 0.0 and float(df_3a[mcols].max().max()) <= 1.0, "Chỉ số Bước 3 ngoài [0, 1]!"

    assert len(frozen_configs) == 8, f"Kỳ vọng 8 cấu hình đóng băng, nhận {len(frozen_configs)}."
    for sk, _, _ in STAGE_CONFIGS:
        sub_t = df_3b_tiers[df_3b_tiers["stage_key"] == sk].set_index("tier")
        assert (sub_t["n_students"] > 0).all(), f"Có tầng cảnh báo rỗng ở {sk}!"
        r_green = float(sub_t.loc["Xanh (An toàn)", "actual_dropout_pct"])
        r_yellow = float(sub_t.loc["Vàng (Cần theo dõi)", "actual_dropout_pct"])
        r_red = float(sub_t.loc["Đỏ (Nguy cơ rất cao)", "actual_dropout_pct"])
        assert r_green < r_yellow < r_red, (
            f"Tỷ lệ bỏ học thực tế không tăng dần Xanh < Vàng < Đỏ ở {sk}: {r_green}, {r_yellow}, {r_red}"
        )

    print("\n" + "-" * 80)
    print("[TEST PASS] Bước 3A đủ 32 lượt tinh chỉnh (4 model x 4 mốc x 2 bài toán), chọn ra 8 cấu hình chiến thắng.")
    print("[TEST PASS] Bước 3B hoàn tất chỉnh ngưỡng; 4/4 mốc Nhị phân tách sạch Xanh < Vàng < Đỏ trên VAL.")
    print("[TEST PASS] Đã đóng băng 8 cấu hình vào step3_selected_configs.json; tập TEST (664 SV) vẫn khóa kín.")
    print("-" * 80)


def run_step3_tuning() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chạy Bước 3: 3A (Tinh chỉnh tham số trên TRAIN 5-fold CV) & 3B (Tối ưu ngưỡng & 3 mức cảnh báo trên VAL)."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    cv = P.get_cv(5)
    t_start = time.perf_counter()

    all_rows: list[dict] = []
    winner_rows: list[dict] = []
    thresh_rows_all: list[dict] = []
    tier_rows_all: list[dict] = []
    frozen_configs: dict[str, dict] = {}

    for target in TARGETS:
        for stage_key, stage, strict in STAGE_CONFIGS:
            feat_set = STEP2_FEATURE_DECISION.get((target, stage_key), "raw")
            X_tr, y_tr = P.load_split(stage, "train", target=target, strict=strict)
            X_va, y_va = P.load_split(stage, "val", target=target, strict=strict)
            if feat_set == "engineered":
                X_tr = add_domain_features(X_tr, stage)
                X_va = add_domain_features(X_va, stage)

            stage_rows, val_probas = tune_models_for_stage(
                stage_key, stage, strict, target, feat_set, X_tr, y_tr, X_va, y_va, cv
            )
            all_rows.extend(stage_rows)

            best_row = sorted(
                stage_rows,
                key=lambda r: (r["val_pr_auc_dropout"], r["cv_pr_auc_dropout_mean"], r["val_macro_f1"]),
                reverse=True,
            )[0]
            winner_rows.append(best_row)

            cfg_key = f"{target}__{stage_key}"
            cfg_entry = {
                "target": target,
                "stage_key": stage_key,
                "stage": stage,
                "strict": strict,
                "feature_set": feat_set,
                "model": best_row["model"],
                "encoding": best_row["encoding"],
                "best_params": json.loads(best_row["best_params_json"]),
                "cv_pr_auc_dropout_mean": best_row["cv_pr_auc_dropout_mean"],
                "val_pr_auc_dropout": best_row["val_pr_auc_dropout"],
            }

            if target == "binary":
                t_rows, tr_rows, t_meta = calibrate_thresholds_and_tiers(
                    stage_key, best_row["model"], y_va, val_probas[best_row["model"]]
                )
                thresh_rows_all.extend(t_rows)
                tier_rows_all.extend(tr_rows)
                cfg_entry["thresholds"] = t_meta

            frozen_configs[cfg_key] = cfg_entry

    df_3a = pd.DataFrame(all_rows)
    df_3a.to_csv(TAB_DIR / "step3a_tuned_models.csv", index=False, encoding="utf-8-sig")

    winners_df = pd.DataFrame(winner_rows)
    winners_df.to_csv(TAB_DIR / "step3a_selected_winners.csv", index=False, encoding="utf-8-sig")

    df_3b_thresh = pd.DataFrame(thresh_rows_all)
    df_3b_thresh.to_csv(TAB_DIR / "step3b_threshold_tuning.csv", index=False, encoding="utf-8-sig")

    df_3b_tiers = pd.DataFrame(tier_rows_all)
    df_3b_tiers.to_csv(TAB_DIR / "step3b_risk_tiers_val.csv", index=False, encoding="utf-8-sig")

    cfg_path = TAB_DIR / "step3_selected_configs.json"
    cfg_path.write_text(json.dumps(frozen_configs, indent=2, ensure_ascii=False), encoding="utf-8")

    run_step3_sanity_checks(df_3a, winners_df, df_3b_thresh, df_3b_tiers, frozen_configs)
    print(f"Tổng thời gian chạy Bước 3: {round(time.perf_counter() - t_start, 2):.2f} giây")
    return df_3a, winners_df, df_3b_thresh, df_3b_tiers


def _print_step3_summary(
    df_3a: pd.DataFrame,
    winners_df: pd.DataFrame,
    df_3b_thresh: pd.DataFrame,
    df_3b_tiers: pd.DataFrame,
) -> None:
    w_cols = [
        "target", "stage_key", "feature_set", "model", "cv_pr_auc_dropout_mean",
        "val_pr_auc_dropout", "val_recall_dropout", "val_precision_dropout", "val_macro_f1",
    ]
    print("\n1. BƯỚC 3A - MÔ HÌNH CHIẾN THẮNG SAU TINH CHỈNH Ở TỪNG MỐC:")
    print(winners_df[w_cols].to_string(index=False))

    print("\n2. BƯỚC 3A - SO SÁNH 4 MÔ HÌNH SAU TINH CHỈNH TẠI SEM1 & SEM2 (BINARY):")
    sub = df_3a[(df_3a["target"] == "binary") & (df_3a["stage_key"].isin(["sem1", "sem2"]))]
    print(
        sub[["stage_key", "model", "feature_set", "cv_pr_auc_dropout_mean", "val_pr_auc_dropout", "val_recall_dropout", "val_precision_dropout", "val_macro_f1"]]
        .sort_values(["stage_key", "val_pr_auc_dropout"], ascending=[True, False])
        .to_string(index=False)
    )

    print("\n3. BƯỚC 3B - SO SÁNH NGƯỠNG CẢNH BÁO TRÊN VAL (NHỊ PHÂN):")
    print(df_3b_thresh.to_string(index=False))

    print("\n4. BƯỚC 3B - HỆ THỐNG CẢNH BÁO 3 MỨC ĐỎ / VÀNG / XANH TRÊN VAL:")
    print(df_3b_tiers.to_string(index=False))


def run_step2_sanity_checks(df_2a: pd.DataFrame, df_2b: pd.DataFrame) -> None:
    """Kiểm tra toàn vẹn các thí nghiệm Bước 2 (2A & 2B)."""
    assert len(df_2a) == 72, f"Kỳ vọng 72 lượt chạy ở 2A (2 target x 3 mốc x 4 model x 3 chiến lược), nhận {len(df_2a)}."
    assert len(df_2b) == 64, f"Kỳ vọng 64 lượt chạy ở 2B (2 target x 4 mốc x 4 model x 2 bộ đặc trưng), nhận {len(df_2b)}."

    for name, df in (("2A", df_2a), ("2B", df_2b)):
        mcols = [c for c in df.columns if c.startswith(("cv_", "val_"))]
        assert int(df[mcols].isna().sum().sum()) == 0, f"Có giá trị NaN ở bảng {name}!"
        assert float(df[mcols].min().min()) >= 0.0 and float(df[mcols].max().max()) <= 1.0, f"Chỉ số ngoài [0, 1] ở {name}!"

    smote_rows = df_2a[df_2a["imbalance_strategy"] == "smote_onehot"]
    assert (smote_rows["encoding"] == "onehot").all(), "SMOTE bắt buộc phải chạy trên encoding='onehot'!"

    for sk, exp_n in EXPECTED_ENGINEERED_FEATURES.items():
        got = set(df_2b.loc[(df_2b["stage_key"] == sk) & (df_2b["feature_set"] == "engineered"), "n_features"])
        assert got == {exp_n}, f"Số cột engineered ở {sk} phải là {exp_n}, nhận {got}"

    print("\n" + "-" * 80)
    print("[TEST PASS] Thí nghiệm 2A đủ 72 lượt chạy; SMOTE chỉ áp dụng trong fold trên One-Hot encoding.")
    print("[TEST PASS] Thí nghiệm 2B đủ 64 lượt chạy; đặc trưng mới đúng số cột (24/26/36/48), không rò rỉ tương lai.")
    print("[TEST PASS] Toàn bộ chỉ số 2A & 2B hợp lệ trong [0, 1], 0 NaN; tập TEST (664 SV) vẫn khóa kín.")
    print("-" * 80)


def run_step2_ablation() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chạy Bước 2: Thí nghiệm 2A (Xử lý mất cân bằng) & 2B (Thêm đặc trưng mới)."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    cv = P.get_cv(5)
    t_start = time.perf_counter()

    # --- Thí nghiệm 2A: none vs class_weight vs smote_onehot ---
    stages_2a = [s for s in STAGE_CONFIGS if s[0] != "enroll_strict"]
    rows_2a = []
    for target in TARGETS:
        models_bal = build_ablation_models(target, balanced=True)
        models_unbal = build_ablation_models(target, balanced=False)
        strategies = [
            ("none", models_unbal),
            ("class_weight", models_bal),
            ("smote_onehot", models_unbal),
        ]
        for stage_key, stage, strict in stages_2a:
            X_tr, y_tr = P.load_split(stage, "train", target=target, strict=strict)
            X_va, y_va = P.load_split(stage, "val", target=target, strict=strict)
            for strategy, models in strategies:
                for model_name, encoding, estimator, uses_sw in models:
                    rows_2a.append(
                        evaluate_experiment(
                            stage_key, stage, strict, target, model_name, encoding, estimator, uses_sw,
                            imbalance_strategy=strategy, feature_set="raw",
                            X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va, cv=cv,
                        )
                    )

    df_2a = pd.DataFrame(rows_2a)
    df_2a.to_csv(TAB_DIR / "step2a_imbalance_ablation.csv", index=False, encoding="utf-8-sig")

    sum_2a = (
        df_2a.groupby(["target", "imbalance_strategy"], as_index=False)
        .agg(
            n_runs=("model", "count"),
            mean_cv_pr_auc=("cv_pr_auc_dropout_mean", "mean"),
            mean_val_pr_auc=("val_pr_auc_dropout", "mean"),
            max_val_pr_auc=("val_pr_auc_dropout", "max"),
            mean_val_recall=("val_recall_dropout", "mean"),
            mean_val_precision=("val_precision_dropout", "mean"),
            mean_val_macro_f1=("val_macro_f1", "mean"),
        )
        .round(4)
    )
    sum_2a.to_csv(TAB_DIR / "step2a_imbalance_summary.csv", index=False, encoding="utf-8-sig")

    # --- Thí nghiệm 2B: raw vs engineered (cố định class_weight) ---
    rows_2b = []
    for target in TARGETS:
        models_bal = build_ablation_models(target, balanced=True)
        for stage_key, stage, strict in STAGE_CONFIGS:
            X_tr_raw, y_tr = P.load_split(stage, "train", target=target, strict=strict)
            X_va_raw, y_va = P.load_split(stage, "val", target=target, strict=strict)
            X_tr_eng = add_domain_features(X_tr_raw, stage)
            X_va_eng = add_domain_features(X_va_raw, stage)

            for feat_name, X_tr_use, X_va_use in (
                ("raw", X_tr_raw, X_va_raw),
                ("engineered", X_tr_eng, X_va_eng),
            ):
                for model_name, encoding, estimator, uses_sw in models_bal:
                    rows_2b.append(
                        evaluate_experiment(
                            stage_key, stage, strict, target, model_name, encoding, estimator, uses_sw,
                            imbalance_strategy="class_weight", feature_set=feat_name,
                            X_tr=X_tr_use, y_tr=y_tr, X_va=X_va_use, y_va=y_va, cv=cv,
                        )
                    )

    df_2b = pd.DataFrame(rows_2b)
    df_2b.to_csv(TAB_DIR / "step2b_feature_engineering_ablation.csv", index=False, encoding="utf-8-sig")

    raw_b = df_2b[df_2b["feature_set"] == "raw"].set_index(["target", "stage_key", "model"])
    eng_b = df_2b[df_2b["feature_set"] == "engineered"].set_index(["target", "stage_key", "model"])
    paired = pd.DataFrame({
        "raw_cv_pr_auc": raw_b["cv_pr_auc_dropout_mean"],
        "eng_cv_pr_auc": eng_b["cv_pr_auc_dropout_mean"],
        "delta_cv_pr_auc": eng_b["cv_pr_auc_dropout_mean"] - raw_b["cv_pr_auc_dropout_mean"],
        "raw_val_pr_auc": raw_b["val_pr_auc_dropout"],
        "eng_val_pr_auc": eng_b["val_pr_auc_dropout"],
        "delta_val_pr_auc": eng_b["val_pr_auc_dropout"] - raw_b["val_pr_auc_dropout"],
        "delta_val_recall": eng_b["val_recall_dropout"] - raw_b["val_recall_dropout"],
        "delta_val_macro_f1": eng_b["val_macro_f1"] - raw_b["val_macro_f1"],
    }).reset_index()

    stage_rank = {s[0]: i for i, s in enumerate(STAGE_CONFIGS)}
    sum_2b = (
        paired.groupby(["target", "stage_key"], as_index=False)[
            ["raw_cv_pr_auc", "eng_cv_pr_auc", "delta_cv_pr_auc", "raw_val_pr_auc", "eng_val_pr_auc", "delta_val_pr_auc", "delta_val_recall", "delta_val_macro_f1"]
        ]
        .mean()
        .round(4)
    )
    sum_2b["_ord"] = sum_2b["stage_key"].map(stage_rank)
    sum_2b = sum_2b.sort_values(["target", "_ord"]).drop(columns="_ord").reset_index(drop=True)
    sum_2b.to_csv(TAB_DIR / "step2b_feature_engineering_summary.csv", index=False, encoding="utf-8-sig")

    run_step2_sanity_checks(df_2a, df_2b)
    print(f"Tổng thời gian chạy Bước 2: {round(time.perf_counter() - t_start, 2):.2f} giây")
    return df_2a, sum_2a, df_2b, sum_2b


def _print_step1_summary(res_df: pd.DataFrame, best_df: pd.DataFrame) -> None:
    best_cols = [
        "target", "stage_key", "n_features", "model", "cv_pr_auc_dropout_mean",
        "val_pr_auc_dropout", "val_recall_dropout", "val_precision_dropout", "val_macro_f1",
    ]
    print("\n1. MÔ HÌNH TỐT NHẤT Ở TỪNG MỐC THỜI GIAN (XẾP THEO PR-AUC TRÊN VAL):")
    print(best_df[best_cols].to_string(index=False))

    cmp_cols = ["model", "cv_pr_auc_dropout_mean", "val_pr_auc_dropout", "val_recall_dropout", "val_precision_dropout", "val_macro_f1", "runtime_sec"]
    for tgt in TARGETS:
        for sk in ("sem1", "sem2"):
            sub = res_df[(res_df["target"] == tgt) & (res_df["stage_key"] == sk)].sort_values("val_pr_auc_dropout", ascending=False)
            print(f"\n2. SO SÁNH 5 MÔ HÌNH [{tgt.upper()} - {sk}]:")
            print(sub[cmp_cols].to_string(index=False))


def _print_step2_summary(df_2a: pd.DataFrame, sum_2a: pd.DataFrame, df_2b: pd.DataFrame, sum_2b: pd.DataFrame) -> None:
    print("\n1. THÍ NGHIỆM 2A - SO SÁNH 3 CÁCH XỬ LÝ MẤT CÂN BẰNG (TRUNG BÌNH TRÊN CÁC MÔ HÌNH & MỐC):")
    print(sum_2a.to_string(index=False))

    print("\n2. THÍ NGHIỆM 2A - CHI TIẾT TẠI MỐC SEM1 (BINARY):")
    sub_2a = df_2a[(df_2a["target"] == "binary") & (df_2a["stage_key"] == "sem1")]
    print(
        sub_2a[["model", "imbalance_strategy", "cv_pr_auc_dropout_mean", "val_pr_auc_dropout", "val_recall_dropout", "val_precision_dropout", "val_macro_f1"]]
        .sort_values(["model", "val_pr_auc_dropout"], ascending=[True, False])
        .to_string(index=False)
    )

    print("\n3. THÍ NGHIỆM 2B - ĐẶC TRƯNG GỐC VS ĐẶC TRƯNG MỚI (TRUNG BÌNH DELTA QUA 4 MÔ HÌNH):")
    print(sum_2b.to_string(index=False))

    print("\n4. THÍ NGHIỆM 2B - SO SÁNH TỪNG MÔ HÌNH TẠI SEM1 & SEM2 (BINARY):")
    sub_2b = df_2b[(df_2b["target"] == "binary") & (df_2b["stage_key"].isin(["sem1", "sem2"]))]
    print(
        sub_2b[["stage_key", "model", "feature_set", "n_features", "cv_pr_auc_dropout_mean", "val_pr_auc_dropout", "val_recall_dropout", "val_macro_f1"]]
        .sort_values(["stage_key", "model", "feature_set"])
        .to_string(index=False)
    )


# ----------------------------------------------------------------------------
# 5. BƯỚC 4: ĐÁNH GIÁ CHỐT 1 LẦN DUY NHẤT TRÊN TẬP TEST (KHÔNG CHỈNH LẠI NGƯỠNG)
# ----------------------------------------------------------------------------
def fit_final_pipeline(cfg: dict, X_tr: pd.DataFrame, y_tr: pd.Series) -> Pipeline:
    """Dựng và fit Pipeline thắng cuộc của Bước 3 trên toàn bộ tập TRAIN."""
    pre = build_preprocessor_for_columns(list(X_tr.columns), encoding=cfg["encoding"])
    clf, uses_sw = make_tuned_estimator(cfg["model"], cfg["best_params"], cfg["target"])
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    if uses_sw:
        sw = compute_sample_weight("balanced", y_tr)
        pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
    else:
        pipe.fit(X_tr, y_tr)
    return pipe


def _assign_risk_tier(prob: np.ndarray, t_yellow: float, t_red: float) -> np.ndarray:
    return np.where(
        prob >= t_red,
        "Đỏ (Nguy cơ rất cao)",
        np.where(prob >= t_yellow, "Vàng (Cần theo dõi)", "Xanh (An toàn)"),
    )


def _eval_binary_thresholds_and_tiers(
    stage_key: str,
    model_name: str,
    y_arr: np.ndarray,
    prob_arr: np.ndarray,
    t_f2: float,
    t_yellow: float,
    t_red: float,
) -> tuple[list[dict], list[dict]]:
    """Áp nguyên bộ ngưỡng đã đóng băng ở Bước 3 để chấm trên TEST (không tune lại)."""
    n_total = len(y_arr)
    n_drop_total = int(y_arr.sum())

    thresh_rows = []
    for op_name, t in (("default_0.50", 0.50), ("f2_optimal", t_f2), ("recall_85_target", t_yellow)):
        pred = (prob_arr >= t).astype(int)
        thresh_rows.append({
            "stage_key": stage_key,
            "model": model_name,
            "operating_point": op_name,
            "frozen_threshold": round(float(t), 2),
            "test_recall_dropout": round(float(recall_score(y_arr, pred, zero_division=0)), 4),
            "test_precision_dropout": round(float(precision_score(y_arr, pred, zero_division=0)), 4),
            "test_f1_dropout": round(float(f1_score(y_arr, pred, zero_division=0)), 4),
            "test_f2_dropout": round(float(fbeta_score(y_arr, pred, beta=2, zero_division=0)), 4),
            "test_macro_f1": round(float(f1_score(y_arr, pred, average="macro", zero_division=0)), 4),
            "alert_rate_pct": round(float(pred.mean()) * 100.0, 1),
            "n_alert_test": int(pred.sum()),
        })

    tier_defs = [
        ("Đỏ (Nguy cơ rất cao)", prob_arr >= t_red, f">= {t_red:.2f}"),
        ("Vàng (Cần theo dõi)", (prob_arr >= t_yellow) & (prob_arr < t_red), f"[{t_yellow:.2f}, {t_red:.2f})"),
        ("Xanh (An toàn)", prob_arr < t_yellow, f"< {t_yellow:.2f}"),
    ]
    tier_rows = []
    for tier_name, mask, rule_str in tier_defs:
        n_sv = int(mask.sum())
        n_dr = int(y_arr[mask].sum())
        tier_rows.append({
            "stage_key": stage_key,
            "model": model_name,
            "tier": tier_name,
            "prob_range": rule_str,
            "n_students": n_sv,
            "pct_students": round(n_sv / n_total * 100.0, 1),
            "n_dropout": n_dr,
            "actual_dropout_pct": round(n_dr / n_sv * 100.0, 1) if n_sv else 0.0,
            "capture_of_total_dropouts_pct": round(n_dr / n_drop_total * 100.0, 1),
        })
    return thresh_rows, tier_rows


def _build_prediction_frame(
    student_ids: np.ndarray,
    split_name: str,
    cfg: dict,
    y_true: pd.Series,
    y_pred: np.ndarray,
    proba: np.ndarray,
    classes: list,
) -> pd.DataFrame:
    target = cfg["target"]
    drop_cls = 1 if target == "binary" else P.CLASS_TO_INT["Dropout"]
    drop_proba = proba[:, classes.index(drop_cls)]

    df = pd.DataFrame({
        P.ID_COL: student_ids,
        "split": split_name,
        "target": target,
        "stage_key": cfg["stage_key"],
        "model": cfg["model"],
        "y_true": np.asarray(y_true, dtype=int),
        "y_pred_default": np.asarray(y_pred, dtype=int),
        "dropout_proba": np.round(drop_proba, 6),
    })

    if target == "binary":
        th = cfg["thresholds"]
        df["y_pred_f2"] = (drop_proba >= th["t_f2"]).astype(int)
        df["y_pred_r85"] = (drop_proba >= th["t_yellow"]).astype(int)
        df["risk_tier"] = _assign_risk_tier(drop_proba, th["t_yellow"], th["t_red"])
        df["proba_dropout"] = df["dropout_proba"]
        df["proba_enrolled"] = np.nan
        df["proba_graduate"] = np.nan
    else:
        df["y_pred_f2"] = np.nan
        df["y_pred_r85"] = np.nan
        df["risk_tier"] = ""
        for cls_name, cls_id in P.CLASS_TO_INT.items():
            df[f"proba_{cls_name.lower()}"] = np.round(proba[:, classes.index(cls_id)], 6)
    return df


def run_step4_sanity_checks(
    final_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    tiers_df: pd.DataFrame,
    pred_test_df: pd.DataFrame,
    pred_val_df: pd.DataFrame,
    max_repro_diff: float,
) -> None:
    """Kiểm tra toàn vẹn kết quả Bước 4 và độ tái lập VAL."""
    assert len(final_df) == 8, f"Kỳ vọng 8 dòng kết quả chốt TEST, nhận {len(final_df)}."
    assert len(thresh_df) == 12, f"Kỳ vọng 12 dòng ngưỡng trên TEST, nhận {len(thresh_df)}."
    assert len(tiers_df) == 12, f"Kỳ vọng 12 dòng phân tầng trên TEST, nhận {len(tiers_df)}."
    assert len(pred_test_df) == 664 * 8, f"Kỳ vọng {664 * 8} dòng dự đoán TEST, nhận {len(pred_test_df)}."
    assert len(pred_val_df) == 664 * 8, f"Kỳ vọng {664 * 8} dòng dự đoán VAL, nhận {len(pred_val_df)}."

    mcols = [c for c in final_df.columns if c.startswith(("cv_", "val_", "test_"))]
    assert int(final_df[mcols].isna().sum().sum()) == 0, "Có NaN trong bảng kết quả TEST!"
    assert float(final_df[mcols].min().min()) >= 0.0 and float(final_df[mcols].max().max()) <= 1.0, "Chỉ số TEST ngoài [0, 1]!"
    assert max_repro_diff < 1e-3, f"Sai lệch tái lập VAL quá lớn ({max_repro_diff})!"

    stage_order = [s[0] for s in STAGE_CONFIGS]
    for tgt in TARGETS:
        pr_seq = final_df[final_df["target"] == tgt].set_index("stage_key")["test_pr_auc_dropout"].reindex(stage_order)
        assert pr_seq.is_monotonic_increasing, (
            f"PR-AUC trên TEST không tăng dần qua 4 mốc ở '{tgt}': {pr_seq.to_dict()}"
        )

    for sk, _, _ in STAGE_CONFIGS:
        sub_t = tiers_df[tiers_df["stage_key"] == sk].set_index("tier")
        assert (sub_t["n_students"] > 0).all(), f"Có tầng cảnh báo rỗng trên TEST ở {sk}!"
        r_green = float(sub_t.loc["Xanh (An toàn)", "actual_dropout_pct"])
        r_yellow = float(sub_t.loc["Vàng (Cần theo dõi)", "actual_dropout_pct"])
        r_red = float(sub_t.loc["Đỏ (Nguy cơ rất cao)", "actual_dropout_pct"])
        assert r_green < r_yellow < r_red, (
            f"Tỷ lệ bỏ học TEST không tăng dần Xanh < Vàng < Đỏ ở {sk}: {r_green}, {r_yellow}, {r_red}"
        )

    print("\n" + "-" * 80)
    print(f"[TEST PASS] Tái lập chuẩn 100% điểm VAL của Bước 3 (sai lệch tối đa PR-AUC = {max_repro_diff:.6f} < 0.001).")
    print("[TEST PASS] Đã chấm điểm 1 lần duy nhất trên TEST (664 SV) với ngưỡng đóng băng từ Bước 3.")
    print("[TEST PASS] PR-AUC trên TEST tăng dần đều qua 4 mốc ở cả bài toán 2 lớp & 3 lớp.")
    print("[TEST PASS] 4/4 mốc Nhị phân trên TEST giữ vững thứ tự rủi ro Xanh < Vàng < Đỏ.")
    print("-" * 80)


def run_step4_final_test() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chạy Bước 4: Đánh giá chính thức đúng 1 lần trên tập TEST bằng cấu hình & ngưỡng đã chốt ở Bước 3."""
    cfg_path = TAB_DIR / "step3_selected_configs.json"
    winners_path = TAB_DIR / "step3a_selected_winners.csv"
    if not cfg_path.exists() or not winners_path.exists():
        raise FileNotFoundError("Chưa có kết quả Bước 3. Hãy chạy trước: python src/classification.py --step 3")

    frozen_configs = json.loads(cfg_path.read_text(encoding="utf-8"))
    winners_df = pd.read_csv(winners_path).set_index(["target", "stage_key"])

    t_start = time.perf_counter()
    final_rows: list[dict] = []
    cm_rows: list[dict] = []
    thresh_rows_all: list[dict] = []
    tier_rows_all: list[dict] = []
    pred_test_frames: list[pd.DataFrame] = []
    pred_val_frames: list[pd.DataFrame] = []
    max_repro_diff = 0.0

    for target in TARGETS:
        for stage_key, stage, strict in STAGE_CONFIGS:
            cfg = frozen_configs[f"{target}__{stage_key}"]
            win_row = winners_df.loc[(target, stage_key)]

            X_tr_raw, y_tr = P.load_split(stage, "train", target=target, strict=strict, with_id=True)
            X_va_raw, y_va = P.load_split(stage, "val", target=target, strict=strict, with_id=True)
            X_te_raw, y_te = P.load_split(stage, "test", target=target, strict=strict, with_id=True)

            id_va = X_va_raw[P.ID_COL].to_numpy()
            id_te = X_te_raw[P.ID_COL].to_numpy()
            X_tr = X_tr_raw.drop(columns=[P.ID_COL])
            X_va = X_va_raw.drop(columns=[P.ID_COL])
            X_te = X_te_raw.drop(columns=[P.ID_COL])

            if cfg["feature_set"] == "engineered":
                X_tr = add_domain_features(X_tr, stage)
                X_va = add_domain_features(X_va, stage)
                X_te = add_domain_features(X_te, stage)

            pipe = fit_final_pipeline(cfg, X_tr, y_tr)
            clf = pipe.named_steps["clf"]
            classes = list(clf.classes_)

            pred_va = pipe.predict(X_va)
            proba_va = pipe.predict_proba(X_va)
            drop_va = _extract_dropout_proba(clf, proba_va, target)
            val_m = compute_metrics(y_va, pred_va, drop_va, target)

            repro_diff = abs(val_m["pr_auc_dropout"] - float(cfg["val_pr_auc_dropout"]))
            max_repro_diff = max(max_repro_diff, repro_diff)
            assert repro_diff < 1e-3, f"Không tái lập được VAL ở {target}/{stage_key}: {val_m['pr_auc_dropout']} vs {cfg['val_pr_auc_dropout']}"

            pred_te = pipe.predict(X_te)
            proba_te = pipe.predict_proba(X_te)
            drop_te = _extract_dropout_proba(clf, proba_te, target)
            test_m = compute_metrics(y_te, pred_te, drop_te, target)

            row = {
                "target": target,
                "stage_key": stage_key,
                "stage": stage,
                "strict": strict,
                "feature_set": cfg["feature_set"],
                "n_features": int(X_tr.shape[1]),
                "model": cfg["model"],
                "encoding": cfg["encoding"],
                "cv_pr_auc_dropout_mean": round(float(win_row["cv_pr_auc_dropout_mean"]), 4),
                "val_pr_auc_dropout": round(val_m["pr_auc_dropout"], 4),
                "val_recall_dropout": round(val_m["recall_dropout"], 4),
                "val_precision_dropout": round(val_m["precision_dropout"], 4),
                "val_macro_f1": round(val_m["macro_f1"], 4),
            }
            for k in METRIC_KEYS:
                row[f"test_{k}"] = round(float(test_m[k]), 4)
            row["gap_val_minus_test_pr_auc"] = round(val_m["pr_auc_dropout"] - test_m["pr_auc_dropout"], 4)
            final_rows.append(row)

            # Ma trận nhầm lẫn trên TEST
            if target == "binary":
                cm = confusion_matrix(y_te, pred_te, labels=[0, 1])
                cm_rows.append({
                    "target": target,
                    "stage_key": stage_key,
                    "model": cfg["model"],
                    "actual_0_pred_0": int(cm[0, 0]),
                    "actual_0_pred_1": int(cm[0, 1]),
                    "actual_1_pred_0": int(cm[1, 0]),
                    "actual_1_pred_1": int(cm[1, 1]),
                })
                th = cfg["thresholds"]
                t_rows, tr_rows = _eval_binary_thresholds_and_tiers(
                    stage_key, cfg["model"], np.asarray(y_te, dtype=int), drop_te, th["t_f2"], th["t_yellow"], th["t_red"]
                )
                thresh_rows_all.extend(t_rows)
                tier_rows_all.extend(tr_rows)
            else:
                cm = confusion_matrix(y_te, pred_te, labels=[0, 1, 2])
                cm_entry = {"target": target, "stage_key": stage_key, "model": cfg["model"]}
                for i, c_true in enumerate(P.CLASS_ORDER):
                    for j, c_pred in enumerate(P.CLASS_ORDER):
                        cm_entry[f"actual_{c_true}__pred_{c_pred}"] = int(cm[i, j])
                cm_rows.append(cm_entry)

            pred_val_frames.append(_build_prediction_frame(id_va, "val", cfg, y_va, pred_va, proba_va, classes))
            pred_test_frames.append(_build_prediction_frame(id_te, "test", cfg, y_te, pred_te, proba_te, classes))

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(TAB_DIR / "step4_final_test_results.csv", index=False, encoding="utf-8-sig")

    thresh_df = pd.DataFrame(thresh_rows_all)
    thresh_df.to_csv(TAB_DIR / "step4_test_thresholds.csv", index=False, encoding="utf-8-sig")

    tiers_df = pd.DataFrame(tier_rows_all)
    tiers_df.to_csv(TAB_DIR / "step4_risk_tiers_test.csv", index=False, encoding="utf-8-sig")

    cm_df = pd.DataFrame(cm_rows)
    cm_df.to_csv(TAB_DIR / "step4_confusion_matrices_test.csv", index=False, encoding="utf-8-sig")

    pred_test_df = pd.concat(pred_test_frames, ignore_index=True)
    pred_test_df.to_csv(TAB_DIR / "step4_predictions_test.csv", index=False, encoding="utf-8-sig")

    pred_val_df = pd.concat(pred_val_frames, ignore_index=True)
    pred_val_df.to_csv(TAB_DIR / "step4_predictions_val.csv", index=False, encoding="utf-8-sig")

    run_step4_sanity_checks(final_df, thresh_df, tiers_df, pred_test_df, pred_val_df, max_repro_diff)
    print(f"Tổng thời gian chạy Bước 4: {round(time.perf_counter() - t_start, 2):.2f} giây")
    return final_df, thresh_df, tiers_df, cm_df


def _print_step4_summary(
    final_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    tiers_df: pd.DataFrame,
    cm_df: pd.DataFrame,
) -> None:
    cols = [
        "target", "stage_key", "model", "feature_set", "val_pr_auc_dropout",
        "test_pr_auc_dropout", "test_recall_dropout", "test_precision_dropout",
        "test_macro_f1", "test_roc_auc_dropout", "gap_val_minus_test_pr_auc",
    ]
    print("\n1. BẢNG KẾT QUẢ CHÍNH THỨC TRÊN TẬP TEST (ĐỐI CHIẾU VỚI VAL):")
    print(final_df[cols].to_string(index=False))

    print("\n2. HIỆU NĂNG CÁC NGƯỠNG ĐÃ ĐÓNG BĂNG TRÊN TẬP TEST (NHỊ PHÂN):")
    print(thresh_df.to_string(index=False))

    print("\n3. HỆ THỐNG CẢNH BÁO 3 MỨC ĐỎ / VÀNG / XANH TRÊN TẬP TEST:")
    print(tiers_df.to_string(index=False))

    print("\n4. PHÂN TÍCH NHẦM LẪN LỚP DROPOUT TRONG BÀI TOÁN 3 LỚP TRÊN TEST (tổng 213 Dropout):")
    multi_cm = cm_df[cm_df["target"] == "multi"][
        ["stage_key", "model", "actual_Dropout__pred_Dropout", "actual_Dropout__pred_Enrolled", "actual_Dropout__pred_Graduate"]
    ]
    print(multi_cm.to_string(index=False))


# ----------------------------------------------------------------------------
# 6. BƯỚC 5: LƯU 8 MÔ HÌNH (.JOBLIB), VẼ 5 BIỂU ĐỒ & XUẤT BÁO CÁO BÀN GIAO CHO DUY
# ----------------------------------------------------------------------------
STAGE_LABELS_VI = {
    "enroll_strict": "Nhập học\n(chặt)",
    "enroll_full": "Nhập học\n(đủ)",
    "sem1": "Sau kỳ 1",
    "sem2": "Sau kỳ 2",
}
STAGE_COLORS = {
    "enroll_strict": "#6c757d",
    "enroll_full": "#edae49",
    "sem1": "#d1495b",
    "sem2": "#00798c",
}


def save_handoff_models() -> dict:
    """
    Huấn luyện lại 8 Pipeline chốt từ Bước 3 trên TRAIN, lưu thành file `.joblib` tại `models/`,
    kiểm tra nạp lại khớp xác suất tuyệt đối với Bước 4, và xuất `models/model_manifest.json`.
    """
    cfg_path = TAB_DIR / "step3_selected_configs.json"
    res_path = TAB_DIR / "step4_final_test_results.csv"
    pred_path = TAB_DIR / "step4_predictions_test.csv"
    for p in (cfg_path, res_path, pred_path):
        if not p.exists():
            raise FileNotFoundError(f"Thiếu {p}. Hãy chạy trước Bước 3 & Bước 4.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frozen_configs = json.loads(cfg_path.read_text(encoding="utf-8"))
    res_df = pd.read_csv(res_path).set_index(["target", "stage_key"])
    pred_df = pd.read_csv(pred_path)

    manifest_entries: list[dict] = []
    max_reload_diff = 0.0

    for target in TARGETS:
        for stage_key, stage, strict in STAGE_CONFIGS:
            cfg = frozen_configs[f"{target}__{stage_key}"]
            X_tr_raw, y_tr = P.load_split(stage, "train", target=target, strict=strict, with_id=True)
            X_te_raw, _ = P.load_split(stage, "test", target=target, strict=strict, with_id=True)
            id_te = X_te_raw[P.ID_COL].to_numpy()[:20]
            X_tr = X_tr_raw.drop(columns=[P.ID_COL])
            X_te_20 = X_te_raw.drop(columns=[P.ID_COL]).iloc[:20].copy()

            if cfg["feature_set"] == "engineered":
                X_tr = add_domain_features(X_tr, stage)
                X_te_20 = add_domain_features(X_te_20, stage)

            pipe = fit_final_pipeline(cfg, X_tr, y_tr)
            pre = pipe.named_steps["pre"]
            test_row = res_df.loc[(target, stage_key)]
            test_metrics = {
                k: round(float(test_row[f"test_{k}"]), 4)
                for k in METRIC_KEYS
            }

            bundle = {
                "pipeline": pipe,
                "target": target,
                "stage_key": stage_key,
                "stage": stage,
                "strict": strict,
                "feature_set": cfg["feature_set"],
                "model": cfg["model"],
                "encoding": cfg["encoding"],
                "best_params": cfg["best_params"],
                "feature_names_in": list(X_tr.columns),
                "feature_names_out": [str(c) for c in pre.get_feature_names_out()],
                "thresholds": cfg.get("thresholds"),
                "test_metrics": test_metrics,
            }

            fname = f"{target}__{stage_key}__{cfg['model']}.joblib"
            out_path = MODEL_DIR / fname
            joblib.dump(bundle, out_path, compress=3)

            # Kiểm tra nạp lại khớp xác suất với step4_predictions_test.csv trên 20 SV đầu
            reloaded = joblib.load(out_path)
            r_pipe = reloaded["pipeline"]
            r_clf = r_pipe.named_steps["clf"]
            r_proba = _extract_dropout_proba(r_clf, r_pipe.predict_proba(X_te_20), target)

            saved_sub = pred_df[(pred_df["target"] == target) & (pred_df["stage_key"] == stage_key)].set_index(P.ID_COL)
            saved_proba = saved_sub.loc[id_te, "dropout_proba"].to_numpy()
            diff = float(np.max(np.abs(r_proba - saved_proba)))
            max_reload_diff = max(max_reload_diff, diff)
            assert diff < 1e-5, f"Sai lệch reload joblib ở {fname}: {diff}"

            manifest_entries.append({
                "file": f"models/{fname}",
                "target": target,
                "stage_key": stage_key,
                "stage": stage,
                "strict": strict,
                "feature_set": cfg["feature_set"],
                "model": cfg["model"],
                "encoding": cfg["encoding"],
                "n_features_in": len(bundle["feature_names_in"]),
                "n_features_out": len(bundle["feature_names_out"]),
                "thresholds": bundle["thresholds"],
                "test_metrics": test_metrics,
                "size_kb": round(out_path.stat().st_size / 1024.0, 1),
            })

    manifest = {
        "n_models": len(manifest_entries),
        "sklearn_version": sklearn.__version__,
        "max_reload_proba_diff": round(max_reload_diff, 8),
        "models": manifest_entries,
        "duy_usage_example": (
            "import joblib; from classification import add_domain_features; "
            "b = joblib.load('models/binary__sem1__LogReg.joblib'); pipe = b['pipeline']; "
            "X_in = add_domain_features(X_tr, b['stage']) if b['feature_set'] == 'engineered' else X_tr; "
            "X_enc = pipe.named_steps['pre'].transform(X_in) "
            "# SHAP: LinearExplainer cho LogReg, TreeExplainer cho XGBoost/RandomForest/LightGBM"
        ),
    }
    (MODEL_DIR / "model_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TEST PASS] Đã lưu và kiểm tra nạp lại 8/8 file .joblib tại {MODEL_DIR} (sai lệch tối đa = {max_reload_diff:.8f} < 1e-5).")
    return manifest


def _annotate_cm(ax: plt.Axes, cm: np.ndarray, labels: list[str], title: str) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{int(cm[i, j])}\n({pct[i, j]:.1f}%)"
    sns.heatmap(
        pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
        xticklabels=labels, yticklabels=labels, linewidths=0.8, linecolor="white",
        annot_kws={"size": 9.5, "weight": "bold"}, ax=ax,
    )
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Mô hình dự đoán")
    ax.set_ylabel("Thực tế")


def plot_all_classification(
    final_df: pd.DataFrame,
    tiers_df: pd.DataFrame,
    pred_test_df: pd.DataFrame,
    sum_2a: pd.DataFrame,
    sum_2b: pd.DataFrame,
    frozen_configs: dict,
    out_dir: Path = OUT_DIR,
) -> list[Path]:
    """Vẽ 5 biểu đồ báo cáo cho phần Phân lớp & Cảnh báo sớm."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    stage_order = [s[0] for s in STAGE_CONFIGS]
    stage_x = np.arange(len(stage_order))
    x_labels = [STAGE_LABELS_VI[s] for s in stage_order]

    # 1. 01_stage_progression_val_vs_test.png
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), sharey=True)
    for ax, tgt, title in (
        (axes[0], "binary", "Bài toán 2 lớp (Bỏ học vs Không bỏ học)"),
        (axes[1], "multi", "Bài toán 3 lớp (Bỏ học / Đang học / Tốt nghiệp)"),
    ):
        sub = final_df[final_df["target"] == tgt].set_index("stage_key").reindex(stage_order)
        ax.plot(stage_x, sub["test_pr_auc_dropout"], marker="o", lw=2.4, color="#d1495b", label="PR-AUC (Test)")
        ax.plot(stage_x, sub["val_pr_auc_dropout"], marker="s", lw=1.8, ls="--", color="#e07a5f", label="PR-AUC (Val)")
        ax.plot(stage_x, sub["test_recall_dropout"], marker="^", lw=2.0, color="#00798c", label="Recall Dropout (Test)")
        ax.plot(stage_x, sub["test_macro_f1"], marker="D", lw=1.8, color="#3d405b", label="Macro-F1 (Test)")

        for xi, (_, r) in zip(stage_x, sub.iterrows()):
            pr_v = float(r["test_pr_auc_dropout"])
            rec_v = float(r["test_recall_dropout"])
            dy_pr = 8 if pr_v >= rec_v else -14
            dy_rec = -14 if pr_v >= rec_v else 8
            ax.annotate(f"{pr_v:.3f}", (xi, pr_v), xytext=(0, dy_pr), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#b5172d")
            ax.annotate(f"{rec_v:.2f}", (xi, rec_v), xytext=(0, dy_rec), textcoords="offset points", ha="center", fontsize=8.0, color="#005f73")

        ax.axvspan(1.72, 2.28, color="#fff3cd", alpha=0.55, zorder=0)
        ax.text(2.0, 0.45, "Mốc tối ưu:\nSau kỳ 1", ha="center", va="center", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1", ec="#edae49"))
        ax.set_xticks(stage_x)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0.40, 0.98)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.grid(True, linestyle=":", alpha=0.6)

    axes[0].set_ylabel("Điểm số (0 -> 1)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=True, fontsize=9)
    fig.suptitle("Tiến triển hiệu năng dự đoán qua 4 mốc thời gian (Val vs Test chính thức)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p1 = out_dir / "01_stage_progression_val_vs_test.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. 02_pr_curves_by_stage_test.png
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    sub_bin_pred = pred_test_df[pred_test_df["target"] == "binary"]
    sub_bin_res = final_df[final_df["target"] == "binary"].set_index("stage_key")
    for sk in stage_order:
        sp = sub_bin_pred[sub_bin_pred["stage_key"] == sk]
        y_t = sp["y_true"].to_numpy()
        p_t = sp["dropout_proba"].to_numpy()
        prec_c, rec_c, _ = precision_recall_curve(y_t, p_t)
        pr_val = float(sub_bin_res.loc[sk, "test_pr_auc_dropout"])
        m_name = str(sub_bin_res.loc[sk, "model"])
        lbl_clean = STAGE_LABELS_VI[sk].replace("\n", " ")
        ax.plot(rec_c, prec_c, lw=2.3, color=STAGE_COLORS[sk], label=f"{lbl_clean} ({m_name}) — PR-AUC={pr_val:.3f}")

        if sk in ("sem1", "sem2"):
            th = frozen_configs[f"binary__{sk}"]["thresholds"]
            for op_lbl, t_val, mk in (("Vàng", th["t_yellow"], "o"), ("Đỏ", th["t_red"], "s")):
                pred_op = (p_t >= t_val).astype(int)
                rx = float(recall_score(y_t, pred_op, zero_division=0))
                px = float(precision_score(y_t, pred_op, zero_division=0))
                ax.scatter([rx], [px], marker=mk, s=75, color=STAGE_COLORS[sk], edgecolors="black", linewidths=0.9, zorder=5)
                dx = -34 if op_lbl == "Đỏ" else 8
                dy = 8 if sk == "sem2" else -14
                ax.annotate(f"{lbl_clean} ({op_lbl} {t_val:.2f})", (rx, px), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=STAGE_COLORS[sk], alpha=0.88))

    base_rate = float(sub_bin_pred[sub_bin_pred["stage_key"] == "sem1"]["y_true"].mean())
    ax.axhline(base_rate, ls="--", lw=1.2, color="#4a4e69", label=f"Baseline ngẫu nhiên ({base_rate:.3f})")
    ax.set_xlabel("Recall lớp Bỏ học (Độ phủ bắt đúng)")
    ax.set_ylabel("Precision lớp Bỏ học (Độ chính xác khi báo động)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.25, 1.03)
    ax.set_title("Đường cong Precision-Recall trên tập Test (Bài toán 2 lớp qua 4 mốc)", fontsize=12, fontweight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    p2 = out_dir / "02_pr_curves_by_stage_test.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. 03_ablation_imbalance_and_fe.png
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    s2a_bin = sum_2a[sum_2a["target"] == "binary"].set_index("imbalance_strategy").reindex(["none", "class_weight", "smote_onehot"])
    strat_labels = ["Không xử lý", "Trọng số lớp\n(Class Weight)", "SMOTE\n(One-Hot)"]
    metrics_2a = [("mean_val_pr_auc", "PR-AUC", "#3d405b"), ("mean_val_recall", "Recall", "#d1495b"), ("mean_val_precision", "Precision", "#edae49"), ("mean_val_macro_f1", "Macro-F1", "#00798c")]
    x2a = np.arange(len(strat_labels))
    w2a = 0.19
    for idx_m, (col, lbl, clr) in enumerate(metrics_2a):
        vals = s2a_bin[col].to_numpy()
        bars = axes[0].bar(x2a + (idx_m - 1.5) * w2a, vals, width=w2a, color=clr, alpha=0.9, label=lbl)
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x2a)
    axes[0].set_xticklabels(strat_labels)
    axes[0].set_ylim(0.50, 0.94)
    axes[0].set_ylabel("Điểm trung bình trên Val")
    axes[0].set_title("2A. So sánh xử lý mất cân bằng (2 lớp)", fontsize=11, fontweight="bold", pad=32)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8.2, frameon=True)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    s2b_bin = sum_2b[sum_2b["target"] == "binary"].set_index("stage_key").reindex(stage_order)
    x2b = np.arange(len(stage_order))
    w2b = 0.34
    d_pr = s2b_bin["delta_val_pr_auc"].to_numpy() * 100.0
    d_rec = s2b_bin["delta_val_recall"].to_numpy() * 100.0
    b1 = axes[1].bar(x2b - w2b / 2, d_pr, width=w2b, color="#00798c", label="Delta PR-AUC (điểm %)")
    b2 = axes[1].bar(x2b + w2b / 2, d_rec, width=w2b, color="#d1495b", label="Delta Recall (điểm %)")
    axes[1].axhline(0.0, color="#22223b", lw=1.1)
    for b in list(b1) + list(b2):
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.08 if h >= 0 else -0.10
        axes[1].text(b.get_x() + b.get_width() / 2, h + dy, f"{h:+.2f}", ha="center", va=va, fontsize=8.2)
    axes[1].set_xticks(x2b)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_ylim(-1.0, 2.7)
    axes[1].set_ylabel("Thay đổi so với bộ gốc (điểm %)")
    axes[1].set_title("2B. Hiệu quả thêm đặc trưng mới (2 lớp)", fontsize=11, fontweight="bold", pad=32)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.5, frameon=True)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Thí nghiệm cải tiến (Bước 2): Chọn Trọng số lớp & Đặc trưng mới cho mốc Sau kỳ 2", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p3 = out_dir / "03_ablation_imbalance_and_fe.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. 04_confusion_matrices_sem1_sem2_test.png
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4))
    p_bin_s1 = pred_test_df[(pred_test_df["target"] == "binary") & (pred_test_df["stage_key"] == "sem1")]
    p_bin_s2 = pred_test_df[(pred_test_df["target"] == "binary") & (pred_test_df["stage_key"] == "sem2")]
    p_mul_s1 = pred_test_df[(pred_test_df["target"] == "multi") & (pred_test_df["stage_key"] == "sem1")]
    p_mul_s2 = pred_test_df[(pred_test_df["target"] == "multi") & (pred_test_df["stage_key"] == "sem2")]

    t_y_s1 = frozen_configs["binary__sem1"]["thresholds"]["t_yellow"]
    cm_bs1 = confusion_matrix(p_bin_s1["y_true"], p_bin_s1["y_pred_r85"], labels=[0, 1])
    cm_bs2 = confusion_matrix(p_bin_s2["y_true"], p_bin_s2["y_pred_default"], labels=[0, 1])
    cm_ms1 = confusion_matrix(p_mul_s1["y_true"], p_mul_s1["y_pred_default"], labels=[0, 1, 2])
    cm_ms2 = confusion_matrix(p_mul_s2["y_true"], p_mul_s2["y_pred_default"], labels=[0, 1, 2])

    m_bs1 = frozen_configs["binary__sem1"]["model"]
    m_bs2 = frozen_configs["binary__sem2"]["model"]
    m_ms1 = frozen_configs["multi__sem1"]["model"]
    m_ms2 = frozen_configs["multi__sem2"]["model"]
    _annotate_cm(axes[0, 0], cm_bs1, ["Không bỏ học", "Bỏ học"], f"2 lớp - Sau kỳ 1 ({m_bs1}, ngưỡng cảnh báo {t_y_s1:.2f})")
    _annotate_cm(axes[0, 1], cm_bs2, ["Không bỏ học", "Bỏ học"], f"2 lớp - Sau kỳ 2 ({m_bs2}, ngưỡng mặc định 0.50)")
    _annotate_cm(axes[1, 0], cm_ms1, ["Dropout", "Enrolled", "Graduate"], f"3 lớp - Sau kỳ 1 ({m_ms1}) — {int(cm_ms1[0, 1])} Dropout nhầm sang Enrolled")
    _annotate_cm(axes[1, 1], cm_ms2, ["Dropout", "Enrolled", "Graduate"], f"3 lớp - Sau kỳ 2 ({m_ms2}) — {int(cm_ms2[0, 1])} Dropout nhầm sang Enrolled")

    fig.suptitle("Ma trận nhầm lẫn trên tập Test (664 SV): So sánh 2 lớp vs 3 lớp ở kỳ 1 & kỳ 2", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p4 = out_dir / "04_confusion_matrices_sem1_sem2_test.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. 05_risk_tiers_test.png
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    tier_order = ["Đỏ (Nguy cơ rất cao)", "Vàng (Cần theo dõi)", "Xanh (An toàn)"]
    tier_colors = {"Đỏ (Nguy cơ rất cao)": "#d1495b", "Vàng (Cần theo dõi)": "#edae49", "Xanh (An toàn)": "#2a9d8f"}

    piv_pct = tiers_df.pivot(index="stage_key", columns="tier", values="pct_students").reindex(stage_order)[tier_order]
    piv_drop = tiers_df.pivot(index="stage_key", columns="tier", values="actual_dropout_pct").reindex(stage_order)[tier_order]

    y_pos = np.arange(len(stage_order))[::-1]
    left_acc = np.zeros(len(stage_order))
    for tname in tier_order:
        vals = piv_pct[tname].to_numpy()
        axes[0].barh(y_pos, vals, left=left_acc, height=0.56, color=tier_colors[tname], label=tname)
        for yp, v, lft in zip(y_pos, vals, left_acc):
            if v >= 7.0:
                axes[0].text(lft + v / 2, yp, f"{v:.1f}%", ha="center", va="center", color="white" if tname != "Vàng (Cần theo dõi)" else "#22223b", fontweight="bold", fontsize=8.8)
        left_acc += vals

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([s.replace("\n", " ") for s in x_labels])
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("Tỷ lệ sinh viên trong trường (%)")
    axes[0].set_title("Phân bổ sinh viên vào 3 mức cảnh báo (Test)", fontsize=11, fontweight="bold", pad=36)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.0, frameon=True)
    axes[0].grid(axis="x", linestyle=":", alpha=0.6)

    x_t = np.arange(len(stage_order))
    w_t = 0.25
    for idx_t, tname in enumerate(["Xanh (An toàn)", "Vàng (Cần theo dõi)", "Đỏ (Nguy cơ rất cao)"]):
        vals = piv_drop[tname].to_numpy()
        bars = axes[1].bar(x_t + (idx_t - 1) * w_t, vals, width=w_t, color=tier_colors[tname], label=tname)
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    test_base_pct = float(
        pred_test_df[(pred_test_df["target"] == "binary") & (pred_test_df["stage_key"] == "sem1")]["y_true"].mean() * 100.0
    )
    axes[1].axhline(test_base_pct, ls="--", lw=1.1, color="#4a4e69", label=f"Nền bỏ học toàn trường ({test_base_pct:.1f}%)")
    axes[1].set_xticks(x_t)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_ylim(0, 98)
    axes[1].set_ylabel("Tỷ lệ bỏ học thực tế trong từng mức (%)")
    axes[1].set_title("Độ tách biệt rủi ro thực tế Xanh < Vàng < Đỏ (Test)", fontsize=11, fontweight="bold", pad=44)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=True)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Hiệu quả thực tế của hệ thống cảnh báo 3 mức trên tập Test (664 SV)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p5 = out_dir / "05_risk_tiers_test.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def write_classification_findings(
    final_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    tiers_df: pd.DataFrame,
    cm_df: pd.DataFrame,
    sum_2a: pd.DataFrame,
    sum_2b: pd.DataFrame,
    manifest: dict,
    saved_charts: list[Path],
    step1_df: pd.DataFrame | None = None,
    out_dir: Path = OUT_DIR,
) -> Path:
    """Xuất báo cáo tổng hợp classification_findings.txt (UTF-8) cho Hào & bàn giao cho Duy."""
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("0. THIẾT LẬP & KỶ LUẬT CHỐNG RÒ RỈ DỮ LIỆU (HÀO)")
    lines.append("=" * 84)
    lines.append("- Dữ liệu: 3096 SV train (Dropout=32.14%), 664 SV val (32.08%), 664 SV test (32.08%).")
    lines.append("- Tách 4 mốc: enroll_strict (22 cột, bỏ debtor/tuition_up_to_date), enroll_full (24 cột), sem1 (30 cột), sem2 (36 cột).")
    lines.append("- Mọi encoder/scaler chỉ fit trong từng fold của 5-fold CV trên TRAIN; KHÔNG dùng cluster_id làm feature.")
    lines.append("- Tập TEST (664 SV) khóa kín hoàn toàn ở Bước 1..3, chỉ đánh giá đúng 1 lần ở Bước 4.")

    if step1_df is not None and not step1_df.empty:
        lines.append("\n" + "=" * 84)
        lines.append("1. KẾT QUẢ BƯỚC 1 - ĐỐI CHỨNG 5 MÔ HÌNH BASELINE (BAO GỒM DECISION TREE)")
        lines.append("=" * 84)
        s1_sum = (
            step1_df.groupby(["target", "model"], as_index=False)[
                ["cv_pr_auc_dropout_mean", "val_pr_auc_dropout", "val_recall_dropout", "val_macro_f1"]
            ]
            .mean()
            .round(4)
            .sort_values(["target", "val_pr_auc_dropout"], ascending=[True, False])
        )
        lines.append("[Trung bình 4 mốc thời gian trên TRAIN CV & VAL]:")
        lines.append(s1_sum.to_string(index=False))
        dt_bin = s1_sum[(s1_sum["target"] == "binary") & (s1_sum["model"] == "DecisionTree")]
        top_bin = s1_sum[s1_sum["target"] == "binary"].iloc[0]
        if not dt_bin.empty:
            lines.append(
                f"-> Lý do dừng DecisionTree ở Bước 1: PR-AUC trung bình trên VAL chỉ đạt "
                f"{dt_bin.iloc[0]['val_pr_auc_dropout']:.4f} (kém nhất trong 5 mô hình; mô hình dẫn đầu {top_bin['model']} "
                f"đạt {top_bin['val_pr_auc_dropout']:.4f}). Giữ DecisionTree làm mốc đối chứng cơ sở và tập trung Bước 2-3 cho 4 họ mô hình mạnh hơn."
            )

    lines.append("\n" + "=" * 84)
    lines.append("2. KẾT QUẢ BƯỚC 2 - THÍ NGHIỆM CẢI TIẾN (ABLATION TRÊN TRAIN CV & VAL)")
    lines.append("=" * 84)
    lines.append("[2A] Xử lý mất cân bằng lớp (none vs class_weight vs smote_onehot):")
    lines.append(sum_2a.to_string(index=False))
    s2a_b = sum_2a[sum_2a["target"] == "binary"].set_index("imbalance_strategy")
    s2a_m = sum_2a[sum_2a["target"] == "multi"].set_index("imbalance_strategy")
    lines.append(
        f"-> Quyết định 2A: Chọn `class_weight='balanced'` vì ở bài toán 2 lớp đẩy Recall trung bình từ "
        f"{s2a_b.loc['none', 'mean_val_recall']*100:.1f}% lên {s2a_b.loc['class_weight', 'mean_val_recall']*100:.1f}% "
        f"(cao hơn SMOTE {s2a_b.loc['smote_onehot', 'mean_val_recall']*100:.1f}%), đạt Macro-F1 cao nhất ở bài toán 3 lớp "
        f"({s2a_m.loc['class_weight', 'mean_val_macro_f1']:.3f}), nhanh và không tạo mẫu giả."
    )
    lines.append("\n[2B] Đặc trưng mới (raw vs engineered):")
    lines.append(sum_2b.to_string(index=False))
    s2b_sem2 = sum_2b[(sum_2b["target"] == "binary") & (sum_2b["stage_key"] == "sem2")].iloc[0]
    lines.append(
        f"-> Quyết định 2B: Giữ bộ gốc `raw` cho enroll_strict, enroll_full, sem1 (và 3 lớp); "
        f"chỉ dùng `engineered` (có delta kỳ 1->kỳ 2) cho `binary/sem2` "
        f"(thay đổi Recall {s2b_sem2['delta_val_recall']*100:+.1f} điểm % và PR-AUC {s2b_sem2['delta_val_pr_auc']:+.4f})."
    )

    lines.append("\n" + "=" * 84)
    lines.append("3. BƯỚC 4 - BẢNG KẾT QUẢ CHÍNH THỨC TRÊN TẬP TEST (ĐỐI CHIẾU VAL)")
    lines.append("=" * 84)
    fcols = [
        "target", "stage_key", "model", "feature_set", "val_pr_auc_dropout",
        "test_pr_auc_dropout", "test_recall_dropout", "test_precision_dropout",
        "test_macro_f1", "test_roc_auc_dropout", "gap_val_minus_test_pr_auc",
    ]
    lines.append(final_df[fcols].to_string(index=False))

    lines.append("\n" + "=" * 84)
    lines.append("4. HIỆU NĂNG NGƯỠNG ĐÃ ĐÓNG BĂNG & HỆ THỐNG CẢNH BÁO 3 MỨC TRÊN TEST")
    lines.append("=" * 84)
    lines.append("[Ngưỡng vận hành đã khóa từ Bước 3 trên VAL, áp thẳng lên TEST]:")
    lines.append(thresh_df.to_string(index=False))
    lines.append("\n[Phân tầng 3 mức Đỏ / Vàng / Xanh trên TEST]:")
    lines.append(tiers_df.to_string(index=False))

    lines.append("\n" + "=" * 84)
    lines.append("5. SO SÁNH 2 LỚP VS 3 LỚP & PHÂN TÍCH NHIỄU LỚP 'ENROLLED' (TEST)")
    lines.append("=" * 84)
    multi_cm = cm_df[cm_df["target"] == "multi"][
        ["stage_key", "model", "actual_Dropout__pred_Dropout", "actual_Dropout__pred_Enrolled", "actual_Dropout__pred_Graduate"]
    ]
    lines.append(multi_cm.to_string(index=False))
    m_cm_idx = multi_cm.set_index("stage_key")
    m_res_idx = final_df[final_df["target"] == "multi"].set_index("stage_key")
    b_res_idx = final_df[final_df["target"] == "binary"].set_index("stage_key")
    b_th_s1 = thresh_df[(thresh_df["stage_key"] == "sem1") & (thresh_df["operating_point"] == "recall_85_target")].iloc[0]
    t_s1 = tiers_df[tiers_df["stage_key"] == "sem1"].set_index("tier")
    t_es = tiers_df[tiers_df["stage_key"] == "enroll_strict"].set_index("tier")
    n_drop_test = int(t_s1["n_dropout"].sum())
    s1_captured = int(t_s1.loc["Đỏ (Nguy cơ rất cao)", "n_dropout"] + t_s1.loc["Vàng (Cần theo dõi)", "n_dropout"])
    s1_cap_pct = s1_captured / n_drop_test * 100.0 if n_drop_test else 0.0
    lines.append(
        f"-> Ở bài toán 3 lớp, tại sem1 ({m_cm_idx.loc['sem1', 'model']}) và sem2 ({m_cm_idx.loc['sem2', 'model']}) "
        f"vẫn nhầm lần lượt {int(m_cm_idx.loc['sem1', 'actual_Dropout__pred_Enrolled'])} và "
        f"{int(m_cm_idx.loc['sem2', 'actual_Dropout__pred_Enrolled'])}/{n_drop_test} ca Dropout sang Enrolled, "
        f"làm Recall Dropout bị kẹt ở {m_res_idx.loc['sem1', 'test_recall_dropout']*100:.1f}%-{m_res_idx.loc['sem2', 'test_recall_dropout']*100:.1f}%. "
        f"Khi chuyển sang bài toán 2 lớp với ngưỡng cảnh báo Vàng ({b_th_s1['frozen_threshold']:.2f} ở sem1), "
        f"hệ thống bắt đúng {s1_captured}/{n_drop_test} ca Dropout ({s1_cap_pct:.1f}%) trên TEST."
    )

    lines.append("\n" + "=" * 84)
    lines.append("6. KẾT LUẬN MỐC CẢNH BÁO SỚM TỐI ƯU")
    lines.append("=" * 84)
    pr_es = float(b_res_idx.loc["enroll_strict", "test_pr_auc_dropout"])
    pr_ef = float(b_res_idx.loc["enroll_full", "test_pr_auc_dropout"])
    pr_s1 = float(b_res_idx.loc["sem1", "test_pr_auc_dropout"])
    pr_s2 = float(b_res_idx.loc["sem2", "test_pr_auc_dropout"])
    es_watch_pct = float(t_es.loc["Đỏ (Nguy cơ rất cao)", "pct_students"] + t_es.loc["Vàng (Cần theo dõi)", "pct_students"])
    es_cap_pct = float(t_es.loc["Đỏ (Nguy cơ rất cao)", "capture_of_total_dropouts_pct"] + t_es.loc["Vàng (Cần theo dõi)", "capture_of_total_dropouts_pct"])
    lines.append(
        f"- Lúc nhập học bản chặt ({int(b_res_idx.loc['enroll_strict', 'n_features'])} cột, {b_res_idx.loc['enroll_strict', 'model']}): "
        f"Test PR-AUC = {pr_es:.4f} (chỉ lọc thô; cần theo dõi {es_watch_pct:.1f}% SV để bắt {es_cap_pct:.1f}% Dropout)."
    )
    lines.append(
        f"- Lúc nhập học bản đủ ({int(b_res_idx.loc['enroll_full', 'n_features'])} cột, {b_res_idx.loc['enroll_full', 'model']}): "
        f"Test PR-AUC = {pr_ef:.4f} (chênh {pr_ef - pr_es:+.4f} nhờ 2 biến tài chính; cần lưu ý rủi ro thời điểm ghi nhận)."
    )
    lines.append(
        f"- SAU KỲ 1 ({int(b_res_idx.loc['sem1', 'n_features'])} cột, {b_res_idx.loc['sem1', 'model']}): "
        f"Test PR-AUC nhảy vọt lên {pr_s1:.4f} ({pr_s1 - pr_es:+.4f} so với nhập học chặt), ROC-AUC = {float(b_res_idx.loc['sem1', 'test_roc_auc_dropout']):.4f}. "
        f"Hệ thống 3 mức gom nhóm Đỏ ({t_s1.loc['Đỏ (Nguy cơ rất cao)', 'pct_students']:.1f}% SV, Dropout {t_s1.loc['Đỏ (Nguy cơ rất cao)', 'actual_dropout_pct']:.1f}%) "
        f"+ Vàng ({t_s1.loc['Vàng (Cần theo dõi)', 'pct_students']:.1f}% SV, Dropout {t_s1.loc['Vàng (Cần theo dõi)', 'actual_dropout_pct']:.1f}%) "
        f"bắt đúng {s1_cap_pct:.1f}% Dropout, còn {t_s1.loc['Xanh (An toàn)', 'pct_students']:.1f}% SV nhóm Xanh chỉ có {t_s1.loc['Xanh (An toàn)', 'actual_dropout_pct']:.1f}% bỏ học."
    )
    lines.append(
        f"- SAU KỲ 2 ({int(b_res_idx.loc['sem2', 'n_features'])} cột {b_res_idx.loc['sem2', 'feature_set']}, {b_res_idx.loc['sem2', 'model']}): "
        f"Test PR-AUC = {pr_s2:.4f} (chỉ tăng thêm {pr_s2 - pr_s1:+.4f} so với sem1) nhưng đã trễ cho can thiệp năm nhất."
    )
    lines.append("=> KẾT LUẬN: Mốc SAU KỲ 1 là thời điểm vàng tối ưu nhất cho hệ thống cảnh báo sớm.")

    lines.append("\n" + "=" * 84)
    lines.append("7. GÓI BÀN GIAO CHO NGƯỜI 5 (DUY - XAI SHAP & PHÂN TÍCH LỖI)")
    lines.append("=" * 84)
    lines.append(f"- Đã lưu {manifest['n_models']} file mô hình (.joblib, sklearn={manifest.get('sklearn_version')}) tại models/ và models/model_manifest.json:")
    for m in manifest["models"]:
        lines.append(f"   * {m['file']} (in={m['n_features_in']}, out={m['n_features_out']}, feature_set={m['feature_set']}, Test PR-AUC={m['test_metrics']['pr_auc_dropout']:.4f})")
    lines.append("- Lưu ý XAI cho Duy: với model có feature_set='engineered' (binary/sem2), nhớ gọi `classification.add_domain_features(X, 'sem2')` trước khi predict/transform; dùng `shap.LinearExplainer` cho LogReg và `shap.TreeExplainer` cho XGBoost/RandomForest/LightGBM.")
    lines.append("- Dự đoán từng sinh viên để phân tích lỗi & ghép với student_clusters.csv:")
    lines.append("   * reports/classification/tables/step4_predictions_test.csv (664 SV x 8 cấu hình)")
    lines.append("   * reports/classification/tables/step4_predictions_val.csv (664 SV x 8 cấu hình)")
    lines.append(f"- 5 biểu đồ báo cáo tại reports/classification/: {[p.name for p in saved_charts]}")

    out_path = out_dir / "classification_findings.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_step5_deliverables() -> None:
    """Chạy Bước 5: Lưu 8 mô hình .joblib cho Duy, vẽ 5 biểu đồ PNG & xuất classification_findings.txt."""
    t_start = time.perf_counter()
    req_files = [
        TAB_DIR / "step2a_imbalance_summary.csv",
        TAB_DIR / "step2b_feature_engineering_summary.csv",
        TAB_DIR / "step3_selected_configs.json",
        TAB_DIR / "step4_final_test_results.csv",
        TAB_DIR / "step4_test_thresholds.csv",
        TAB_DIR / "step4_risk_tiers_test.csv",
        TAB_DIR / "step4_confusion_matrices_test.csv",
        TAB_DIR / "step4_predictions_test.csv",
    ]
    for p in req_files:
        if not p.exists():
            raise FileNotFoundError(f"Thiếu file tiền đề {p}. Hãy chạy đủ Bước 2, 3, 4 trước.")

    manifest = save_handoff_models()
    frozen_configs = json.loads((TAB_DIR / "step3_selected_configs.json").read_text(encoding="utf-8"))
    final_df = pd.read_csv(TAB_DIR / "step4_final_test_results.csv")
    thresh_df = pd.read_csv(TAB_DIR / "step4_test_thresholds.csv")
    tiers_df = pd.read_csv(TAB_DIR / "step4_risk_tiers_test.csv")
    cm_df = pd.read_csv(TAB_DIR / "step4_confusion_matrices_test.csv")
    pred_test_df = pd.read_csv(TAB_DIR / "step4_predictions_test.csv")
    sum_2a = pd.read_csv(TAB_DIR / "step2a_imbalance_summary.csv")
    sum_2b = pd.read_csv(TAB_DIR / "step2b_feature_engineering_summary.csv")
    step1_path = TAB_DIR / "step1_baseline_results.csv"
    step1_df = pd.read_csv(step1_path) if step1_path.exists() else None

    saved_charts = plot_all_classification(final_df, tiers_df, pred_test_df, sum_2a, sum_2b, frozen_configs, out_dir=OUT_DIR)
    findings_path = write_classification_findings(
        final_df, thresh_df, tiers_df, cm_df, sum_2a, sum_2b, manifest, saved_charts, step1_df=step1_df, out_dir=OUT_DIR
    )

    print(f"[Bước 5] Đã vẽ {len(saved_charts)} biểu đồ PNG tại {OUT_DIR}: {[p.name for p in saved_charts]}")
    print(f"[Bước 5] Đã xuất báo cáo tổng hợp: {findings_path}")
    print(f"Tổng thời gian chạy Bước 5: {round(time.perf_counter() - t_start, 2):.2f} giây")
    print("[HOÀN THÀNH TOÀN BỘ PHẦN CỦA HÀO - SẴN SÀNG BÀN GIAO CHO DUY]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline Phân lớp & Cảnh báo sớm (Hào)")
    parser.add_argument("--step", choices=("1", "2", "3", "4", "5", "all"), default="all", help="Chọn bước cần chạy (1..5, hoặc all)")
    args = parser.parse_args()

    if args.step in ("1", "all"):
        print("=" * 80)
        print("BƯỚC 1: BASELINE PHÂN LỚP (5 MÔ HÌNH x 4 MỐC THỜI GIAN x 2 BÀI TOÁN)")
        print("=" * 80)
        res_df, best_df = run_step1_baseline()
        _print_step1_summary(res_df, best_df)

    if args.step in ("2", "all"):
        print("\n" + "=" * 80)
        print("BƯỚC 2: THỬ NGHIỆM CẢI TIẾN (2A: MẤT CÂN BẰNG LỚP & 2B: ĐẶC TRƯNG MỚI)")
        print("=" * 80)
        df_2a, sum_2a, df_2b, sum_2b = run_step2_ablation()
        _print_step2_summary(df_2a, sum_2a, df_2b, sum_2b)

    if args.step in ("3", "all"):
        print("\n" + "=" * 80)
        print("BƯỚC 3: TINH CHỈNH THAM SỐ (5-FOLD CV) & TỐI ƯU NGƯỠNG 3 MỨC ĐỎ / VÀNG / XANH")
        print("=" * 80)
        df_3a, winners_df, df_3b_thresh, df_3b_tiers = run_step3_tuning()
        _print_step3_summary(df_3a, winners_df, df_3b_thresh, df_3b_tiers)

    if args.step in ("4", "all"):
        print("\n" + "=" * 80)
        print("BƯỚC 4: ĐÁNH GIÁ CHÍNH THỨC 1 LẦN DUY NHẤT TRÊN TẬP TEST (664 SINH VIÊN)")
        print("=" * 80)
        final_df, thresh_df, tiers_df, cm_df = run_step4_final_test()
        _print_step4_summary(final_df, thresh_df, tiers_df, cm_df)

    if args.step in ("5", "all"):
        print("\n" + "=" * 80)
        print("BƯỚC 5: ĐÓNG GÓI MÔ HÌNH (.JOBLIB), VẼ 5 BIỂU ĐỒ & XUẤT BÁO CÁO TỔNG KẾT")
        print("=" * 80)
        run_step5_deliverables()


if __name__ == "__main__":
    main()
