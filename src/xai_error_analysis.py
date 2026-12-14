"""
xai_error_analysis.py - Giải thích mô hình (XAI: SHAP & Permutation Importance),
Phân tích lỗi (False Negative & nhiễu lớp Enrolled) và Xâu chuỗi khuyến nghị (Người 5 - Duy).
=================================================================================================
Chạy: python src/xai_error_analysis.py

Đầu vào (từ Người 1, 2, 3, 4):
  * data/processed/clean_full.csv, splits.csv, student_clusters.csv
  * models/*.joblib & models/model_manifest.json (8 mô hình đã huấn luyện & chốt từ Người 4)
  * reports/classification/tables/step4_predictions_{val,test}.csv

Đầu ra (reports/xai/):
  * tables/*.csv         : SHAP toàn cục (4 mốc + chi tiết one-hot sem1), Permutation Importance,
                           đối chiếu SHAP vs Perm (đa cộng tuyến), phân tích FN theo cụm & cơ chế,
                           nhiễu lớp Enrolled, 4 ca cá nhân, bảng xâu chuỗi khuyến nghị.
  * 01..07_*.png         : 7 biểu đồ trực quan phục vụ báo cáo cuối kỳ.
  * xai_findings.txt     : báo cáo tóm tắt toàn bộ số liệu XAI & phân tích lỗi.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as P
import classification as C

for _w in (FutureWarning, UserWarning):
    warnings.filterwarnings("ignore", category=_w)
sns.set_theme(style="whitegrid", font_scale=0.92)

# ----------------------------------------------------------------------------
# 0. CẤU HÌNH & NHÃN HIỂN THỊ
# ----------------------------------------------------------------------------
OUT_DIR = P.ROOT / "reports" / "xai"
TAB_DIR = OUT_DIR / "tables"
MODEL_DIR = P.ROOT / "models"
CLUSTERS_PATH = P.PROC_DIR / "student_clusters.csv"
PRED_TEST_PATH = P.ROOT / "reports" / "classification" / "tables" / "step4_predictions_test.csv"
PRED_VAL_PATH = P.ROOT / "reports" / "classification" / "tables" / "step4_predictions_val.csv"

BINARY_STAGES = ("enroll_strict", "enroll_full", "sem1", "sem2")
STAGE_TITLES = {
    "enroll_strict": "Nhập học - Chặt (22 cột, XGBoost)",
    "enroll_full": "Nhập học - Đủ (24 cột, RandomForest)",
    "sem1": "Sau kỳ 1 - Tối ưu (30 cột, LogReg)",
    "sem2": "Sau kỳ 2 (48 cột eng., XGBoost)",
}

COLOR_POS = "#d1495b"   # Tăng nguy cơ Dropout
COLOR_NEG = "#00798c"   # Giảm nguy cơ Dropout
COLOR_NOM = "#6c757d"   # Biến danh mục đa nhãn (không có 1 chiều đơn điệu)
COLOR_WARN = "#edae49"

FEAT_VI = {
    "tuition_up_to_date": "Đóng học phí đúng hạn",
    "debtor": "Đang nợ học phí",
    "scholarship_holder": "Có học bổng",
    "age_at_enrollment": "Tuổi khi nhập học",
    "gender": "Giới tính (Nam=1)",
    "attendance": "Học ban ngày (=1)",
    "displaced": "SV xa nhà (=1)",
    "special_needs": "Nhu cầu đặc biệt",
    "international": "SV quốc tế",
    "admission_grade": "Điểm xét tuyển đầu vào",
    "previous_qualification_grade": "Điểm bậc học trước",
    "application_order": "Thứ tự nguyện vọng",
    "course": "Ngành học",
    "application_mode": "Phương thức xét tuyển",
    "marital_status": "Tình trạng hôn nhân",
    "previous_qualification": "Bậc học trước",
    "nationality": "Quốc tịch",
    "mother_qualification": "Học vấn mẹ",
    "father_qualification": "Học vấn cha",
    "mother_occupation": "Nghề nghiệp mẹ",
    "father_occupation": "Nghề nghiệp cha",
    "unemployment_rate": "Tỷ lệ thất nghiệp",
    "inflation_rate": "Tỷ lệ lạm phát",
    "gdp": "Tăng trưởng GDP",
    "cu1_credited": "Số môn miễn giảm kỳ 1",
    "cu1_enrolled": "Số môn đăng ký kỳ 1",
    "cu1_evaluations": "Số lượt đánh giá kỳ 1",
    "cu1_approved": "Số môn đậu kỳ 1",
    "cu1_grade": "Điểm TB kỳ 1",
    "cu1_without_eval": "Số môn không đánh giá kỳ 1",
    "cu2_credited": "Số môn miễn giảm kỳ 2",
    "cu2_enrolled": "Số môn đăng ký kỳ 2",
    "cu2_evaluations": "Số lượt đánh giá kỳ 2",
    "cu2_approved": "Số môn đậu kỳ 2",
    "cu2_grade": "Điểm TB kỳ 2",
    "cu2_without_eval": "Số môn không đánh giá kỳ 2",
    "approval_rate_1": "Tỷ lệ đậu kỳ 1",
    "approval_rate_2": "Tỷ lệ đậu kỳ 2",
    "eval_per_enrolled_1": "Lượt thi / môn đăng ký kỳ 1",
    "eval_per_enrolled_2": "Lượt thi / môn đăng ký kỳ 2",
    "no_cu_record_1": "Không có bản ghi môn kỳ 1",
    "sem1_zero_approved": "Đậu 0 môn kỳ 1 (có ĐK)",
    "sem2_zero_approved": "Đậu 0 môn kỳ 2 (có ĐK)",
    "delta_approval_2_1": "Biến thiên tỷ lệ đậu (K2-K1)",
    "delta_grade_2_1": "Biến thiên điểm TB (K2-K1)",
    "total_approved_12": "Tổng số môn đậu 2 kỳ",
    "grade_diff_adm_prev": "Chênh điểm ĐH - bậc trước",
    "is_mature_23plus": "Tuổi > 23 (=1)",
}


def feat_label(col: str) -> str:
    return FEAT_VI.get(col, col)


def format_onehot_label(col_out: str) -> str:
    """Chuyển tên cột one-hot (vd: course_12, application_mode_39) sang nhãn dễ đọc."""
    for nom, lmap in (
        ("course", P.COURSE_LABELS),
        ("application_mode", P.APPLICATION_MODE_LABELS),
        ("marital_status", P.MARITAL_LABELS),
    ):
        prefix = f"{nom}_"
        if col_out.startswith(prefix):
            raw_val = col_out[len(prefix):]
            if raw_val == "infrequent_sklearn":
                return f"{feat_label(nom)}: Nhóm hiếm (<1%)"
            try:
                v_int = int(float(raw_val))
                lbl = lmap.get(v_int, raw_val)
                return f"{feat_label(nom)}: {lbl}"
            except ValueError:
                return f"{feat_label(nom)}: {raw_val}"
    for nom in P.NOMINAL_COLS:
        prefix = f"{nom}_"
        if col_out.startswith(prefix):
            raw_val = col_out[len(prefix):]
            if raw_val == "infrequent_sklearn":
                return f"{feat_label(nom)}: Nhóm hiếm (<1%)"
            return f"{feat_label(nom)} (mã {raw_val})"
    return feat_label(col_out)


def _map_onehot_to_raw(feature_names_out: list[str], feature_names_in: list[str]) -> dict[str, list[int]]:
    """Ánh xạ mỗi cột đầu vào gốc -> danh sách chỉ số cột sau khi tiền xử lý (dùng tính cộng SHAP)."""
    in_set = set(feature_names_in)
    nom_sorted = sorted([c for c in P.NOMINAL_COLS if c in in_set], key=len, reverse=True)
    groups: dict[str, list[int]] = {c: [] for c in feature_names_in}
    for idx, out_col in enumerate(feature_names_out):
        if out_col in groups:
            groups[out_col].append(idx)
            continue
        matched = None
        for nom in nom_sorted:
            if out_col.startswith(f"{nom}_"):
                matched = nom
                break
        if matched is None:
            raise ValueError(f"Không ánh xạ được cột sau encoding '{out_col}' về cột gốc.")
        groups[matched].append(idx)
    return groups


# ----------------------------------------------------------------------------
# 1. NẠP DỮ LIỆU, MÔ HÌNH & TÍNH SHAP + PERMUTATION IMPORTANCE
# ----------------------------------------------------------------------------
def load_stage_bundle_and_data(manifest_entry: dict) -> dict:
    """Nạp bundle .joblib + tập train/val/test đúng mốc thời gian và feature_set."""
    bundle = joblib.load(P.ROOT / manifest_entry["file"])
    stage = bundle["stage"]
    target = bundle["target"]
    strict = bundle["strict"]

    X_tr_raw, y_tr = P.load_split(stage, "train", target=target, strict=strict, with_id=True)
    X_va_raw, y_va = P.load_split(stage, "val", target=target, strict=strict, with_id=True)
    X_te_raw, y_te = P.load_split(stage, "test", target=target, strict=strict, with_id=True)

    id_te = X_te_raw[P.ID_COL].to_numpy()
    id_va = X_va_raw[P.ID_COL].to_numpy()
    X_tr = X_tr_raw.drop(columns=[P.ID_COL])
    X_va = X_va_raw.drop(columns=[P.ID_COL])
    X_te = X_te_raw.drop(columns=[P.ID_COL])

    if bundle["feature_set"] == "engineered":
        X_tr = C.add_domain_features(X_tr, stage)
        X_va = C.add_domain_features(X_va, stage)
        X_te = C.add_domain_features(X_te, stage)

    assert list(X_te.columns) == bundle["feature_names_in"], f"Sai cột ở {manifest_entry['file']}"
    return {
        "bundle": bundle,
        "X_tr": X_tr, "y_tr": y_tr,
        "X_va": X_va, "y_va": y_va, "id_va": id_va,
        "X_te": X_te, "y_te": y_te, "id_te": id_te,
    }


def compute_shap_for_binary_stage(data: dict) -> dict:
    """
    Tính SHAP cho 1 mô hình nhị phân:
      - LogReg -> shap.LinearExplainer với toàn bộ tập train làm background (không lấy mẫu ngẫu nhiên).
      - XGBoost / RandomForest / LightGBM -> shap.TreeExplainer.
    Kiểm tra tính cộng (additivity) và gom SHAP của các cột one-hot về từng cột gốc.
    """
    b = data["bundle"]
    pipe = b["pipeline"]
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    model_name = b["model"]

    X_tr_enc = pre.transform(data["X_tr"])
    X_te_enc = pre.transform(data["X_te"])
    feat_out = list(X_te_enc.columns)
    feat_in = list(data["X_te"].columns)

    if model_name == "LogReg":
        masker = shap.maskers.Independent(X_tr_enc, max_samples=len(X_tr_enc))
        explainer = shap.LinearExplainer(clf, masker)
        sv_out = np.asarray(explainer.shap_values(X_te_enc), dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        model_margin = clf.decision_function(X_te_enc)
        scale_unit = "log-odds"
    else:
        explainer = shap.TreeExplainer(clf)
        raw_sv = np.asarray(explainer.shap_values(X_te_enc), dtype=np.float64)
        raw_ev = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
        if raw_sv.ndim == 3:
            # RandomForestClassifier trả về (n, p, 2) theo thang xác suất của từng lớp
            cls_idx = list(clf.classes_).index(1)
            sv_out = raw_sv[:, :, cls_idx]
            base_val = float(raw_ev[cls_idx])
            model_margin = clf.predict_proba(X_te_enc)[:, cls_idx]
            scale_unit = "probability"
        else:
            sv_out = raw_sv
            base_val = float(raw_ev[0])
            # XGBoost TreeExplainer trả về log-odds; kiểm tra đối chiếu với logit(p)
            p1 = np.clip(clf.predict_proba(X_te_enc)[:, 1], 1e-7, 1 - 1e-7)
            model_margin = np.log(p1 / (1.0 - p1))
            scale_unit = "log-odds"

    additivity_err = float(np.max(np.abs(base_val + sv_out.sum(axis=1) - model_margin)))
    assert additivity_err < 1e-3, f"Sai lệch tính cộng SHAP quá lớn ở {b['stage_key']}: {additivity_err}"

    # Gom SHAP one-hot về cột gốc (tính cộng chính xác của SHAP)
    groups = _map_onehot_to_raw(feat_out, feat_in)
    sv_raw = np.zeros((len(X_te_enc), len(feat_in)), dtype=np.float64)
    for j, col in enumerate(feat_in):
        sv_raw[:, j] = sv_out[:, groups[col]].sum(axis=1)

    y_te = data["y_te"].to_numpy()
    rows = []
    for j, col in enumerate(feat_in):
        s_col = sv_raw[:, j]
        vals = data["X_te"][col].to_numpy(dtype=np.float64)
        mean_abs = float(np.mean(np.abs(s_col)))
        is_nom = col in P.NOMINAL_COLS
        if is_nom or np.std(vals) == 0 or np.std(s_col) == 0:
            rho = np.nan
            direction = "Danh mục đa nhãn" if is_nom else "Không đổi"
        else:
            rho = float(spearmanr(vals, s_col).statistic)
            if rho >= 0.15:
                direction = "Tăng rủi ro Dropout"
            elif rho <= -0.15:
                direction = "Giảm rủi ro Dropout"
            else:
                direction = "Phi tuyến / yếu"
        rows.append({
            "stage_key": b["stage_key"],
            "model": model_name,
            "scale_unit": scale_unit,
            "feature": col,
            "feature_vi": feat_label(col),
            "feature_type": "nominal" if is_nom else ("binary" if (col in P.BINARY_COLS or col in C.ENGINEERED_BIN_COLS) else "numeric"),
            "mean_abs_shap": mean_abs,
            "mean_shap_dropout": float(s_col[y_te == 1].mean()),
            "mean_shap_non_dropout": float(s_col[y_te == 0].mean()),
            "spearman_val_vs_shap": rho,
            "direction": direction,
        })

    summary_df = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    total_abs = summary_df["mean_abs_shap"].sum()
    summary_df["shap_share_pct"] = (summary_df["mean_abs_shap"] / total_abs * 100.0).round(2)
    summary_df["rank_shap"] = np.arange(1, len(summary_df) + 1)

    detail_df = None
    if b["encoding"] == "onehot":
        d_rows = []
        for j, col_out in enumerate(feat_out):
            s_col = sv_out[:, j]
            vals = X_te_enc[col_out].to_numpy(dtype=np.float64)
            rho = float(spearmanr(vals, s_col).statistic) if (np.std(vals) > 0 and np.std(s_col) > 0) else np.nan
            # Với biến nhị phân/dummy 0-1: tác động trung bình khi giá trị = 1
            pos_mask = vals > 0.5
            effect_when_1 = float(s_col[pos_mask].mean()) if pos_mask.any() else np.nan
            d_rows.append({
                "feature_out": col_out,
                "label_vi": format_onehot_label(col_out),
                "mean_abs_shap": float(np.mean(np.abs(s_col))),
                "spearman_val_vs_shap": rho,
                "mean_shap_when_present": effect_when_1,
                "n_present_test": int(pos_mask.sum()),
            })
        detail_df = pd.DataFrame(d_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        detail_df["rank"] = np.arange(1, len(detail_df) + 1)

    return {
        "stage_key": b["stage_key"],
        "model": model_name,
        "scale_unit": scale_unit,
        "base_val": base_val,
        "additivity_err": additivity_err,
        "sv_raw": sv_raw,
        "sv_out": sv_out,
        "X_te_enc": X_te_enc,
        "feat_in": feat_in,
        "feat_out": feat_out,
        "summary_df": summary_df,
        "detail_df": detail_df,
    }


def compute_permutation_for_binary_stage(data: dict, n_repeats: int = 20) -> pd.DataFrame:
    """Tính Permutation Importance theo PR-AUC (average_precision) trực tiếp trên Pipeline đầu vào."""
    b = data["bundle"]
    pipe = b["pipeline"]
    feat_in = list(data["X_te"].columns)

    def _pr_auc_scorer(estimator, X, y) -> float:
        p = estimator.predict_proba(X)[:, list(estimator.named_steps["clf"].classes_).index(1)]
        return float(average_precision_score(y, p))

    perm_te = permutation_importance(
        pipe, data["X_te"], data["y_te"], scoring=_pr_auc_scorer,
        n_repeats=n_repeats, random_state=P.SEED, n_jobs=-1,
    )
    perm_va = permutation_importance(
        pipe, data["X_va"], data["y_va"], scoring=_pr_auc_scorer,
        n_repeats=n_repeats, random_state=P.SEED, n_jobs=-1,
    )

    df = pd.DataFrame({
        "stage_key": b["stage_key"],
        "model": b["model"],
        "feature": feat_in,
        "feature_vi": [feat_label(c) for c in feat_in],
        "perm_test_pr_auc_mean": perm_te.importances_mean,
        "perm_test_pr_auc_std": perm_te.importances_std,
        "perm_val_pr_auc_mean": perm_va.importances_mean,
        "perm_val_pr_auc_std": perm_va.importances_std,
    }).sort_values("perm_test_pr_auc_mean", ascending=False).reset_index(drop=True)
    df["rank_perm_test"] = np.arange(1, len(df) + 1)
    return df


# ----------------------------------------------------------------------------
# 2. PHÂN TÍCH LỖI (FALSE NEGATIVE & NHIỄU LỚP ENROLLED) + CHỌN CA CÁ NHÂN
# ----------------------------------------------------------------------------
def run_error_and_enrolled_analysis(
    df_clean: pd.DataFrame,
    df_clusters: pd.DataFrame,
    pred_test: pd.DataFrame,
) -> dict:
    """Phân tích sâu False Negative theo cụm & cơ chế, và đo mức độ nhiễu của lớp Enrolled trên TEST."""
    base_te = (
        df_clean.merge(df_clusters, on=P.ID_COL, validate="one_to_one")
        .query("split == 'test'")
        .copy()
    )
    base_te["delta_approval_2_1"] = base_te["approval_rate_2"] - base_te["approval_rate_1"]
    base_te["delta_grade_2_1"] = base_te["cu2_grade"] - base_te["cu1_grade"]

    p_b_s1 = pred_test[(pred_test["target"] == "binary") & (pred_test["stage_key"] == "sem1")].set_index(P.ID_COL)
    p_b_s2 = pred_test[(pred_test["target"] == "binary") & (pred_test["stage_key"] == "sem2")].set_index(P.ID_COL)
    p_m_s1 = pred_test[(pred_test["target"] == "multi") & (pred_test["stage_key"] == "sem1")].set_index(P.ID_COL)
    p_m_s2 = pred_test[(pred_test["target"] == "multi") & (pred_test["stage_key"] == "sem2")].set_index(P.ID_COL)

    te = base_te.set_index(P.ID_COL).copy()
    te["p_sem1"] = p_b_s1["dropout_proba"]
    te["pred_sem1_050"] = p_b_s1["y_pred_default"]
    te["pred_sem1_r85"] = p_b_s1["y_pred_r85"]
    te["tier_sem1"] = p_b_s1["risk_tier"]

    te["p_sem2"] = p_b_s2["dropout_proba"]
    te["pred_sem2_050"] = p_b_s2["y_pred_default"]
    te["tier_sem2"] = p_b_s2["risk_tier"]

    te["pred_multi_s1"] = p_m_s1["y_pred_default"]
    te["pred_multi_s2"] = p_m_s2["y_pred_default"]
    te = te.reset_index()

    # --- A. Hiệu năng & FN theo từng cụm chân dung (C0..C5) ---
    cl_rows = []
    for cid, grp in te.groupby("cluster_id"):
        pname = str(grp["persona_name"].iloc[0])
        y = grp[P.TARGET_BIN].to_numpy()
        n_dr = int(y.sum())
        for tag, pred_col in (
            ("sem1_default_0.50", "pred_sem1_050"),
            ("sem1_yellow_0.36", "pred_sem1_r85"),
            ("sem2_default_0.50", "pred_sem2_050"),
        ):
            pr = grp[pred_col].to_numpy()
            tp = int(((y == 1) & (pr == 1)).sum())
            fn = int(((y == 1) & (pr == 0)).sum())
            fp = int(((y == 0) & (pr == 1)).sum())
            cl_rows.append({
                "cluster_id": int(cid),
                "persona_name": pname,
                "setting": tag,
                "n_test": int(len(grp)),
                "n_dropout": n_dr,
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "recall_dropout_pct": round(tp / n_dr * 100.0, 1) if n_dr else np.nan,
                "precision_dropout_pct": round(tp / (tp + fp) * 100.0, 1) if (tp + fp) else np.nan,
            })
    fn_by_cluster_df = pd.DataFrame(cl_rows)

    # --- B. Phân loại cơ chế gây False Negative tại mốc tối ưu sem1 (ngưỡng Vàng 0.36) ---
    fn_mask = (te[P.TARGET_BIN] == 1) & (te["pred_sem1_r85"] == 0)
    tp_mask = (te[P.TARGET_BIN] == 1) & (te["pred_sem1_r85"] == 1)
    tn_mask = (te[P.TARGET_BIN] == 0) & (te["pred_sem1_r85"] == 0)

    def _classify_fn(row: pd.Series) -> str:
        if row["no_cu_record"] == 1:
            return "Animation thiếu dữ liệu môn (0-CU)"
        if (row["cu1_approved"] > 0) and (row["cu2_approved"] == 0 or row["delta_approval_2_1"] <= -0.4):
            return "Gãy gánh đột ngột ở kỳ 2"
        if (row["approval_rate_1"] >= 0.7) and (row["approval_rate_2"] >= 0.7) and (row["tuition_up_to_date"] == 1):
            return "Học lực & học phí đều ổn (ngoài dữ liệu)"
        return "Suy giảm nhẹ / nguyên nhân hỗn hợp"

    fn_cases = te.loc[fn_mask].copy()
    fn_cases["fn_mechanism"] = fn_cases.apply(_classify_fn, axis=1)
    fn_cases["caught_at_sem2"] = (fn_cases["pred_sem2_050"] == 1).astype(int)

    mech_df = (
        fn_cases.groupby("fn_mechanism", as_index=False)
        .agg(
            n_fn=("student_id", "count"),
            caught_at_sem2=("caught_at_sem2", "sum"),
            mean_p_sem1=("p_sem1", "mean"),
            mean_p_sem2=("p_sem2", "mean"),
            mean_cu1_approved=("cu1_approved", "mean"),
            mean_cu2_approved=("cu2_approved", "mean"),
            pct_tuition_ok=("tuition_up_to_date", lambda s: s.mean() * 100.0),
        )
        .sort_values("n_fn", ascending=False)
        .reset_index(drop=True)
    )
    mech_df["pct_of_all_fn"] = (mech_df["n_fn"] / len(fn_cases) * 100.0).round(1)
    for c in ("mean_p_sem1", "mean_p_sem2"):
        mech_df[c] = mech_df[c].round(3)
    for c in ("mean_cu1_approved", "mean_cu2_approved", "pct_tuition_ok"):
        mech_df[c] = mech_df[c].round(1)

    # So sánh hồ sơ FN vs TP vs TN ở sem1 (ngưỡng Vàng 0.36)
    prof_cols = [
        "p_sem1", "p_sem2", "age_at_enrollment", "admission_grade",
        "cu1_approved", "cu1_grade", "approval_rate_1",
        "cu2_approved", "cu2_grade", "approval_rate_2", "delta_approval_2_1",
        "tuition_up_to_date", "debtor", "scholarship_holder", "no_cu_record",
    ]
    grp_comp = pd.DataFrame({
        "TP_sem1_yellow (n=" + str(int(tp_mask.sum())) + ")": te.loc[tp_mask, prof_cols].mean(),
        "FN_sem1_yellow (n=" + str(int(fn_mask.sum())) + ")": te.loc[fn_mask, prof_cols].mean(),
        "TN_sem1_yellow (n=" + str(int(tn_mask.sum())) + ")": te.loc[tn_mask, prof_cols].mean(),
    }).round(3)
    grp_comp.index.name = "feature"

    # --- C. Phân tích nhiễu lớp Enrolled ---
    enrolled_rows = []
    # 1) 3-class Dropout FN breakdown
    for sk, col in (("multi_sem1", "pred_multi_s1"), ("multi_sem2", "pred_multi_s2")):
        dr = te[te[P.TARGET_COL] == "Dropout"]
        n_dr = len(dr)
        n_ok = int((dr[col] == 0).sum())
        n_to_enr = int((dr[col] == 1).sum())
        n_to_grad = int((dr[col] == 2).sum())
        n_err = n_to_enr + n_to_grad
        enrolled_rows.append({
            "analysis": f"{sk}: Dropout bị bỏ sót -> dự đoán thành gì",
            "total_group": n_dr,
            "n_correct_or_other": n_ok,
            "n_enrolled": n_to_enr,
            "n_graduate": n_to_grad,
            "pct_enrolled_in_errors": round(n_to_enr / n_err * 100.0, 1) if n_err else 0.0,
        })
    # 2) Binary False Positive breakdown (Enrolled vs Graduate)
    for sk, col in (("binary_sem1_0.50", "pred_sem1_050"), ("binary_sem1_yellow_0.36", "pred_sem1_r85"), ("binary_sem2_0.50", "pred_sem2_050")):
        fp = te[(te[P.TARGET_BIN] == 0) & (te[col] == 1)]
        n_fp = len(fp)
        n_enr = int((fp[P.TARGET_COL] == "Enrolled").sum())
        n_grad = int((fp[P.TARGET_COL] == "Graduate").sum())
        enrolled_rows.append({
            "analysis": f"{sk}: False Positive thực chất là lớp nào",
            "total_group": n_fp,
            "n_correct_or_other": 0,
            "n_enrolled": n_enr,
            "n_graduate": n_grad,
            "pct_enrolled_in_errors": round(n_enr / n_fp * 100.0, 1) if n_fp else 0.0,
        })
    enrolled_df = pd.DataFrame(enrolled_rows)

    proba_by_class = (
        te.groupby(P.TARGET_COL)[["p_sem1", "p_sem2", "cu1_approved", "cu2_approved", "cu1_grade", "tuition_up_to_date"]]
        .agg(["count", "mean", "median"])
        .loc[P.CLASS_ORDER]
    )

    # Xuất chi tiết các ca FN
    fn_export_cols = [
        P.ID_COL, "cluster_id", "persona_name", "fn_mechanism", "p_sem1", "p_sem2", "caught_at_sem2",
        "age_at_enrollment", "admission_grade", "course", "tuition_up_to_date", "debtor", "scholarship_holder",
        "cu1_enrolled", "cu1_approved", "cu1_grade", "approval_rate_1",
        "cu2_enrolled", "cu2_approved", "cu2_grade", "approval_rate_2", "delta_approval_2_1",
    ]
    fn_cases_out = fn_cases[fn_export_cols].sort_values("p_sem1", ascending=True).reset_index(drop=True)

    return {
        "te": te,
        "fn_by_cluster_df": fn_by_cluster_df,
        "mech_df": mech_df,
        "grp_comp": grp_comp,
        "enrolled_df": enrolled_df,
        "proba_by_class": proba_by_class,
        "fn_cases_out": fn_cases_out,
    }


def select_local_cases(te: pd.DataFrame) -> list[dict]:
    """Chọn 4 ca cá nhân tiêu biểu trên TEST để giải thích SHAP cục bộ."""
    cases = []

    # 1. TP Đỏ điển hình (C0, xác suất rất cao ở sem1)
    c1 = te[(te[P.TARGET_BIN] == 1) & (te["cluster_id"] == 0) & (te["tuition_up_to_date"] == 0) & (te["cu1_approved"] == 0)]
    r1 = c1.sort_values("p_sem1", ascending=False).iloc[0]
    cases.append({
        "case_id": "Case 1: TP Đỏ (C0 - Khủng hoảng kép)",
        "student_id": int(r1[P.ID_COL]),
        "role": "TP_Red",
        "stage_focus": "sem1",
    })

    # 2. TP Vàng (bị bỏ sót ở 0.50 nhưng bắt được nhờ ngưỡng Vàng 0.36)
    c2 = te[(te[P.TARGET_BIN] == 1) & (te["pred_sem1_050"] == 0) & (te["pred_sem1_r85"] == 1)]
    r2 = c2.sort_values("p_sem1", ascending=False).iloc[len(c2) // 2]
    cases.append({
        "case_id": "Case 2: TP Vàng (Cứu được nhờ ngưỡng 0.36)",
        "student_id": int(r2[P.ID_COL]),
        "role": "TP_Yellow_Saved",
        "stage_focus": "sem1",
    })

    # 3. FN Bỏ sót ở Sem 1 do 'Gãy gánh kỳ 2' nhưng bắt được ở Sem 2
    c3 = te[
        (te[P.TARGET_BIN] == 1) & (te["pred_sem1_r85"] == 0) & (te["pred_sem2_050"] == 1)
        & (te["cu1_approved"] >= 4) & (te["cu2_approved"] == 0)
    ]
    if c3.empty:
        c3 = te[(te[P.TARGET_BIN] == 1) & (te["pred_sem1_r85"] == 0) & (te["pred_sem2_050"] == 1)]
    r3 = c3.sort_values("p_sem2", ascending=False).iloc[0]
    cases.append({
        "case_id": "Case 3: FN Kỳ 1 -> Bắt ở Kỳ 2 (Gãy gánh K2)",
        "student_id": int(r3[P.ID_COL]),
        "role": "FN_Sem1_Collapse_Sem2",
        "stage_focus": "both",
    })

    # 4. FP thực tế là lớp Enrolled (minh họa ranh giới mờ của Enrolled)
    c4 = te[(te[P.TARGET_COL] == "Enrolled") & (te["pred_sem1_050"] == 1)]
    r4 = c4.sort_values("p_sem1", ascending=False).iloc[len(c4) // 4]
    cases.append({
        "case_id": "Case 4: FP là SV Enrolled (Nhiễu ranh giới)",
        "student_id": int(r4[P.ID_COL]),
        "role": "FP_Enrolled",
        "stage_focus": "sem1",
    })

    return cases


# ----------------------------------------------------------------------------
# 3. XÂU CHUỖI KHUYẾN NGHỊ (PHÂN CỤM + LUẬT KẾT HỢP + SHAP + ERROR ANALYSIS)
# ----------------------------------------------------------------------------
def build_triangulation_playbook(fn_by_cluster_df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp bảng liên kết 6 chân dung sinh viên với Luật kết hợp, SHAP, Recall TEST và hành động."""
    s1_y = fn_by_cluster_df[fn_by_cluster_df["setting"] == "sem1_yellow_0.36"].set_index("cluster_id")
    s2 = fn_by_cluster_df[fn_by_cluster_df["setting"] == "sem2_default_0.50"].set_index("cluster_id")

    playbook = [
        (0, "Khủng hoảng học lực & tài chính sớm", "93.3%",
         "admission=Low & age>23 & sem1_appr=0pct (100%); tuition=Late (97.9%)",
         "cu1_approved=0, cu1_grade=0, tuition_up_to_date=0, age>23",
         "Nhập học + Ngay sau Kỳ 1 (Đỏ)",
         "Can thiệp khẩn cấp: tư vấn 1-1 bắt buộc, gia hạn/hỗ trợ học phí, lộ trình giảm tải tín chỉ"),
        (1, "Bỏ thi / vắng đánh giá nhiều môn", "53.8%",
         "sem2_appr=0pct (94.1%); scholar=No & sem1_noEval>=1 & sem2_appr=0pct (100%)",
         "cu1/cu2_without_eval tăng, cu1_approved thấp, không học bổng",
         "Giữa & Sau Kỳ 1 (Đỏ/Vàng)",
         "Cảnh báo chuyên cần sớm khi vắng thi >=1 môn; cố vấn học tập liên hệ trước kỳ thi cuối kỳ 2"),
        (2, "Animation thiếu dữ liệu môn học (enrolled=0)", "45.5%",
         "tuition=Late (88.2%, Lift_c=1.94); debtor=Yes (81.2%)",
         "Tín hiệu học vụ bị mù (no_cu_record=1) -> phụ thuộc tín hiệu tài chính",
         "Ngay từ Kỳ 1 (hệ thống dữ liệu + tài chính)",
         "Chuẩn hóa ghi nhận điểm/tín chỉ khoa Animation (tránh điểm mù mô hình); theo dõi sát chậm học phí"),
        (3, "Chuyển ngành / miễn giảm tín chỉ", "26.9%",
         "Tuổi cao (~29.6), nhiều học tối (31%), tỷ lệ đậu môn cao nếu ổn định",
         "cu1_credited cao, attendance=Evening, tuition_up_to_date",
         "Sau Kỳ 1 (Vàng khi có tín hiệu tài chính/rớt môn)",
         "Hỗ trợ lịch học linh hoạt cho SV vừa học vừa làm; nhắc đóng học phí định kỳ"),
        (4, "Đầu vào cao & ổn định (chủ yếu tại chỗ)", "20.4%",
         "Rủi ro ẩn: nhóm 'gãy gánh đột ngột ở kỳ 2' (sem2_appr=0pct, Dropout 91.3%)",
         "Đậu ổn kỳ 1 nhưng trượt đột ngột kỳ 2 (delta_approval_2_1 âm sâu)",
         "Giữa Kỳ 2 (Check-in giữa kỳ)",
         "Thêm điểm kiểm tra giữa kỳ 2 (điểm quá trình/vắng thi) để bắt nhóm gãy gánh đột ngột"),
        (5, "Sinh viên trẻ xa nhà ổn định", "16.7%",
         "Nhóm an toàn nhất (học bổng cao 33.2%, đóng học phí 94.6%)",
         "cu1_approved cao, scholarship_holder=1, tuổi <=19",
         "Tự động hóa mức Xanh (chi phí thấp)",
         "Duy trì nhắc lịch tự động; ưu tiên nguồn lực cố vấn cho cụm C0, C1, C2 và nhóm Vàng/Đỏ"),
    ]

    rows = []
    for cid, pname, drop_tr, rules_str, shap_str, stage_act, action in playbook:
        rows.append({
            "cluster_id": cid,
            "persona_name": pname,
            "dropout_train": drop_tr,
            "test_recall_sem1_yellow_pct": float(s1_y.loc[cid, "recall_dropout_pct"]),
            "test_fn_sem1_yellow": int(s1_y.loc[cid, "fn"]),
            "test_recall_sem2_pct": float(s2.loc[cid, "recall_dropout_pct"]),
            "key_association_rules": rules_str,
            "key_shap_drivers": shap_str,
            "intervention_timing": stage_act,
            "recommended_action": action,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 4. VẼ 7 BIỂU ĐỒ BÁO CÁO
# ----------------------------------------------------------------------------
def _bar_color_from_direction(direction: str) -> str:
    if direction == "Tăng rủi ro Dropout":
        return COLOR_POS
    if direction == "Giảm rủi ro Dropout":
        return COLOR_NEG
    return COLOR_NOM


def plot_01_shap_global_4stages(shap_results: dict[str, dict]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    for ax, sk in zip(axes.ravel(), BINARY_STAGES):
        res = shap_results[sk]
        top = res["summary_df"].head(10).iloc[::-1].reset_index(drop=True)
        y = np.arange(len(top))
        colors = [_bar_color_from_direction(d) for d in top["direction"]]
        ax.barh(y, top["mean_abs_shap"], color=colors, alpha=0.90, height=0.68)
        xmax = float(top["mean_abs_shap"].max())
        for i, r in top.iterrows():
            ax.text(
                r["mean_abs_shap"] + xmax * 0.02, i,
                f"{r['mean_abs_shap']:.3f} ({r['shap_share_pct']:.1f}%)",
                va="center", ha="left", fontsize=8.0, color="#22223b",
            )
        ax.set_yticks(y)
        ax.set_yticklabels(top["feature_vi"], fontsize=8.6)
        ax.set_xlim(0, xmax * 1.32)
        ax.set_xlabel(f"Mean |SHAP| ({res['scale_unit']})")
        ax.set_title(STAGE_TITLES[sk], fontsize=10.8, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.grid(axis="y", visible=False)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=COLOR_POS, label="Giá trị cao -> Tăng rủi ro Dropout (rho >= +0.15)"),
        Patch(facecolor=COLOR_NEG, label="Giá trị cao -> Giảm rủi ro Dropout (rho <= -0.15)"),
        Patch(facecolor=COLOR_NOM, label="Biến danh mục đa nhãn / phi tuyến"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=True, fontsize=9.0)
    fig.suptitle("Top 10 yếu tố tác động mạnh nhất qua 4 mốc thời gian (SHAP toàn cục trên tập Test)", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=2.2, w_pad=2.0)
    p = OUT_DIR / "01_shap_global_4stages.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_02_shap_beeswarm_sem1_sem2(shap_results: dict[str, dict], stage_data: dict[str, dict]) -> Path:
    """Vẽ biểu đồ phân bố chiều tác động SHAP (beeswarm tùy biến) cho mốc Sem 1 và Sem 2."""
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.4))
    rng = np.random.default_rng(P.SEED)

    for ax, sk, title in (
        (axes[0], "sem1", "Mốc tối ưu: Sau kỳ 1 (LogReg - Top 12 biến số/nhị phân)"),
        (axes[1], "sem2", "Mốc đối chứng: Sau kỳ 2 (XGBoost - Top 12 biến số/nhị phân)"),
    ):
        res = shap_results[sk]
        X_te = stage_data[sk]["X_te"]
        # Lọc biến số & nhị phân để tô màu Thấp->Cao đúng nghĩa (không tô màu mã nominal tùy ý)
        sub_df = res["summary_df"][res["summary_df"]["feature_type"] != "nominal"].head(12).iloc[::-1].reset_index(drop=True)
        feat_to_idx = {f: i for i, f in enumerate(res["feat_in"])}

        ax.axvline(0.0, color="#22223b", lw=1.0, ls="--", zorder=1)
        sc_last = None
        for row_i, r in sub_df.iterrows():
            col = r["feature"]
            j = feat_to_idx[col]
            sv = res["sv_raw"][:, j]
            vals = X_te[col].to_numpy(dtype=np.float64)
            q05, q95 = np.quantile(vals, [0.05, 0.95])
            v_norm = np.clip((vals - q05) / max(q95 - q05, 1e-9), 0.0, 1.0)
            jitter = rng.uniform(-0.24, 0.24, size=len(sv))
            sc_last = ax.scatter(
                sv, np.full_like(sv, row_i, dtype=float) + jitter,
                c=v_norm, cmap="coolwarm", s=11, alpha=0.68, edgecolors="none", zorder=2,
            )
        ax.set_yticks(np.arange(len(sub_df)))
        ax.set_yticklabels(sub_df["feature_vi"], fontsize=8.8)
        ax.set_xlabel("Giá trị SHAP (log-odds: >0 đẩy về Dropout, <0 đẩy về An toàn)")
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.grid(axis="y", visible=False)

    fig.subplots_adjust(right=0.91, wspace=0.32)
    cbar_ax = fig.add_axes([0.93, 0.16, 0.015, 0.68])
    cbar = fig.colorbar(sc_last, cax=cbar_ax)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Thấp", "Cao"])
    cbar.set_label("Giá trị thuộc tính", fontsize=9.0)
    fig.suptitle("Chiều tác động của từng thuộc tính lên dự đoán Dropout (SHAP Summary - Test)", fontsize=12.8, fontweight="bold", y=1.01)
    p = OUT_DIR / "02_shap_beeswarm_sem1_sem2.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_03_shap_vs_permutation(cmp_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))
    for ax, sk in zip(axes, ("enroll_full", "sem1", "sem2")):
        sub = cmp_df[cmp_df["stage_key"] == sk].sort_values("perm_test_pr_auc_mean", ascending=False).head(10).iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub))
        ax.barh(y, sub["perm_test_pr_auc_mean"], xerr=sub["perm_test_pr_auc_std"], color=COLOR_NEG, alpha=0.88, height=0.65, capsize=2.5)
        xmax = max(float((sub["perm_test_pr_auc_mean"] + sub["perm_test_pr_auc_std"]).max()), 0.02)
        for i, r in sub.iterrows():
            ax.text(
                max(r["perm_test_pr_auc_mean"] + r["perm_test_pr_auc_std"], 0.0) + xmax * 0.03,
                i, f"#{int(r['rank_shap'])} SHAP", va="center", ha="left", fontsize=7.8, color="#b5172d", fontweight="bold",
            )
        ax.set_yticks(y)
        ax.set_yticklabels(sub["feature_vi"], fontsize=8.3)
        ax.set_xlim(min(0.0, float(sub["perm_test_pr_auc_mean"].min()) - 0.005), xmax * 1.38)
        ax.set_xlabel("Mức giảm PR-AUC trên Test khi hoán vị")
        ax.set_title(STAGE_TITLES[sk], fontsize=10.2, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.grid(axis="y", visible=False)

    fig.suptitle("Permutation Importance (PR-AUC Drop trên Test) đối chiếu thứ hạng SHAP (#SHAP)", fontsize=12.6, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=1.8)
    p = OUT_DIR / "03_shap_vs_permutation_importance.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_04_local_shap_cases(
    cases: list[dict],
    te: pd.DataFrame,
    shap_results: dict[str, dict],
    stage_data: dict[str, dict],
) -> tuple[Path, pd.DataFrame]:
    """Vẽ 4 ca cá nhân tiêu biểu (riêng Case 3 vẽ so sánh Sem 1 vs Sem 2 ngay cạnh nhau -> 2x2 hoặc 2x3)."""
    # Tạo lưới 2x3 để hiển thị Case 1, Case 2, Case 4 (Sem 1) và Case 3 (Sem 1 vs Sem 2) cực kỳ trực quan!
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6))
    te_idx = te.set_index(P.ID_COL)
    id_pos_s1 = {int(sid): i for i, sid in enumerate(stage_data["sem1"]["id_te"])}
    id_pos_s2 = {int(sid): i for i, sid in enumerate(stage_data["sem2"]["id_te"])}

    panel_specs = [
        (axes[0, 0], cases[0], "sem1"),
        (axes[0, 1], cases[1], "sem1"),
        (axes[0, 2], cases[3], "sem1"),
        (axes[1, 0], cases[2], "sem1"),
        (axes[1, 1], cases[2], "sem2"),
    ]
    summary_rows = []

    for ax, cinfo, sk in panel_specs:
        sid = cinfo["student_id"]
        row_meta = te_idx.loc[sid]
        res = shap_results[sk]
        idx = id_pos_s1[sid] if sk == "sem1" else id_pos_s2[sid]
        sv = res["sv_raw"][idx]
        X_row = stage_data[sk]["X_te"].iloc[idx]

        order = np.argsort(np.abs(sv))[::-1][:8][::-1]
        vals_sv = sv[order]
        labels = []
        for j in order:
            fname = res["feat_in"][j]
            raw_v = X_row[fname]
            if fname == "course":
                v_str = P.COURSE_LABELS.get(int(raw_v), str(int(raw_v)))[:18]
            elif fname == "application_mode":
                v_str = P.APPLICATION_MODE_LABELS.get(int(raw_v), str(int(raw_v)))[:16]
            elif isinstance(raw_v, (float, np.floating)) and not float(raw_v).is_integer():
                v_str = f"{raw_v:.2f}"
            else:
                v_str = str(int(raw_v)) if isinstance(raw_v, (int, np.integer, float, np.floating)) else str(raw_v)
            labels.append(f"{feat_label(fname)} = {v_str}")

        y = np.arange(len(order))
        colors = [COLOR_POS if v >= 0 else COLOR_NEG for v in vals_sv]
        ax.barh(y, vals_sv, color=colors, alpha=0.90, height=0.66)
        ax.axvline(0.0, color="#22223b", lw=0.9)
        lim = max(float(np.max(np.abs(vals_sv))) * 1.35, 0.25)
        for i, v in enumerate(vals_sv):
            ha = "left" if v >= 0 else "right"
            off = lim * 0.03 if v >= 0 else -lim * 0.03
            ax.text(v + off, i, f"{v:+.2f}", va="center", ha=ha, fontsize=8.0, fontweight="bold", color="#22223b")

        p_val = float(row_meta["p_sem1"] if sk == "sem1" else row_meta["p_sem2"])
        tier_str = str(row_meta["tier_sem1"] if sk == "sem1" else row_meta["tier_sem2"]).split(" ")[0]
        stage_tag = "Sau Kỳ 1" if sk == "sem1" else "Sau Kỳ 2"
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.0)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("SHAP (log-odds)")
        ax.set_title(
            f"{cinfo['case_id']}\n[SV #{sid} | Thực: {row_meta[P.TARGET_COL]} | Cụm C{int(row_meta['cluster_id'])} | {stage_tag}: P={p_val:.2f} ({tier_str})]",
            fontsize=9.2, fontweight="bold", pad=8,
        )
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.grid(axis="y", visible=False)

        top_pos = sorted([(res["feat_in"][j], float(sv[j])) for j in range(len(sv)) if sv[j] > 0], key=lambda x: -x[1])[:3]
        top_neg = sorted([(res["feat_in"][j], float(sv[j])) for j in range(len(sv)) if sv[j] < 0], key=lambda x: x[1])[:3]
        summary_rows.append({
            "case_id": cinfo["case_id"],
            "role": cinfo["role"],
            "stage_explained": sk,
            "student_id": sid,
            "true_target": str(row_meta[P.TARGET_COL]),
            "cluster_id": int(row_meta["cluster_id"]),
            "persona_name": str(row_meta["persona_name"]),
            "p_sem1": round(float(row_meta["p_sem1"]), 4),
            "p_sem2": round(float(row_meta["p_sem2"]), 4),
            "cu1_approved": int(row_meta["cu1_approved"]),
            "cu2_approved": int(row_meta["cu2_approved"]),
            "tuition_up_to_date": int(row_meta["tuition_up_to_date"]),
            "top3_risk_drivers": "; ".join(f"{k}({v:+.2f})" for k, v in top_pos),
            "top3_protective_drivers": "; ".join(f"{k}({v:+.2f})" for k, v in top_neg),
        })

    # Panel [1, 2]: hộp tóm tắt diễn giải 4 ca
    ax_txt = axes[1, 2]
    ax_txt.axis("off")
    notes = (
        "TÓM TẮT GIẢI THÍCH CỤC BỘ (4 CA TIÊU BIỂU)\n"
        "───────────────────────────────────────────\n\n"
        "• Case 1 (TP Đỏ - C0): Rớt sạch kỳ 1 + chậm học phí\n"
        "  đẩy SHAP dương rất mạnh -> hệ thống báo Đỏ ngay\n"
        "  sau kỳ 1 để can thiệp khẩn cấp.\n\n"
        "• Case 2 (TP Vàng): Xác suất nằm trong [0.36, 0.50),\n"
        "  bị bỏ sót ở ngưỡng mặc định 0.50 nhưng được bắt\n"
        "  kịp thời nhờ hiệu chỉnh ngưỡng Vàng 0.36.\n\n"
        "• Case 3 (FN Kỳ 1 -> Bắt ở Kỳ 2): Đậu ổn kỳ 1 nên\n"
        "  SHAP kỳ 1 nghiêng về Xanh, nhưng gãy đột ngột về\n"
        "  0 môn đậu kỳ 2 -> minh họa giới hạn vật lý của\n"
        "  dự báo sớm và lý do cần check-in giữa kỳ 2.\n\n"
        "• Case 4 (FP = Enrolled): Học lực yếu tương tự\n"
        "  nhóm bỏ học -> bị báo động dù nhãn là Enrolled.\n"
        "  Trong thực tế nhóm này vẫn rất cần theo dõi!"
    )
    ax_txt.text(
        0.04, 0.96, notes, va="top", ha="left", fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.6", fc="#f8f9fa", ec="#adb5bd", lw=1.0),
    )

    fig.suptitle("Giải thích SHAP mức cá nhân cho các ca tiêu biểu trên tập Test (Đỏ: tăng rủi ro | Xanh: giảm rủi ro)", fontsize=12.8, fontweight="bold", y=1.01)
    fig.tight_layout(h_pad=2.2, w_pad=2.2)
    p = OUT_DIR / "04_local_shap_cases.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p, pd.DataFrame(summary_rows)


def plot_05_error_analysis_fn(fn_by_cluster_df: pd.DataFrame, mech_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Left: Recall theo 6 cụm (sem1 0.50 vs sem1 Vàng 0.36 vs sem2 0.50)
    piv = fn_by_cluster_df.pivot(index="cluster_id", columns="setting", values="recall_dropout_pct").sort_index()
    cnt = fn_by_cluster_df[fn_by_cluster_df["setting"] == "sem1_yellow_0.36"].set_index("cluster_id")
    x = np.arange(len(piv))
    w = 0.26
    for idx_s, (col, lbl, clr) in enumerate((
        ("sem1_default_0.50", "Sau kỳ 1 (0.50)", "#e07a5f"),
        ("sem1_yellow_0.36", "Sau kỳ 1 (Vàng 0.36)", COLOR_POS),
        ("sem2_default_0.50", "Sau kỳ 2 (0.50)", COLOR_NEG),
    )):
        vals = piv[col].to_numpy()
        bars = axes[0].bar(x + (idx_s - 1) * w, vals, width=w, color=clr, alpha=0.92, label=lbl)
        for b in bars:
            h = b.get_height()
            if not np.isnan(h):
                axes[0].text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"C{c}\n(Drop={int(cnt.loc[c, 'n_dropout'])}\nFN={int(cnt.loc[c, 'fn'])})" for c in piv.index], fontsize=8.4)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Recall bắt đúng Dropout trên Test (%)")
    axes[0].set_title("Độ phủ bắt Dropout & số ca bỏ sót (FN) theo 6 chân dung", fontsize=10.8, fontweight="bold", pad=28)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.2, frameon=True)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    # Right: Phân loại cơ chế của 30 ca FN ở sem1 (ngưỡng Vàng 0.36)
    m_plot = mech_df.iloc[::-1].reset_index(drop=True)
    ym = np.arange(len(m_plot))
    axes[1].barh(ym, m_plot["n_fn"], color=COLOR_POS, alpha=0.82, height=0.58, label="Tổng ca FN ở Kỳ 1 (Vàng 0.36)")
    axes[1].barh(ym, m_plot["caught_at_sem2"], color=COLOR_NEG, alpha=0.92, height=0.58, label="Trong đó bắt lại được ở Kỳ 2")
    xmax = max(int(m_plot["n_fn"].max()), 5)
    for i, r in m_plot.iterrows():
        axes[1].text(
            r["n_fn"] + 0.35, i,
            f"{int(r['n_fn'])} ca ({r['pct_of_all_fn']:.1f}%) | K2 bắt lại: {int(r['caught_at_sem2'])}",
            va="center", ha="left", fontsize=8.3, fontweight="bold", color="#22223b",
        )
    axes[1].set_yticks(ym)
    axes[1].set_yticklabels(m_plot["fn_mechanism"], fontsize=8.8)
    axes[1].set_xlim(0, xmax * 1.75)
    axes[1].set_xlabel("Số sinh viên bỏ sót (False Negative)")
    axes[1].set_title(f"Giải phẫu {int(mech_df['n_fn'].sum())} ca False Negative tại mốc Sau kỳ 1 (ngưỡng Vàng 0.36)", fontsize=10.8, fontweight="bold", pad=28)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.2, frameon=True)
    axes[1].grid(axis="x", linestyle=":", alpha=0.6)
    axes[1].grid(axis="y", visible=False)

    fig.suptitle("Phân tích lỗi False Negative trên tập Test (664 SV): Ai bị bỏ sót và vì sao?", fontsize=12.8, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=2.2)
    p = OUT_DIR / "05_error_analysis_fn_by_cluster.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_06_enrolled_noise(te: pd.DataFrame, enrolled_df: pd.DataFrame, frozen_sem1_th: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.6))

    # Left: Phân bố xác suất Dropout (sem1 binary) theo 3 lớp thực tế
    pal = {"Dropout": COLOR_POS, "Enrolled": COLOR_WARN, "Graduate": COLOR_NEG}
    for cls in P.CLASS_ORDER:
        sub = te.loc[te[P.TARGET_COL] == cls, "p_sem1"]
        sns.kdeplot(sub, ax=axes[0], color=pal[cls], fill=True, alpha=0.28, lw=2.0, label=f"{cls} (n={len(sub)}, med={sub.median():.2f})")
    axes[0].axvline(frozen_sem1_th["t_yellow"], color="#d97706", ls="--", lw=1.4, label=f"Ngưỡng Vàng ({frozen_sem1_th['t_yellow']:.2f})")
    axes[0].axvline(frozen_sem1_th["t_red"], color="#9b2226", ls=":", lw=1.6, label=f"Ngưỡng Đỏ ({frozen_sem1_th['t_red']:.2f})")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel("Xác suất Dropout dự đoán sau kỳ 1 (LogReg 2 lớp)")
    axes[0].set_ylabel("Mật độ phân bố")
    axes[0].set_title("Lớp Enrolled nằm kẹt ở vùng ranh giới giữa Dropout và Graduate", fontsize=10.6, fontweight="bold", pad=10)
    axes[0].legend(fontsize=8.2, loc="upper center")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # Right: Tỷ trọng Enrolled trong các ca lỗi (3-class FN & Binary FP)
    labels = [
        "3 lớp - Kỳ 1\n(Dropout bị sót)",
        "3 lớp - Kỳ 2\n(Dropout bị sót)",
        "2 lớp - Kỳ 1 (0.50)\n(Báo động nhầm FP)",
        "2 lớp - Kỳ 1 (Vàng)\n(Báo động nhầm FP)",
        "2 lớp - Kỳ 2 (0.50)\n(Báo động nhầm FP)",
    ]
    enr_pct = enrolled_df["pct_enrolled_in_errors"].to_numpy()
    grad_pct = 100.0 - enr_pct
    y = np.arange(len(labels))[::-1]
    axes[1].barh(y, enr_pct, color=COLOR_WARN, height=0.56, label="Nhầm với lớp Enrolled (%)")
    axes[1].barh(y, grad_pct, left=enr_pct, color=COLOR_NEG, height=0.56, label="Nhầm với lớp Graduate (%)")
    for yp, ep, gp, row in zip(y, enr_pct, grad_pct, enrolled_df.itertuples()):
        axes[1].text(ep / 2, yp, f"{ep:.1f}%\n({int(row.n_enrolled)})", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#22223b")
        if gp >= 15.0:
            axes[1].text(ep + gp / 2, yp, f"{gp:.1f}%\n({int(row.n_graduate)})", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels, fontsize=8.6)
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Tỷ trọng trong tổng số ca lỗi (%)")
    axes[1].set_title("Định lượng nhiễu của lớp Enrolled trong cả 3 lớp & 2 lớp (Test)", fontsize=10.6, fontweight="bold", pad=28)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.4, frameon=True)
    axes[1].grid(axis="x", linestyle=":", alpha=0.6)
    axes[1].grid(axis="y", visible=False)

    fig.suptitle("Phân tích sự nhiễu của lớp 'Enrolled' (đang học, kết quả chưa ngã ngũ) trên tập Test", fontsize=12.6, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=2.0)
    p = OUT_DIR / "06_enrolled_noise_analysis.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_07_sem1_onehot_categories(detail_df: pd.DataFrame) -> Path:
    """Vẽ Top hạng mục cụ thể (one-hot) làm tăng mạnh và giảm mạnh rủi ro Dropout ở mốc tối ưu Sem 1."""
    cat_only = detail_df[detail_df["feature_out"].str.startswith(tuple(f"{c}_" for c in P.NOMINAL_COLS)) & (detail_df["n_present_test"] >= 10)].copy()
    top_risk = cat_only.sort_values("mean_shap_when_present", ascending=False).head(8)
    top_safe = cat_only.sort_values("mean_shap_when_present", ascending=True).head(8)
    comb = pd.concat([top_risk, top_safe.iloc[::-1]], ignore_index=True).iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    y = np.arange(len(comb))
    vals = comb["mean_shap_when_present"].to_numpy()
    colors = [COLOR_POS if v >= 0 else COLOR_NEG for v in vals]
    ax.barh(y, vals, color=colors, alpha=0.90, height=0.68)
    ax.axvline(0.0, color="#22223b", lw=1.0)
    lim = max(float(np.max(np.abs(vals))) * 1.32, 0.3)
    for i, r in comb.iterrows():
        v = float(r["mean_shap_when_present"])
        ha = "left" if v >= 0 else "right"
        off = lim * 0.02 if v >= 0 else -lim * 0.02
        ax.text(v + off, i, f"{v:+.2f} (n={int(r['n_present_test'])})", va="center", ha=ha, fontsize=8.0, color="#22223b")

    ax.set_yticks(y)
    ax.set_yticklabels(comb["label_vi"], fontsize=8.6)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("SHAP trung bình khi sinh viên thuộc nhóm này (log-odds trên Test)")
    ax.set_title("Top nhóm danh mục tăng/giảm rủi ro Dropout mạnh nhất tại mốc Sau kỳ 1 (LogReg, n >= 10)", fontsize=11.4, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    p = OUT_DIR / "07_sem1_onehot_top_categories.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# 5. XUẤT BÁO CÁO TÓM TẮT XAI_FINDINGS.TXT & CHẠY PIPELINE
# ----------------------------------------------------------------------------
def write_xai_findings(
    shap_results: dict[str, dict],
    cmp_df: pd.DataFrame,
    err: dict,
    local_df: pd.DataFrame,
    playbook_df: pd.DataFrame,
    saved_charts: list[Path],
) -> Path:
    lines: list[str] = []
    lines.append("=" * 86)
    lines.append("0. KIỂM TRA TÍNH TOÀN VẸN SHAP & CẤU HÌNH XAI (NGƯỜI 5 - DUY)")
    lines.append("=" * 86)
    for sk in BINARY_STAGES:
        r = shap_results[sk]
        lines.append(
            f"- {sk:13s} ({r['model']:12s}, {r['scale_unit']:11s}): base_value={r['base_val']:+.4f}, "
            f"max_additivity_err={r['additivity_err']:.2e} (< 1e-3 OK)"
        )

    lines.append("\n" + "=" * 86)
    lines.append("1. SHAP TOÀN CỤC QUA 4 MỐC THỜI GIAN (TOP 8 MỖI MỐC TRÊN TEST)")
    lines.append("=" * 86)
    for sk in BINARY_STAGES:
        lines.append(f"\n--- {STAGE_TITLES[sk]} ---")
        cols = ["rank_shap", "feature", "feature_vi", "mean_abs_shap", "shap_share_pct", "spearman_val_vs_shap", "direction"]
        lines.append(shap_results[sk]["summary_df"][cols].head(8).round(4).to_string(index=False))

    lines.append("\n" + "=" * 86)
    lines.append("2. ĐỐI CHIẾU SHAP VS PERMUTATION IMPORTANCE (PR-AUC DROP) & TÁC ĐỘNG ĐA CỘNG TUYẾN")
    lines.append("=" * 86)
    for sk in ("enroll_full", "sem1", "sem2"):
        sub = cmp_df[cmp_df["stage_key"] == sk].sort_values("perm_test_pr_auc_mean", ascending=False).head(8)
        lines.append(f"\n--- {STAGE_TITLES[sk]} ---")
        lines.append(
            sub[["feature", "rank_shap", "shap_share_pct", "rank_perm_test", "perm_test_pr_auc_mean", "perm_val_pr_auc_mean"]]
            .round(4).to_string(index=False)
        )
    s2_cmp = cmp_df[cmp_df["stage_key"] == "sem2"].set_index("feature")
    collinear_watch = [c for c in ("cu2_approved", "approval_rate_2", "total_approved_12", "cu1_approved", "cu2_grade", "cu1_grade") if c in s2_cmp.index]
    lines.append("\n-> Lưu ý đa cộng tuyến ở mốc sem2 (theo cảnh báo EDA của Hưng):")
    lines.append(
        s2_cmp.loc[collinear_watch, ["rank_shap", "shap_share_pct", "rank_perm_test", "perm_test_pr_auc_mean"]]
        .round(4).to_string()
    )
    lines.append(
        "-> Giải thích: Do cu1/cu2_approved, approval_rate_2 và total_approved_12 tương quan rất mạnh (rho ~ 0.89-0.96), "
        "khi hoán vị TỪNG biến đơn lẻ ở Permutation Importance, các biến cộng tuyến còn lại gánh hộ thông tin nên PR-AUC drop của từng biến bị thu nhỏ; "
        "SHAP chia tỷ trọng hợp lý giữa nhóm biến học vụ nhưng cần diễn giải theo CỤM yếu tố (học vụ kỳ 2 / học vụ kỳ 1 / tài chính) thay vì tách rời."
    )

    lines.append("\n" + "=" * 86)
    lines.append("3. PHÂN TÍCH LỖI FALSE NEGATIVE (BỎ SÓT DROPOUT) TRÊN TẬP TEST")
    lines.append("=" * 86)
    lines.append("[3A. Recall & số ca FN theo 6 chân dung sinh viên (C0..C5)]:")
    s1_y = err["fn_by_cluster_df"][err["fn_by_cluster_df"]["setting"] == "sem1_yellow_0.36"]
    lines.append(s1_y[["cluster_id", "persona_name", "n_test", "n_dropout", "tp", "fn", "fp", "recall_dropout_pct", "precision_dropout_pct"]].to_string(index=False))

    lines.append("\n[3B. Giải phẫu cơ chế của các ca False Negative tại mốc Sau kỳ 1 (ngưỡng Vàng 0.36)]:")
    lines.append(err["mech_df"].to_string(index=False))
    lines.append("\n[3C. So sánh hồ sơ trung bình TP vs FN vs TN tại mốc Sau kỳ 1 (ngưỡng Vàng 0.36)]:")
    lines.append(err["grp_comp"].to_string())

    lines.append("\n" + "=" * 86)
    lines.append("4. PHÂN TÍCH SỰ NHIỄU CỦA LỚP 'ENROLLED' TRÊN TẬP TEST")
    lines.append("=" * 86)
    lines.append(err["enrolled_df"].to_string(index=False))
    pbc = err["proba_by_class"]
    lines.append("\nPhân bố xác suất Dropout (sem1 binary) theo nhãn thực tế 3 lớp:")
    for cls in P.CLASS_ORDER:
        lines.append(
            f"   * {cls:8s} (n={int(pbc.loc[cls, ('p_sem1', 'count')]):3d}): "
            f"p_sem1 mean={pbc.loc[cls, ('p_sem1', 'mean')]:.3f}, median={pbc.loc[cls, ('p_sem1', 'median')]:.3f} | "
            f"cu1_approved mean={pbc.loc[cls, ('cu1_approved', 'mean')]:.2f}, tuition_ok={pbc.loc[cls, ('tuition_up_to_date', 'mean')]*100:.1f}%"
        )

    lines.append("\n" + "=" * 86)
    lines.append("5. GIẢI THÍCH CỤC BỘ 4 CA CÁ NHÂN TIÊU BIỂU (TEST)")
    lines.append("=" * 86)
    lines.append(local_df[["case_id", "stage_explained", "student_id", "true_target", "cluster_id", "p_sem1", "p_sem2", "top3_risk_drivers", "top3_protective_drivers"]].to_string(index=False))

    lines.append("\n" + "=" * 86)
    lines.append("6. BẢNG XÂU CHUỖI: PHÂN CỤM + LUẬT KẾT HỢP + SHAP -> KHUYẾN NGHỊ CAN THIỆP")
    lines.append("=" * 86)
    lines.append(playbook_df[["cluster_id", "persona_name", "dropout_train", "test_recall_sem1_yellow_pct", "test_fn_sem1_yellow", "intervention_timing", "recommended_action"]].to_string(index=False))
    lines.append(f"\nBiểu đồ đã xuất ({len(saved_charts)} PNG): {[p.name for p in saved_charts]}")

    out_path = OUT_DIR / "xai_findings.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    for req in (MODEL_DIR / "model_manifest.json", CLUSTERS_PATH, PRED_TEST_PATH, PRED_VAL_PATH):
        if not req.exists():
            raise FileNotFoundError(f"Thiếu file đầu vào {req}. Hãy chạy đủ Phần 1..4 trước.")

    manifest = json.loads((MODEL_DIR / "model_manifest.json").read_text(encoding="utf-8"))
    bin_entries = {m["stage_key"]: m for m in manifest["models"] if m["target"] == "binary"}

    print("=" * 84)
    print("PHẦN 5 (DUY): XAI (SHAP & PERMUTATION IMPORTANCE) + PHÂN TÍCH LỖI + XÂU CHUỖI")
    print("=" * 84)

    # 1. Nạp 4 mô hình nhị phân & tính SHAP + Permutation Importance
    stage_data: dict[str, dict] = {}
    shap_results: dict[str, dict] = {}
    perm_frames: list[pd.DataFrame] = []

    for sk in BINARY_STAGES:
        print(f"[1/4] Đang tính SHAP & Permutation Importance cho mốc '{sk}' ({bin_entries[sk]['model']}) ...")
        data = load_stage_bundle_and_data(bin_entries[sk])
        s_res = compute_shap_for_binary_stage(data)
        p_df = compute_permutation_for_binary_stage(data, n_repeats=20)
        stage_data[sk] = data
        shap_results[sk] = s_res
        perm_frames.append(p_df)
        print(f"      -> OK (additivity_err={s_res['additivity_err']:.2e}, top1 SHAP={s_res['summary_df'].iloc[0]['feature']})")

    shap_global_df = pd.concat([shap_results[sk]["summary_df"] for sk in BINARY_STAGES], ignore_index=True)
    shap_global_df.to_csv(TAB_DIR / "shap_global_by_stage.csv", index=False, encoding="utf-8-sig")
    if shap_results["sem1"]["detail_df"] is not None:
        shap_results["sem1"]["detail_df"].to_csv(TAB_DIR / "shap_sem1_onehot_detail.csv", index=False, encoding="utf-8-sig")

    perm_all_df = pd.concat(perm_frames, ignore_index=True)
    perm_all_df.to_csv(TAB_DIR / "permutation_importance_by_stage.csv", index=False, encoding="utf-8-sig")

    cmp_df = shap_global_df.merge(
        perm_all_df[["stage_key", "feature", "perm_test_pr_auc_mean", "perm_test_pr_auc_std", "perm_val_pr_auc_mean", "rank_perm_test"]],
        on=["stage_key", "feature"],
        how="inner",
    )
    cmp_df.to_csv(TAB_DIR / "shap_vs_permutation_comparison.csv", index=False, encoding="utf-8-sig")

    # 2. Phân tích lỗi (False Negative + Nhiễu Enrolled)
    print("[2/4] Đang phân tích lỗi False Negative theo cụm/cơ chế & nhiễu lớp Enrolled ...")
    df_clean = P.load_clean()
    df_clusters = pd.read_csv(
        CLUSTERS_PATH,
        usecols=[P.ID_COL, "split", "cluster_id", "persona_name", "kmeans_cluster_id", "no_cu_record"],
    )
    pred_test = pd.read_csv(PRED_TEST_PATH)
    err = run_error_and_enrolled_analysis(df_clean, df_clusters, pred_test)

    err["fn_by_cluster_df"].to_csv(TAB_DIR / "error_analysis_fn_by_cluster.csv", index=False, encoding="utf-8-sig")
    err["mech_df"].to_csv(TAB_DIR / "error_analysis_fn_mechanisms.csv", index=False, encoding="utf-8-sig")
    err["grp_comp"].to_csv(TAB_DIR / "error_analysis_tp_fn_tn_profile.csv", encoding="utf-8-sig")
    err["enrolled_df"].to_csv(TAB_DIR / "enrolled_noise_analysis.csv", index=False, encoding="utf-8-sig")
    err["fn_cases_out"].to_csv(TAB_DIR / "fn_cases_sem1_test.csv", index=False, encoding="utf-8-sig")

    cases = select_local_cases(err["te"])
    playbook_df = build_triangulation_playbook(err["fn_by_cluster_df"])
    playbook_df.to_csv(TAB_DIR / "triangulation_playbook.csv", index=False, encoding="utf-8-sig")

    # 3. Xuất 7 biểu đồ PNG
    print("[3/4] Đang vẽ 7 biểu đồ SHAP & Phân tích lỗi ...")
    saved_charts = [
        plot_01_shap_global_4stages(shap_results),
        plot_02_shap_beeswarm_sem1_sem2(shap_results, stage_data),
        plot_03_shap_vs_permutation(cmp_df),
    ]
    p4, local_df = plot_04_local_shap_cases(cases, err["te"], shap_results, stage_data)
    local_df.to_csv(TAB_DIR / "local_cases_summary.csv", index=False, encoding="utf-8-sig")
    saved_charts.append(p4)
    saved_charts.append(plot_05_error_analysis_fn(err["fn_by_cluster_df"], err["mech_df"]))
    saved_charts.append(plot_06_enrolled_noise(err["te"], err["enrolled_df"], bin_entries["sem1"]["thresholds"]))
    saved_charts.append(plot_07_sem1_onehot_categories(shap_results["sem1"]["detail_df"]))

    # 4. Xuất báo cáo tổng hợp text
    print("[4/4] Đang xuất báo cáo xai_findings.txt ...")
    findings_path = write_xai_findings(shap_results, cmp_df, err, local_df, playbook_df, saved_charts)

    print(f"\n[OK] Đã xuất {len(saved_charts)} biểu đồ PNG tại {OUT_DIR}")
    print(f"[OK] Đã xuất 10 bảng CSV tại {TAB_DIR}")
    print(f"[OK] Đã xuất báo cáo tóm tắt: {findings_path}")
    print("[HOÀN THÀNH SCRIPT PHẦN 5 - XAI & PHÂN TÍCH LỖI]")


if __name__ == "__main__":
    main()
