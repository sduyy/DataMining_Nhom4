"""
preprocess.py - MODULE TIỀN XỬ LÝ DÙNG CHUNG CHO CẢ NHÓM
=========================================================================
Mỗi thành viên CHỈ import từ file này để đảm bảo:
  * Cùng tên cột, cùng phân loại biến số / biến danh mục.
  * Cùng tập Train/Val/Test cố định (stratified, seed=42).
  * Cùng 3 mốc thời gian (enroll / sem1 / sem2).
  * Không rò rỉ dữ liệu (scaler/encoder chỉ fit trên TRAIN).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# ----------------------------------------------------------------------------
# 0. ĐƯỜNG DẪN & HẰNG SỐ
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "data.csv"
PROC_DIR = ROOT / "data" / "processed"
SEED = 42
TEST_SIZE, VAL_SIZE = 0.15, 0.15          # => train 70 / val 15 / test 15
STAGES = ("enroll", "sem1", "sem2")
TARGET_COL = "target"                      # 3 lớp: Dropout / Enrolled / Graduate
TARGET_BIN = "target_binary"               # 1 = Dropout, 0 = còn lại
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASS_ORDER)}   # Dropout=0, Enrolled=1, Graduate=2
ID_COL = "student_id"

# ----------------------------------------------------------------------------
# 1. ĐỔI TÊN CỘT (theo VỊ TRÍ -> bền vững với lỗi chính tả 'Nacionality', ký tự thừa)
# ----------------------------------------------------------------------------
CLEAN_NAMES = [
    "marital_status", "application_mode", "application_order", "course", "attendance",
    "previous_qualification", "previous_qualification_grade", "nationality",
    "mother_qualification", "father_qualification", "mother_occupation", "father_occupation",
    "admission_grade", "displaced", "special_needs", "debtor",
    "tuition_up_to_date", "gender", "scholarship_holder", "age_at_enrollment", "international",
    "cu1_credited", "cu1_enrolled", "cu1_evaluations", "cu1_approved", "cu1_grade", "cu1_without_eval",
    "cu2_credited", "cu2_enrolled", "cu2_evaluations", "cu2_approved", "cu2_grade", "cu2_without_eval",
    "unemployment_rate", "inflation_rate", "gdp", "target",
]
# cu1 = Curricular units 1st sem, cu2 = 2nd sem

# ----------------------------------------------------------------------------
# 2. PHÂN LOẠI BIẾN (điểm mấu chốt của đề tài: mã danh mục != giá trị liên tục)
# ----------------------------------------------------------------------------
# Danh mục DANH NGHĨA (nominal) - mã số chỉ là nhãn, KHÔNG có thứ tự/khoảng cách.
NOMINAL_COLS = [
    "marital_status", "application_mode", "course", "previous_qualification", "nationality",
    "mother_qualification", "father_qualification", "mother_occupation", "father_occupation",
]
# Nhị phân 0/1 (đã là mã hóa hợp lệ, giữ nguyên).
BINARY_COLS = [
    "attendance", "displaced", "special_needs", "debtor", "tuition_up_to_date",
    "gender", "scholarship_holder", "international",
]
# Thứ tự ưu tiên nguyện vọng (số nhỏ = ưu tiên cao; 0..9, thực tế chủ yếu 1..6) -> coi là số.
ORDINAL_COLS = ["application_order"]
# Biến số liên tục / đếm.
NUMERIC_SEM1 = ["cu1_credited", "cu1_enrolled", "cu1_evaluations", "cu1_approved", "cu1_grade", "cu1_without_eval"]
NUMERIC_SEM2 = [c.replace("cu1", "cu2") for c in NUMERIC_SEM1]
NUMERIC_ENROLL = [
    "previous_qualification_grade", "admission_grade",
    "age_at_enrollment", "unemployment_rate", "inflation_rate", "gdp",
]
NUMERIC_COLS = NUMERIC_ENROLL + NUMERIC_SEM1 + NUMERIC_SEM2
# Đặc trưng phát sinh (TÙY CHỌN, không nằm trong bộ mặc định).
ENGINEERED_COLS = ["approval_rate_1", "approval_rate_2"]

# ----------------------------------------------------------------------------
# 3. 3 MỐC THỜI GIAN (features được phép dùng ở từng mốc)
# ----------------------------------------------------------------------------
ENROLL_FEATURES = NOMINAL_COLS + BINARY_COLS + ORDINAL_COLS + NUMERIC_ENROLL
SEM1_FEATURES = ENROLL_FEATURES + NUMERIC_SEM1
SEM2_FEATURES = SEM1_FEATURES + NUMERIC_SEM2
STAGE_FEATURES = {"enroll": ENROLL_FEATURES, "sem1": SEM1_FEATURES, "sem2": SEM2_FEATURES}

# Biến "mơ hồ về thời điểm" -> có nguy cơ rò rỉ khi dùng ở mốc NHẬP HỌC.
# debtor / tuition_up_to_date là trạng thái tài chính THAY ĐỔI THEO THỜI GIAN (có thể được ghi nhận
# sau khi sinh viên đã bỏ học). Cung cấp phiên bản 'strict' (bỏ 2 cột này) để đối chứng.
AMBIGUOUS_AT_ENROLL = ["debtor", "tuition_up_to_date"]
STAGE_FEATURES_STRICT = {
    "enroll": [c for c in ENROLL_FEATURES if c not in AMBIGUOUS_AT_ENROLL],
    "sem1": [c for c in SEM1_FEATURES if c not in AMBIGUOUS_AT_ENROLL],
    "sem2": [c for c in SEM2_FEATURES if c not in AMBIGUOUS_AT_ENROLL],
}

# ----------------------------------------------------------------------------
# 4. NHÃN HIỂN THỊ (để diễn giải chân dung / biểu đồ)
# ----------------------------------------------------------------------------
# Bản dữ liệu này mã hóa 'course' thành 1..17 theo THỨ TỰ TĂNG DẦN của mã gốc UCI (33, 171, 8014, ..., 9991).
# Đã đối chiếu: mã 3 và 17 là 2 ngành học buổi tối (attendance=0), có 12 SV (Biofuel) và 766 SV (Nursing) khớp UCI.
COURSE_ORIGINAL_CODE = [33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238, 9254, 9500, 9556, 9670, 9773, 9853, 9991]
_COURSE_NAMES = ["Biofuel Production Tech", "Animation & Multimedia Design", "Social Service (evening)", "Agronomy",
                 "Communication Design", "Veterinary Nursing", "Informatics Engineering", "Equinculture", "Management",
                 "Social Service", "Tourism", "Nursing", "Oral Hygiene", "Advertising & Marketing Mgmt",
                 "Journalism & Communication", "Basic Education", "Management (evening)"]
COURSE_LABELS = {i + 1: n for i, n in enumerate(_COURSE_NAMES)}
MARITAL_LABELS = {1: "single", 2: "married", 3: "widower", 4: "divorced", 5: "facto union", 6: "legally separated"}
GENDER_LABELS = {0: "female", 1: "male"}
APPLICATION_MODE_LABELS = {
    1: "1st phase - general contingent",
    2: "Ordinance No. 612/93",
    5: "1st phase - special contingent (Azores Island)",
    7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99",
    15: "International student (bachelor)",
    16: "1st phase - special contingent (Madeira Island)",
    17: "2nd phase - general contingent",
    18: "3rd phase - general contingent",
    26: "Ordinance No. 533-A/99, item b2 (Different Plan)",
    27: "Ordinance No. 533-A/99, item b3 (Other Institution)",
    39: "Over 23 years old",
    42: "Transfer",
    43: "Change of course",
    44: "Technological specialization diploma holders",
    51: "Change of institution/course",
    53: "Short cycle diploma holders",
    57: "Change of institution/course (International)",
}


# ----------------------------------------------------------------------------
# 5. ĐỌC & LÀM SẠCH DỮ LIỆU
# ----------------------------------------------------------------------------
def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Đọc file gốc (tự động nhận dạng dấu ',' hoặc ';', bỏ BOM). Cần chạy src/download_data.py trước."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có dữ liệu gốc tại {path}. Hãy chạy trước: python src/download_data.py"
        )
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    if df.shape[1] != len(CLEAN_NAMES):
        raise ValueError(f"Kỳ vọng {len(CLEAN_NAMES)} cột, nhận {df.shape[1]}.")
    df.columns = CLEAN_NAMES
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch nhẹ, KHÔNG xóa dòng nào (mất dòng sẽ làm lệch chia tập giữa các thành viên)."""
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()
    assert set(df[TARGET_COL]) == set(CLASS_ORDER), "Nhãn target lạ."
    # Chuẩn hóa mã ngành: bản UCI gốc dùng 33..9991, bản sao dùng 1..17 (cùng thứ tự) -> thống nhất về 1..17.
    if set(df["course"].unique()) <= set(COURSE_ORIGINAL_CODE):
        df["course"] = df["course"].map({c: i + 1 for i, c in enumerate(COURSE_ORIGINAL_CODE)})
    # Kiểu dữ liệu.
    for c in NOMINAL_COLS + BINARY_COLS + ORDINAL_COLS:
        df[c] = df[c].astype(int)
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="raise")
    # Đặc trưng phát sinh tùy chọn (chia cho 0 -> 0: sinh viên không đăng ký môn nào).
    for s in (1, 2):
        enr = df[f"cu{s}_enrolled"].replace(0, np.nan)
        df[f"approval_rate_{s}"] = (df[f"cu{s}_approved"] / enr).fillna(0.0).clip(0, 1.5)
    df[TARGET_BIN] = (df[TARGET_COL] == "Dropout").astype(int)
    df.insert(0, ID_COL, np.arange(len(df)))   # id = vị trí dòng trong file gốc -> truy vết được
    return df


def load_clean() -> pd.DataFrame:
    """Toàn bộ dữ liệu sạch (có student_id). Dùng cho EDA / phân cụm."""
    p = PROC_DIR / "clean_full.csv"
    return pd.read_csv(p) if p.exists() else clean(load_raw())


# ----------------------------------------------------------------------------
# 6. CHIA TẬP CỐ ĐỊNH
# ----------------------------------------------------------------------------
def make_split_table(df: pd.DataFrame) -> pd.DataFrame:
    """Chia stratified 70/15/15 theo target 3 lớp. Tất định (seed=42)."""
    ids = df[ID_COL].values
    y = df[TARGET_COL].values
    tr_val_ids, test_ids = train_test_split(ids, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    y_trval = df.set_index(ID_COL).loc[tr_val_ids, TARGET_COL].values
    rel_val = VAL_SIZE / (1 - TEST_SIZE)
    train_ids, val_ids = train_test_split(tr_val_ids, test_size=rel_val, stratify=y_trval, random_state=SEED)
    split = pd.Series("train", index=ids)
    split.loc[val_ids] = "val"
    split.loc[test_ids] = "test"
    return pd.DataFrame({ID_COL: ids, "split": split.values})


def stage_columns(stage: str, strict: bool = False, engineered: bool = False) -> list[str]:
    feats = list((STAGE_FEATURES_STRICT if strict else STAGE_FEATURES)[stage])
    if engineered:
        if stage in ("sem1", "sem2"):
            feats.append("approval_rate_1")
        if stage == "sem2":
            feats.append("approval_rate_2")
    return feats


def load_split(stage: str, split: str, target: str = "binary", strict: bool = False,
               engineered: bool = False, with_id: bool = False):
    """
    Trả về (X, y) của một tập cố định.
      stage  : 'enroll' | 'sem1' | 'sem2'
      split  : 'train' | 'val' | 'test'
      target : 'binary' (Dropout=1) | 'multi' (Dropout=0, Enrolled=1, Graduate=2)
      strict : True => bỏ debtor, tuition_up_to_date (phòng rò rỉ ở mốc nhập học)
    """
    assert stage in STAGES and split in ("train", "val", "test") and target in ("binary", "multi")
    path = PROC_DIR / f"stage_{stage}" / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có tập đã chia tại {path}. Hãy chạy trước: python src/make_splits.py"
        )
    df = pd.read_csv(path)
    cols = stage_columns(stage, strict, engineered)
    X = df[cols].copy()
    y = df[TARGET_BIN] if target == "binary" else df[TARGET_COL].map(CLASS_TO_INT)
    if with_id:
        X.insert(0, ID_COL, df[ID_COL].values)
    return X, y.rename("y")


# ----------------------------------------------------------------------------
# 7. PREPROCESSOR (fit CHỈ trên train -> không rò rỉ)
# ----------------------------------------------------------------------------
def build_preprocessor(stage: str, encoding: str = "onehot", strict: bool = False,
                       engineered: bool = False, min_freq: float = 0.01) -> ColumnTransformer:
    """
    encoding:
      'onehot' : nominal -> One-Hot (hiếm <1% gộp vào 'infrequent'); số -> StandardScaler.
                 Dùng cho Logistic/SVM/KNN/MLP; cũng dùng được cho RF/XGB.
      'tree'   : nominal -> OrdinalEncoder (mã 0..k-1, loại lạ -> -1); không scale.
                 Dùng cho Decision Tree / RF / XGBoost / LightGBM, nhanh và không nổ chiều.
    Luôn dùng trong Pipeline và CHỈ .fit() trên train (hoặc trong CV fold) để tránh data leakage.
    """
    cols = stage_columns(stage, strict, engineered)
    nom = [c for c in NOMINAL_COLS if c in cols]
    binr = [c for c in BINARY_COLS if c in cols]
    ordi = [c for c in ORDINAL_COLS if c in cols]
    num = [c for c in NUMERIC_COLS + ENGINEERED_COLS if c in cols]
    if encoding == "onehot":
        t = [("nom", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq,
                                   sparse_output=False), nom),
             ("num", StandardScaler(), num + ordi),
             ("bin", "passthrough", binr)]
    elif encoding == "tree":
        t = [("nom", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), nom),
             ("num", "passthrough", num + ordi),
             ("bin", "passthrough", binr)]
    else:
        raise ValueError("encoding phải là 'onehot' hoặc 'tree'.")
    ct = ColumnTransformer(t, remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


def get_cv(n_splits: int = 5) -> StratifiedKFold:
    """CV cố định seed cho mọi người. Chỉ cắt trên TRAIN. Val dùng chọn model, Test chỉ mở 1 lần cuối."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def class_weight_dict(y) -> dict:
    """class_weight 'balanced' tính từ y_train (cho sklearn). Với XGBoost: dùng sample_weight."""
    y = pd.Series(y)
    n, k = len(y), y.nunique()
    return {c: n / (k * cnt) for c, cnt in y.value_counts().items()}


def feature_manifest() -> dict:
    return {
        "nominal": NOMINAL_COLS, "binary": BINARY_COLS, "ordinal": ORDINAL_COLS,
        "numeric": NUMERIC_COLS, "engineered_optional": ENGINEERED_COLS,
        "stage_features": STAGE_FEATURES, "stage_features_strict": STAGE_FEATURES_STRICT,
        "ambiguous_at_enroll": AMBIGUOUS_AT_ENROLL,
        "target_multiclass_encoding": CLASS_TO_INT, "seed": SEED,
        "split_ratio": {"train": 1 - TEST_SIZE - VAL_SIZE, "val": VAL_SIZE, "test": TEST_SIZE},
    }
