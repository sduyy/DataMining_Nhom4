"""Module tiền xử lý dùng chung: chuẩn hóa tên cột, phân loại biến, chia tập cố định và preprocessor chống rò rỉ."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "data.csv"
PROC_DIR = ROOT / "data" / "processed"

SEED = 42
TEST_SIZE, VAL_SIZE = 0.15, 0.15
STAGES = ("enroll", "sem1", "sem2")
TARGET_COL = "target"
TARGET_BIN = "target_binary"
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASS_ORDER)}
ID_COL = "student_id"

# Đổi tên theo vị trí để tránh lỗi chính tả ('Nacionality') hoặc tab thừa trong header gốc UCI.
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

NOMINAL_COLS = [
    "marital_status", "application_mode", "course", "previous_qualification", "nationality",
    "mother_qualification", "father_qualification", "mother_occupation", "father_occupation",
]
BINARY_COLS = [
    "attendance", "displaced", "special_needs", "debtor", "tuition_up_to_date",
    "gender", "scholarship_holder", "international",
]
ORDINAL_COLS = ["application_order"]
NUMERIC_SEM1 = ["cu1_credited", "cu1_enrolled", "cu1_evaluations", "cu1_approved", "cu1_grade", "cu1_without_eval"]
NUMERIC_SEM2 = [c.replace("cu1", "cu2") for c in NUMERIC_SEM1]
NUMERIC_ENROLL = [
    "previous_qualification_grade", "admission_grade",
    "age_at_enrollment", "unemployment_rate", "inflation_rate", "gdp",
]
NUMERIC_COLS = NUMERIC_ENROLL + NUMERIC_SEM1 + NUMERIC_SEM2
ENGINEERED_COLS = ["approval_rate_1", "approval_rate_2"]

ENROLL_FEATURES = NOMINAL_COLS + BINARY_COLS + ORDINAL_COLS + NUMERIC_ENROLL
SEM1_FEATURES = ENROLL_FEATURES + NUMERIC_SEM1
SEM2_FEATURES = SEM1_FEATURES + NUMERIC_SEM2
STAGE_FEATURES = {"enroll": ENROLL_FEATURES, "sem1": SEM1_FEATURES, "sem2": SEM2_FEATURES}

# Hai biến tài chính thay đổi theo thời gian -> cung cấp thêm phiên bản 'strict' để đối chứng ở mốc nhập học.
AMBIGUOUS_AT_ENROLL = ["debtor", "tuition_up_to_date"]
STAGE_FEATURES_STRICT = {
    stage: [c for c in feats if c not in AMBIGUOUS_AT_ENROLL]
    for stage, feats in STAGE_FEATURES.items()
}

COURSE_ORIGINAL_CODE = [
    33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147,
    9238, 9254, 9500, 9556, 9670, 9773, 9853, 9991,
]
_COURSE_NAMES = [
    "Biofuel Production Tech", "Animation & Multimedia Design", "Social Service (evening)", "Agronomy",
    "Communication Design", "Veterinary Nursing", "Informatics Engineering", "Equinculture", "Management",
    "Social Service", "Tourism", "Nursing", "Oral Hygiene", "Advertising & Marketing Mgmt",
    "Journalism & Communication", "Basic Education", "Management (evening)",
]
COURSE_LABELS = {i + 1: name for i, name in enumerate(_COURSE_NAMES)}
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
QUALIFICATION_LABELS = {
    1: "THPT (lớp 12)",
    2: "Cử nhân (ĐH)",
    3: "Đại học (Degree)",
    4: "Thạc sĩ",
    5: "Tiến sĩ",
    6: "Đã học ĐH (chưa TN)",
    9: "Chưa xong lớp 12",
    10: "Chưa xong lớp 11",
    11: "Lớp 7 (hệ cũ)",
    12: "Khác - lớp 11",
    13: "Bổ túc THPT năm 2",
    14: "Lớp 10",
    15: "Chưa xong lớp 10",
    18: "Thương mại phổ thông",
    19: "THCS bậc 3 (lớp 9-11)",
    20: "Bổ túc THPT",
    22: "Kỹ thuật - nghề",
    25: "Bổ túc THPT (chưa xong)",
    26: "Lớp 7",
    27: "THPT bậc 2",
    29: "Chưa xong lớp 9",
    30: "Lớp 8",
    31: "Quản trị & Thương mại",
    33: "Kế toán & Quản trị",
    34: "Không rõ (Unknown)",
    35: "Chưa biết đọc/viết",
    36: "Biết đọc (dưới lớp 4)",
    37: "Tiểu học bậc 1 (lớp 4-5)",
    38: "THCS bậc 2 (lớp 6-8)",
    39: "Chuyên ngành công nghệ",
    40: "Đại học (chu kỳ 1)",
    41: "Chuyên sâu sau ĐH",
    42: "Kỹ thuật viên cao cấp",
    43: "Thạc sĩ (chu kỳ 2)",
    44: "Tiến sĩ (chu kỳ 3)",
}
OCCUPATION_LABELS = {
    0: "Đang đi học (Student)",
    1: "Quản lý / Lãnh đạo",
    2: "Chuyên gia khoa học",
    3: "Kỹ thuật viên trung cấp",
    4: "NV hành chính",
    5: "Dịch vụ & bán hàng",
    6: "Nông - lâm - ngư nghiệp",
    7: "Công nhân kỹ thuật",
    8: "Vận hành máy & lắp ráp",
    9: "Lao động phổ thông",
    10: "Lực lượng vũ trang",
    90: "Tình huống khác",
    99: "Để trống (Blank)",
    101: "Sĩ quan quân đội",
    102: "Hạ sĩ quan quân đội",
    103: "Quân nhân khác",
    112: "Giám đốc hành chính/TM",
    114: "Giám đốc KS/nhà hàng",
    121: "Chuyên gia KHTN/kỹ thuật",
    122: "Chuyên gia y tế",
    123: "Giáo viên",
    124: "Chuyên gia tài chính/KT",
    125: "Chuyên gia CNTT",
    131: "KTV khoa học & kỹ thuật",
    132: "KTV y tế trung cấp",
    134: "KTV pháp lý/XH/văn hóa",
    135: "KTV CNTT & truyền thông",
    141: "NV văn phòng / thư ký",
    143: "NV kế toán / tài chính",
    144: "NV hỗ trợ hành chính",
    151: "NV dịch vụ cá nhân",
    152: "Nhân viên bán hàng",
    153: "NV chăm sóc cá nhân",
    154: "NV bảo vệ & an ninh",
    161: "Nông dân sản xuất hàng hóa",
    163: "Nông/ngư dân tự cấp",
    171: "Thợ xây dựng lành nghề",
    172: "Thợ luyện kim / cơ khí",
    173: "Thợ in / thủ công mỹ nghệ",
    174: "Thợ điện & điện tử",
    175: "Thợ thực phẩm / mộc / may",
    181: "Vận hành máy cố định",
    182: "Công nhân lắp ráp",
    183: "Lái xe & thiết bị di động",
    191: "Nhân viên vệ sinh",
    192: "LĐ phổ thông nông nghiệp",
    193: "LĐ phổ thông xây dựng/SX",
    194: "Phụ bếp / chuẩn bị món",
    195: "Bán hàng rong / dịch vụ",
}
NOMINAL_LABEL_MAPS = {
    "course": COURSE_LABELS,
    "application_mode": APPLICATION_MODE_LABELS,
    "marital_status": MARITAL_LABELS,
    "previous_qualification": QUALIFICATION_LABELS,
    "mother_qualification": QUALIFICATION_LABELS,
    "father_qualification": QUALIFICATION_LABELS,
    "mother_occupation": OCCUPATION_LABELS,
    "father_occupation": OCCUPATION_LABELS,
}


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Đọc dữ liệu gốc UCI (tự nhận dạng dấu phân tách và bỏ BOM)."""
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
    """Làm sạch kiểu dữ liệu, giữ nguyên 4.424 dòng và gắn student_id truy vết."""
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()
    assert set(df[TARGET_COL]) == set(CLASS_ORDER), "Nhãn target lạ."

    # Thống nhất mã ngành gốc UCI (33..9991) về 1..17.
    if set(df["course"].unique()) <= set(COURSE_ORIGINAL_CODE):
        df["course"] = df["course"].map({c: i + 1 for i, c in enumerate(COURSE_ORIGINAL_CODE)})

    for c in NOMINAL_COLS + BINARY_COLS + ORDINAL_COLS:
        df[c] = df[c].astype(int)
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="raise")

    for s in (1, 2):
        enr = df[f"cu{s}_enrolled"].replace(0, np.nan)
        df[f"approval_rate_{s}"] = (df[f"cu{s}_approved"] / enr).fillna(0.0).clip(0, 1.5)

    df[TARGET_BIN] = (df[TARGET_COL] == "Dropout").astype(int)
    df.insert(0, ID_COL, np.arange(len(df)))
    return df


def load_clean() -> pd.DataFrame:
    """Trả về toàn bộ bảng dữ liệu sạch (ưu tiên đọc từ data/processed/clean_full.csv)."""
    path = PROC_DIR / "clean_full.csv"
    return pd.read_csv(path) if path.exists() else clean(load_raw())


def make_split_table(df: pd.DataFrame) -> pd.DataFrame:
    """Chia stratified 70/15/15 cố định theo target 3 lớp (seed=42)."""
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


def load_split(
    stage: str,
    split: str,
    target: str = "binary",
    strict: bool = False,
    engineered: bool = False,
    with_id: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Đọc tập (X, y) cố định theo mốc thời gian và dạng bài toán ('binary' hoặc 'multi')."""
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


def build_preprocessor(
    stage: str,
    encoding: str = "onehot",
    strict: bool = False,
    engineered: bool = False,
    min_freq: float = 0.01,
) -> ColumnTransformer:
    """Tạo ColumnTransformer ('onehot' + StandardScaler hoặc 'tree' với OrdinalEncoder) chỉ fit trên train."""
    cols = stage_columns(stage, strict, engineered)
    nom = [c for c in NOMINAL_COLS if c in cols]
    binr = [c for c in BINARY_COLS if c in cols]
    ordi = [c for c in ORDINAL_COLS if c in cols]
    num = [c for c in NUMERIC_COLS + ENGINEERED_COLS if c in cols]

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


def get_cv(n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def class_weight_dict(y) -> dict:
    y = pd.Series(y)
    n, k = len(y), y.nunique()
    return {c: n / (k * cnt) for c, cnt in y.value_counts().items()}


def feature_manifest() -> dict:
    return {
        "nominal": NOMINAL_COLS,
        "binary": BINARY_COLS,
        "ordinal": ORDINAL_COLS,
        "numeric": NUMERIC_COLS,
        "engineered_optional": ENGINEERED_COLS,
        "stage_features": STAGE_FEATURES,
        "stage_features_strict": STAGE_FEATURES_STRICT,
        "ambiguous_at_enroll": AMBIGUOUS_AT_ENROLL,
        "target_multiclass_encoding": CLASS_TO_INT,
        "seed": SEED,
        "split_ratio": {"train": 1 - TEST_SIZE - VAL_SIZE, "val": VAL_SIZE, "test": TEST_SIZE},
    }
