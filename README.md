# Bài tập lớn môn Khai phá và phân tích dữ liệu

## Cấu trúc
```
data/raw/data.csv                 dữ liệu gốc UCI chính thức (4424 x 37: 36 thuộc tính + 1 target)
data/processed/
  clean_full.csv                  toàn bộ dữ liệu sạch (+ student_id, target_binary, 2 feature phát sinh tùy chọn)
  splits.csv                      student_id -> train/val/test (70/15/15, stratified theo 3 lớp, seed=42)
  stage_enroll|sem1|sem2/{train,val,test}.csv    3 bộ đặc trưng theo mốc thời gian
  feature_manifest.json           danh sách cột theo loại & theo mốc
  leakage_report.txt              kết quả kiểm tra rò rỉ / toàn vẹn
  single_feature_scan.csv         quét rò rỉ đơn biến
src/download_data.py              script tải dữ liệu gốc về data/raw/data.csv
src/preprocess.py                 MODULE DÙNG CHUNG (import ở mọi phần)
src/make_splits.py                tạo dữ liệu sạch + chia tập + kiểm tra
src/eda.py                        script EDA
reports/eda/                      hình 01..07, tables/*.csv, eda_findings.txt
```

## Chạy lại pipeline
```bash
pip install -r requirements.txt
python src/download_data.py       # tải bản UCI 37 cột về data/raw/data.csv (thêm --force để tải lại)
python src/make_splits.py         # tạo dữ liệu sạch + chia tập + kiểm tra rò rỉ
python src/eda.py                 # chạy EDA, xuất bảng, hình và eda_findings.txt
```

## Cách dùng cho từng người
```python
import sys; sys.path.insert(0, "src")
from preprocess import *
```
**Dũng (phân cụm)** - dùng `load_clean()`; biến số = `NUMERIC_COLS + ORDINAL_COLS`, biến danh mục = `NOMINAL_COLS + BINARY_COLS`.
Ghi `cluster_id` kèm `student_id` để người khác join.

**Huy (luật kết hợp)** - dùng `load_clean()` rồi tự binning; nên lấy `student_id` thuộc `train` để tìm luật, kiểm tra lại trên `val`.

**Hào (phân lớp)**
```python
Xtr, ytr = load_split("sem1", "train", target="binary")     # hoặc target="multi"
Xva, yva = load_split("sem1", "val",   target="binary")
pre = build_preprocessor("sem1", encoding="tree")           # 'onehot' cho model tuyến tính
# CV chỉ trên train: cv = get_cv(5); class_weight: class_weight_dict(ytr)
# SMOTE: dùng imblearn.pipeline.Pipeline([("pre", pre), ("smote", SMOTE(random_state=SEED)), ("clf", clf)])
#        để SMOTE chỉ chạy trong từng fold
```

**Duy (XAI)** - dùng cùng `build_preprocessor`/`load_split`; lấy tên feature sau xử lý bằng `pre.get_feature_names_out()`.

## QUY TẮC BẮT BUỘC (chống rò rỉ)
1. Val để chọn model/tham số; **Test chỉ chạy 1 lần cuối**. Không tính bất kỳ thống kê nào (scaler, encoder, SMOTE, binning, K-Prototypes) bằng val/test.
2. Mọi biến đổi phải nằm trong `Pipeline` và fit trên train/fold.
3. Không dùng `target`, `target_binary`, `student_id` làm feature (đã loại khỏi `load_split`).
4. Mốc thời gian: chỉ dùng đúng cột của mốc đó (`STAGE_FEATURES`).
5. Không xóa/ghi đè dòng dữ liệu -> `student_id` phải thống nhất giữa mọi người.
6. Mã nhãn 3 lớp: Dropout=0, Enrolled=1, Graduate=2; nhị phân: Dropout=1.
