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
  student_clusters.csv            nhãn cụm K-Prototypes (K=6) & chân dung sinh viên (Người 2 bàn giao)
src/download_data.py              script tải dữ liệu gốc về data/raw/data.csv
src/preprocess.py                 MODULE DÙNG CHUNG (import ở mọi phần)
src/make_splits.py                tạo dữ liệu sạch + chia tập + kiểm tra
src/eda.py                        script EDA
src/clustering.py                 script phân cụm K-Prototypes + đối chứng K-Means / Hierarchical-Gower
reports/eda/                      hình 01..07, tables/*.csv, eda_findings.txt
reports/clustering/               hình 01..06, tables/*.csv, clustering_findings.txt
```

## Chạy lại pipeline
```bash
pip install -r requirements.txt
python src/download_data.py       # tải bản UCI 37 cột về data/raw/data.csv (thêm --force để tải lại)
python src/make_splits.py         # tạo dữ liệu sạch + chia tập + kiểm tra rò rỉ
python src/eda.py                 # chạy EDA, xuất bảng, hình và eda_findings.txt
python src/clustering.py          # phân cụm K=6 (fit trên train), xuất student_clusters.csv & reports/clustering/
```

## Cách dùng cho từng người
```python
import sys; sys.path.insert(0, "src")
from preprocess import *
```
**Dũng (phân cụm - đã hoàn thiện)** - `src/clustering.py` dùng `load_clean()`; biến số = `NUMERIC_COLS + ORDINAL_COLS` (loại 3 biến vĩ mô), biến danh mục = `NOMINAL_COLS + BINARY_COLS` (loại 3 biến gần hằng số, thêm `no_cu_record`). Xuất `data/processed/student_clusters.csv` (`student_id`, `cluster_id`, `persona_name`, ...).

**Huy (luật kết hợp)** - dùng `load_clean()` join với `data/processed/student_clusters.csv` theo `student_id` (chỉ chọn các cột `["student_id", "split", "cluster_id", "persona_name", "no_cu_record"]` để tránh trùng `target`/`target_binary`); tự binning trên `train`, tìm luật toàn cục và chạy riêng trên 3 cụm rủi ro cao (`cluster_id` = 0, 1, 2), kiểm chứng lại trên `val`.

**Hào (phân lớp)**
```python
Xtr, ytr = load_split("sem1", "train", target="binary")     # hoặc target="multi"
Xva, yva = load_split("sem1", "val",   target="binary")
pre = build_preprocessor("sem1", encoding="tree")           # 'onehot' cho model tuyến tính
# CV chỉ trên train: cv = get_cv(5); class_weight: class_weight_dict(ytr)
# SMOTE: dùng imblearn.pipeline.Pipeline([("pre", pre), ("smote", SMOTE(random_state=SEED)), ("clf", clf)])
#        để SMOTE chỉ chạy trong từng fold
# Lưu ý: KHÔNG dùng `cluster_id` làm feature (vì cụm dùng đặc trưng `sem2` và fit trên toàn train)
```

**Duy (XAI)** - dùng cùng `build_preprocessor`/`load_split`; lấy tên feature sau xử lý bằng `pre.get_feature_names_out()`.

## QUY TẮC BẮT BUỘC (chống rò rỉ)
1. Val để chọn model/tham số; **Test chỉ chạy 1 lần cuối**. Không tính bất kỳ thống kê nào (scaler, encoder, SMOTE, binning, K-Prototypes) bằng val/test.
2. Mọi biến đổi phải nằm trong `Pipeline` và fit trên train/fold.
3. Không dùng `target`, `target_binary`, `student_id` làm feature (đã loại khỏi `load_split`).
4. Mốc thời gian: chỉ dùng đúng cột của mốc đó (`STAGE_FEATURES`).
5. Không xóa/ghi đè dòng dữ liệu -> `student_id` phải thống nhất giữa mọi người.
6. Mã nhãn 3 lớp: Dropout=0, Enrolled=1, Graduate=2; nhị phân: Dropout=1.
