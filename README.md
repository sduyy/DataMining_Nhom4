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
src/association_rules.py          script khai phá luật kết hợp FP-Growth / Apriori (toàn cục + 3 cụm rủi ro cao)
src/classification.py             script phân lớp cảnh báo sớm 5 bước (baseline, ablation, tuning, test, xuất model)
models/                           8 mô hình tốt nhất (.joblib) + model_manifest.json (Người 4 bàn giao)
reports/eda/                      hình 01..07, tables/*.csv, eda_findings.txt
reports/clustering/               hình 01..06, tables/*.csv, clustering_findings.txt
reports/association_rules/        hình 01..04, tables/*.csv, binning_spec.json, association_findings.txt
reports/classification/           hình 01..05, tables/*.csv, classification_findings.txt
```

## Chạy lại pipeline
```bash
pip install -r requirements.txt
python src/download_data.py       # tải bản UCI 37 cột về data/raw/data.csv (thêm --force để tải lại)
python src/make_splits.py         # tạo dữ liệu sạch + chia tập + kiểm tra rò rỉ
python src/eda.py                 # chạy EDA, xuất bảng, hình và eda_findings.txt
python src/clustering.py          # phân cụm K=6 (fit trên train), xuất student_clusters.csv & reports/clustering/
python src/association_rules.py   # luật kết hợp (fit binning & luật trên train, kiểm chứng val)
python src/classification.py      # phân lớp 5 bước (hỗ trợ --step 1..5|all), xuất models/ & reports/classification/
```

## Cách dùng cho từng người
```python
import sys; sys.path.insert(0, "src")
from preprocess import *
```
**Dũng (phân cụm - đã hoàn thiện)** - `src/clustering.py` dùng `load_clean()`; biến số = `NUMERIC_COLS + ORDINAL_COLS` (loại 3 biến vĩ mô), biến danh mục = `NOMINAL_COLS + BINARY_COLS` (loại 3 biến gần hằng số, thêm `no_cu_record`). Xuất `data/processed/student_clusters.csv` (`student_id`, `cluster_id`, `persona_name`, ...).

**Huy (luật kết hợp - đã hoàn thiện)** - `src/association_rules.py` join `load_clean()` với `student_clusters.csv` theo `student_id`, fit ngưỡng binning chỉ trên `train`, khai phá luật toàn cục (`full` & `early`), đối chứng FP-Growth vs Apriori, khai phá riêng 3 cụm rủi ro cao (`cluster_id` = 0, 1, 2) + giải mã nhóm rủi ro ẩn và kiểm chứng trên `val`.

**Hào (phân lớp - đã hoàn thiện)** - `src/classification.py` chạy 5 bước: đối chứng 5 mô hình (`LogReg`, `DecisionTree`, `RandomForest`, `XGBoost`, `LightGBM`), ablation mất cân bằng (`none`/`class_weight`/`smote_onehot`) & đặc trưng mới, tinh chỉnh 5-fold CV + ngưỡng 3 mức Đỏ/Vàng/Xanh trên `val`, đánh giá 1 lần trên `test` và đóng gói 8 model vào `models/`.

**Duy (XAI & Phân tích lỗi)**
```python
import sys; sys.path.insert(0, "src")
import joblib
import preprocess as P
from classification import add_domain_features

b = joblib.load("models/binary__sem1__LogReg.joblib")      # xem danh sách đầy đủ trong models/model_manifest.json
pipe = b["pipeline"]
X_te, y_te = P.load_split(b["stage"], "test", target=b["target"], strict=b["strict"])
if b["feature_set"] == "engineered":                        # bắt buộc cho binary__sem2__XGBoost.joblib (48 cột)
    X_te = add_domain_features(X_te, b["stage"])
X_te_enc = pipe.named_steps["pre"].transform(X_te)          # tên cột: b["feature_names_out"]
# SHAP: dùng LinearExplainer cho LogReg, TreeExplainer cho XGBoost / RandomForest / LightGBM.
# Error Analysis: dùng reports/classification/tables/step4_predictions_{val,test}.csv ghép với student_clusters.csv.
```

## QUY TẮC BẮT BUỘC (chống rò rỉ)
1. Val để chọn model/tham số; **Test chỉ chạy 1 lần cuối**. Không tính bất kỳ thống kê nào (scaler, encoder, SMOTE, binning, K-Prototypes) bằng val/test.
2. Mọi biến đổi phải nằm trong `Pipeline` và fit trên train/fold.
3. Không dùng `target`, `target_binary`, `student_id` làm feature (đã loại khỏi `load_split`).
4. Mốc thời gian: chỉ dùng đúng cột của mốc đó (`STAGE_FEATURES`).
5. Không xóa/ghi đè dòng dữ liệu -> `student_id` phải thống nhất giữa mọi người.
6. Mã nhãn 3 lớp: Dropout=0, Enrolled=1, Graduate=2; nhị phân: Dropout=1.
