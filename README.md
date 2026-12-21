# Bài tập lớn môn Khai phá và Phân tích dữ liệu — Nhóm 4

**Đề tài:** Khai phá dữ liệu, phân nhóm chân dung và dự đoán sớm nguy cơ sinh viên bỏ học  
**Dữ liệu:** *Predict Students' Dropout and Academic Success* (UCI Machine Learning Repository — 4.424 sinh viên, 36 thuộc tính hỗn hợp, 3 lớp mục tiêu: `Dropout`, `Enrolled`, `Graduate`).

## Thành viên & Phân công công việc

| Thành viên | Phần phụ trách | Nhiệm vụ chính | Script chính |
|---|---|---|---|
| **Hưng** | Phần 1: EDA, Tiền xử lý & Quản lý pipeline | Khảo sát dữ liệu, phân loại biến số/danh mục, chia tập Train/Val/Test cố định (`70/15/15`, `seed=42`), tách 3 mốc thời gian, kiểm soát data leakage | `src/download_data.py`, `src/preprocess.py`, `src/make_splits.py`, `src/eda.py` |
| **Dũng** | Phần 2: Phân cụm & Chân dung sinh viên | Chuẩn hóa biến số, triển khai K-Prototypes ($K=6$) đối chứng K-Means & Hierarchical-Gower, xây dựng chân dung 6 nhóm sinh viên và xuất nhãn cụm | `src/clustering.py` |
| **Huy** | Phần 3: Khai phá luật kết hợp | Rời rạc hóa biến liên tục (fit trên train), chạy FP-Growth / Apriori (Class Association Rules -> `Dropout`) toàn cục và riêng cho 3 cụm rủi ro cao, kiểm chứng trên val | `src/association_rules.py` |
| **Hào** | Phần 4: Phân lớp & Cảnh báo sớm | Huấn luyện & tối ưu tham số (5-fold CV) qua 3 mốc thời gian, so sánh 2 lớp vs 3 lớp, thử nghiệm xử lý mất cân bằng & ngưỡng cảnh báo 3 mức Đỏ/Vàng/Xanh, lưu 8 model tốt nhất | `src/classification.py` |
| **Duy** | Phần 5: Giải thích mô hình (XAI), Phân tích lỗi & Tổng hợp | Chạy SHAP & Permutation Importance qua các mốc thời gian (toàn cục & cá nhân), phân tích lỗi False Negative & nhiễu lớp `Enrolled`, xâu chuỗi khuyến nghị & biên tập báo cáo | `src/xai_error_analysis.py` |

## Cấu trúc thư mục

```
DataMining_Nhom4/
├── requirements.txt                  danh sách thư viện cần thiết
├── README.md                         giới thiệu dự án, phân công & hướng dẫn chạy
├── data/
│   ├── raw/data.csv                  dữ liệu gốc UCI chính thức (4424 x 37)
│   └── processed/
│       ├── clean_full.csv            dữ liệu sạch (+ student_id, target_binary, approval_rate)
│       ├── splits.csv                bảng chia train/val/test cố định (seed=42)
│       ├── stage_enroll|sem1|sem2/{train,val,test}.csv   3 bộ đặc trưng theo mốc thời gian
│       ├── feature_manifest.json     danh sách cột theo loại & theo mốc
│       ├── leakage_report.txt        kết quả kiểm tra rò rỉ dữ liệu
│       ├── single_feature_scan.csv   quét rò rỉ đơn biến
│       └── student_clusters.csv      nhãn cụm K-Prototypes (K=6) & chân dung sinh viên
├── models/
│   ├── *.joblib                      8 mô hình tốt nhất (2 lớp & 3 lớp qua 4 mốc)
│   └── model_manifest.json           metadata & hướng dẫn nạp model
├── src/
│   ├── download_data.py              tải dữ liệu gốc về data/raw/data.csv
│   ├── preprocess.py                 module tiền xử lý dùng chung cho cả nhóm
│   ├── make_splits.py                làm sạch dữ liệu, chia tập & kiểm tra rò rỉ
│   ├── eda.py                        khảo sát dữ liệu (Phần 1)
│   ├── clustering.py                 phân cụm & chân dung sinh viên (Phần 2)
│   ├── association_rules.py          khai phá luật kết hợp (Phần 3)
│   ├── classification.py             phân lớp & cảnh báo sớm 5 bước (Phần 4)
│   └── xai_error_analysis.py         SHAP, Permutation Importance & phân tích lỗi (Phần 5)
└── outputs/
    ├── eda/                          biểu đồ 01..07, tables/*.csv, eda_findings.txt
    ├── clustering/                   biểu đồ 01..06, tables/*.csv, clustering_findings.txt
    ├── association_rules/            biểu đồ 01..04, tables/*.csv, binning_spec.json, association_findings.txt
    ├── classification/               biểu đồ 01..05, tables/*.csv, classification_findings.txt
    └── xai/                          biểu đồ 01..07, tables/*.csv, xai_findings.txt
```

## Cách chạy

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Phần 1: Tải dữ liệu, tiền xử lý, chia tập & EDA
python src/download_data.py           # thêm --force để tải lại dữ liệu gốc
python src/make_splits.py
python src/eda.py

# 3. Phần 2: Phân cụm & chân dung sinh viên
python src/clustering.py

# 4. Phần 3: Khai phá luật kết hợp
python src/association_rules.py

# 5. Phần 4: Phân lớp & thực nghiệm cảnh báo sớm (hỗ trợ --step 1..5|all)
python src/classification.py

# 6. Phần 5: Giải thích mô hình (SHAP, Permutation Importance) & phân tích lỗi
python src/xai_error_analysis.py
```
