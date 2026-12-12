**Đề tài: Khai phá dữ liệu, phân nhóm chân dung và dự đoán sớm nguy cơ sinh viên bỏ học**

### **1\. Bài toán & Mục tiêu**

* **Xác định yếu tố tác động:** Những yếu tố nào (học thuật, tài chính, nhân khẩu học) ảnh hưởng mạnh nhất đến nguy cơ bỏ học, và chiều tác động của từng yếu tố ra sao  
* **Phân nhóm rủi ro:** Có thể phân tách sinh viên thành các nhóm chân dung (personas) đặc thù và tìm ra nguyên nhân bỏ học riêng biệt của từng nhóm không?  
* **Cảnh báo sớm:** Có thể dự đoán sinh viên có nguy cơ bỏ học từ thời điểm nào (lúc nhập học, sau kỳ 1, hay sau kỳ 2\) với độ tin cậy đủ để nhà trường can thiệp?

### **2\. Dữ liệu**

* **Nguồn:** *Predict Students' Dropout and Academic Success* (UCI Machine Learning Repository). [Predict Students' Dropout and Academic Success – UCI](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success?utm_source=chatgpt.com).  
* **Quy mô:** 4.424 sinh viên, 36 thuộc tính hỗn hợp (nhân khẩu học, kinh tế \- xã hội, tình trạng học phí/học bổng, kết quả học tập kỳ 1 và kỳ 2\) và 1 biến mục tiêu 3 lớp (Dropout, Enrolled, Graduate).

### **3\. Phương pháp**

* **Tiền xử lý dữ liệu:** Tách biệt xử lý biến số và biến phân loại (tránh hiểu nhầm mã danh mục là giá trị liên tục); chuẩn hóa dữ liệu số; rời rạc hóa (binning) biến liên tục cho bài toán luật kết hợp; xử lý mất cân bằng lớp.  
* **Phân cụm (Clustering):** Sử dụng **K-Prototypes** (hoặc **K-Means** trên tập biến số chuẩn hóa kết hợp so sánh với **Hierarchical Clustering dùng Gower Distance**) để phân nhóm chân dung sinh viên mà không vi phạm giả định khoảng cách của dữ liệu hỗn hợp.  
* **Khai phá luật kết hợp (Association Rules):** Áp dụng **FP-Growth / Apriori** theo hướng *Class Association Rules*(cố định vế phải là Target \= Dropout), lọc luật bằng chỉ số **Lift \> 1**. Chạy trên toàn tập dữ liệu và chạy riêng trên từng cụm có tỷ lệ bỏ học cao để tìm nguyên nhân đặc thù.  
* **Phân lớp & Thực nghiệm cảnh báo sớm (Classification):**  
  * Mô hình: **Decision Tree**, **Random Forest**, và **XGBoost / LightGBM** (làm mô hình đối chứng).  
  * Thiết kế 3 kịch bản theo mốc thời gian: (1) *Lúc nhập học* (chỉ dùng dữ liệu đầu vào), (2) *Sau kỳ 1*, và (3) *Sau kỳ 2* (toàn bộ dữ liệu) để đánh giá sự đánh đổi giữa thời điểm phát hiện sớm và độ chính xác.  
  * So sánh hiệu năng giữa bài toán 3 lớp gốc và bài toán nhị phân (Dropout vs. phần còn lại).**Giải thích mô hình:** Dùng **SHAP** (hoặc Permutation Importance) để định lượng mức độ và chiều tác động của từng thuộc tính lên quyết định dự đoán.

### **4\. Tiêu chí đánh giá & Kết quả dự kiến**

* **Độ đo đánh giá:** Ưu tiên **Recall của lớp Dropout**, **Macro-F1** và **PR-AUC** (tránh phụ thuộc vào Accuracy do mất cân bằng lớp và chi phí bỏ sót cao); dùng Silhouette Score / Elbow cho phân cụm; dùng Support, Confidence, Lift cho luật kết hợp.  
* **Kết quả đầu ra:**  
  * Hệ thống các nhóm chân dung sinh viên kèm tập luật mô tả nguyên nhân bỏ học đặc trưng của từng nhóm (ví dụ: nhóm bỏ học do áp lực tài chính/nợ học phí vs. nhóm bỏ học do hụt hơi học thuật).  
  * Bảng so sánh hiệu năng dự đoán qua 3 mốc thời gian, xác định ngưỡng thời điểm tối ưu cho hệ thống cảnh báo sớm.  
  * Phân tích trực quan các yếu tố rủi ro hàng đầu ở cả mức toàn cục và mức từng cá nhân sinh viên.

### **5\. Phân chia công việc**

| Người làm | Phần | Việc cần làm | Đầu ra | Deadline |
| :---- | :---- | :---- | :---- | :---- |
| Hưng | **EDA, Tiền xử lý & Quản lý pipeline** | \- Khảo sát phân phối, dữ liệu khuyết, mất cân bằng lớp. \- Phân loại rõ biến số vs. biến danh mục bị mã hóa số. \- Chia sẵn tập Train/Val/Test (stratified) cố định cho cả nhóm. \- Tách sẵn 3 tập đặc trưng theo 3 mốc thời gian (Nhập học, Kỳ 1, Kỳ 2). \- Kiểm soát data leakage. | \- Script EDA. \- Bộ dữ liệu sạch & các tập chia cố định. \- Script tiền xử lý dùng chung.  |  |
| Dũng | **Phân cụm & Chân dung sinh viên**  | \- Chuẩn hóa biến số; triển khai K-Prototypes (và/hoặc K-Means trên biến số đối chứng với Hierarchical \+ Gower Distance). \- Chọn số cụm tối ưu (Elbow, Silhouette). \- Thống kê đặc trưng và tỷ lệ bỏ học của từng cụm để đặt tên chân dung (personas). | \- Bảng mô tả chân dung các cụm. \- File dữ liệu đã gắn nhãn cụm (`cluster_id`) gửi cho người 3\.  |  |
| Huy | **Khai phá luật kết hợp**  | \- Rời rạc hóa (binning) các biến liên tục theo ngưỡng hợp lý (không chia bừa). \- Chạy Apriori / FP-Growth theo hướng *Class Association Rules* (vế phải là `Dropout`), lọc theo Support, Confidence, **Lift \> 1**. \- Chạy riêng trên từng cụm rủi ro cao của TV2 để tìm nguyên nhân đặc thù. | \- Tập luật kết hợp toàn cục và theo từng cụm. \- Phân tích diễn giải các tổ hợp yếu tố rủi ro.  |  |
| Hào | **Phân lớp & Thực nghiệm cảnh báo sớm**  | \- Huấn luyện & tối ưu tham số (Cross-validation) cho Decision Tree, Random Forest, XGBoost/LightGBM. \- Chạy đủ 3 mốc thời gian và so sánh bài toán 3 lớp vs. nhị phân. \- Thử nghiệm xử lý mất cân bằng (class weights / SMOTE). \- Xuất bảng so sánh theo Recall (Dropout), Macro-F1, PR-AUC. | \- Bảng so sánh toàn diện các mô hình & kịch bản. \- File model tốt nhất đã lưu (`.pkl`/`.joblib`) gửi cho người 5\.  |  |
| Duy | **Giải thích mô hình (XAI), Phân tích lỗi & Tổng hợp**  | \- Chạy SHAP và Permutation Importance trên model của người 4 qua các mốc thời gian (mức toàn cục và một số ca cá nhân). \- Phân tích lỗi (Error Analysis): soi kỹ các ca False Negative (bỏ sót Dropout) và sự nhiễu của lớp `Enrolled`. \- Xâu chuỗi kết quả Phân cụm \+ Luật kết hợp \+ SHAP thành khuyến nghị thực tế; biên tập báo cáo. | \- Bộ biểu đồ SHAP & phân tích lỗi. \- Viết báo cáo  | Oong duy beo |

