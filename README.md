
# Hồi quy tuyến tính & Hồi quy logistic (Linear & Logistic Regression)

Bài Machine Learning này gồm 3 phần: hồi quy tuyến tính (đơn biến, khảo sát độ nhiễu và kích thước mẫu, hồi quy đa biến), hồi quy logistic trên dữ liệu mô phỏng và hồi quy tuyến tính trên bộ dữ liệu **Diabetes** từ `scikit-learn`.

## Nội dung

1. **Dự đoán giá nhà (Linear Regression):**
   - Huấn luyện mô hình hồi quy tuyến tính đơn biến theo diện tích (`DienTich`) và dự đoán giá bán.
   - Khảo sát ảnh hưởng của số lượng mẫu (`50`, `500`) và độ nhiễu (`30`, `200`) trên tập đánh giá cố định.
   - Mở rộng sang hồi quy đa biến (`DienTich`, `SoPhongNgu`, `KhoangCach`) và so sánh hiệu năng (`MSE`, `R²`) với mô hình đơn biến.

2. **Hồi quy logistic trên dữ liệu BMI giả lập (Logistic Regression):**
   - Sinh dữ liệu `BMI` và nhãn nhị phân `MacBenh` theo phân phối xác suất sigmoid.
   - Chia dữ liệu `80/20` có `stratify=y2`, đánh giá bằng `accuracy_score`, ma trận nhầm lẫn (`ConfusionMatrixDisplay`) và vẽ đường cong xác suất theo ngưỡng `0.5`.

3. **Hồi quy trên dữ liệu Diabetes (`scikit-learn`):**
   - Tải bộ dữ liệu `load_diabetes(as_frame=True)`, kiểm tra giá trị thiếu và bản ghi trùng lặp.
   - Huấn luyện `LinearRegression`, đánh giá qua `MAE`, `MSE`, `RMSE`, `R²`, vẽ biểu đồ đối chiếu thực tế/dự đoán và biểu đồ phần dư.

## Thư viện sử dụng
- `numpy`, `pandas`, `matplotlib`
- `scikit-learn`

## Cách chạy
Mở trực tiếp trên **Google Colab** hoặc môi trường Jupyter/Python đã cài sẵn các thư viện trên và chạy tuần tự từ đầu đến cuối. Các phần dữ liệu giả lập có đặt seed cố định để đảm bảo tính tái lập.
