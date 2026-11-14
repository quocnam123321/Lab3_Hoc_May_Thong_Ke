# Lab 3 — Linear Regression

Dự đoán diện tích cháy rừng (`area`, hecta) trên bộ dữ liệu Forest Fires bằng OLS.

| Tệp                                          | Nội dung                                          |
| -------------------------------------------- | ------------------------------------------------- |
| [bai1.ipynb](bai1.ipynb)                     | Xây dựng và đánh giá Linear Regression bằng NumPy |
| [bai2.ipynb](bai2.ipynb)                     | So sánh dữ liệu gốc và dữ liệu chuẩn hóa          |
| [bai3.ipynb](bai3.ipynb)                     | Loại cột phụ thuộc tuyến tính và so sánh kết quả  |
| [bai4.ipynb](bai4.ipynb)                     | Đối chiếu với Scikit-learn                        |
| [linear_regression.py](linear_regression.py) | Class LinearRegression dùng chung                 |

## Chạy bài

```bash
python -m pip install -r requirements.txt
```

Mở notebook trong thư mục này và chạy **Run All**. Mỗi notebook tự chuẩn bị dữ liệu, dùng chung `linear_regression.py` và `forestfires.csv`.

## Thiết lập

- 517 mẫu; 413 mẫu train và 104 mẫu test, seed 42.
- Mã hóa one-hot tháng/ngày với nhóm tham chiếu; 27 đặc trưng đầu vào.
- Bài 2 chuẩn hóa toàn bộ đặc trưng bằng trung bình và độ lệch chuẩn của tập train, `ddof=0`.
- Giữ mục tiêu theo đơn vị hecta; thêm cột 1 để tính hệ số chặn cho class NumPy.

## Kết quả

| Phiên bản    |     MAE |      MSE |    RMSE |      R² |
| ------------ | ------: | -------: | ------: | ------: |
| NumPy        | 17.9331 | 639.1142 | 25.2807 | -0.6338 |
| Chuẩn hóa    | 17.9331 | 639.1142 | 25.2807 | -0.6338 |
| Loại cột dư  | 17.9331 | 639.1142 | 25.2807 | -0.6338 |
| Scikit-learn | 17.9331 | 639.1142 | 25.2807 | -0.6338 |

Chuẩn hóa và loại cột one-hot dư giữ kết quả OLS gần như tương đương. R² âm cho thấy mô hình còn hạn chế trên tập test này.

## Dữ liệu

P. Cortez và A. Morais, [Forest Fires — UCI Machine Learning Repository](https://doi.org/10.24432/C5D88D), CC BY 4.0.
