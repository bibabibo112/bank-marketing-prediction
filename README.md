# Dự đoán khả năng đăng ký tiền gửi có kỳ hạn (UCI Bank Marketing)

Dự án Phân tích Dữ liệu Lớn dự đoán khách hàng đăng ký tiền gửi có kỳ hạn (`y = 1`) trên bộ dữ liệu **UCI Bank Marketing** (`bank-additional-full.csv`), cố định `RANDOM_STATE = 42`.

## 1. Cấu trúc thư mục

```text
bank-marketing-prediction/
├── data/
│   ├── raw/                  # Dữ liệu gốc bank-additional-full.csv
│   └── processed/            # Dữ liệu đã làm sạch & tách train/test (.parquet)
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb         # Khám phá dữ liệu, xử lý rò rỉ (loại bỏ duration) & tách tập
│   ├── 02_decision_tree_rf.ipynb          # Huấn luyện, tinh chỉnh DT/RF & tối ưu ngưỡng kinh doanh
│   ├── 03_spark_mllib.ipynb               # Pipeline PySpark MLlib (VectorAssembler, DT, RF)
│   ├── 04_experiments_comparison.ipynb    # Benchmark TV3 Spark vs scikit-learn (1x–25x)
│   └── 05_experiments_tv4.ipynb           # Baseline, duration, mất cân bằng và thảo luận TV4
├── src/
│   ├── features.py           # Hàm tạo đặc trưng dùng chung cho huấn luyện và demo
│   └── metrics.py            # Các hàm đánh giá và tính toán lợi nhuận
├── app/
│   └── app.py                # Giao diện Demo tương tác bằng Streamlit
├── models/                   # Lưu preprocessor, mô hình đã huấn luyện và threshold.json
├── reports/
│   ├── figures/              # Toàn bộ biểu đồ phân tích và đánh giá
│   ├── spark_vs_sklearn.csv  # Benchmark RF 30 cây của TV3 trên Mac
│   ├── bench.csv             # Các lượt đo RF 50 cây, dùng để đối chiếu
│   └── tv4/                  # Bảng số liệu TV4 và 05_thao_luan.md
├── requirements.txt
└── README.md
```

## 5. Phân công nhiệm vụ các thành viên tiếp theo

### Thành viên 2: Decision Tree, Random Forest & Tối ưu ngưỡng kinh doanh (`notebooks/02_decision_tree_rf.ipynb`)

1. Đọc `data/processed/train.parquet` và `test.parquet` (bản chính, không có `duration`).
2. Huấn luyện **Baseline** Decision Tree & Random Forest với tham số mặc định, ghi lại kết quả bằng `src.metrics.evaluate()`.
3. Tinh chỉnh siêu tham số bằng **Stratified Cross-Validation chỉ trên tập `train`** (`max_depth`, `min_samples_leaf`, `n_estimators`, `class_weight`...). Tối ưu theo **PR-AUC hoặc F1** (không dùng Accuracy).
4. Đánh giá trên `test`: Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, đường cong ROC và PR.
5. **Chọn ngưỡng kinh doanh:** Đặt giả định chi phí mỗi cuộc gọi và doanh thu mỗi khách đăng ký; quét ngưỡng `0.05` $\rightarrow$ `0.95` trên tập validation / out-of-fold của `train` để tìm ngưỡng tối ưu lợi nhuận, sau đó mới áp dụng ngưỡng đó báo cáo trên `test`.
6. Lập bảng kịch bản ngưỡng (số cuộc gọi, số khách chốt, lợi nhuận) và rút trích `feature_importance`.
7. Chạy lại mô hình tốt nhất trên `train_time.parquet` / `test_time.parquet` để kiểm tra độ bền theo thời gian.
8. Viết **Mục 4** trong báo cáo (Mô hình cây và tối ưu ngưỡng).

### Thành viên 3: PySpark MLlib, Demo & Quản lý Repo (`notebooks/03_spark_mllib.ipynb` & `app/`)

1. Đọc file `.parquet` bằng PySpark; dùng `VectorAssembler` gom các cột đặc trưng (dữ liệu đã One-Hot nên không cần `StringIndexer`).
2. Huấn luyện Decision Tree và Random Forest bằng **Spark MLlib**, đối chiếu kết quả với bản scikit-learn của TV2 (cùng split) để xác nhận pipeline hoạt động đúng.
3. **Thí nghiệm mở rộng (Scalability):** Nhân bản tập `train` ở các mức `1x`, `10x`, `50x`, `100x`, đo thời gian huấn luyện và mức tiêu thụ RAM (chạy lặp lại nhiều lần lấy trung bình; thảo luận trung thực về overhead của Spark ở chế độ local với dữ liệu nhỏ).
4. **Dựng Demo (Notebook hoặc Streamlit):** Nạp `models/preprocessor.joblib` + mô hình tốt nhất; cho phép nhập thông tin khách hàng thô, trả về xác suất và quyết định gọi/không gọi theo ngưỡng tối ưu của TV2 (lưu ý xóa cột `default_yes` nếu có trước khi `predict` để khớp `models/feature_metadata.json`).
5. Quản lý nhánh GitHub, giữ ổn định phiên bản Python chung của nhóm (3.11 hoặc 3.12).
6. Viết **Mục 2** (Cơ sở lý thuyết) và phần kiến trúc Spark trong **Mục 3**.

### Thành viên 4: Baseline tuyến tính, Rò rỉ `duration` & Xử lý mất cân bằng (`notebooks/05_experiments_tv4.ipynb`)

1. **Baseline đối chứng:** Chạy mô hình ngây thơ (luôn dự đoán `"no"`) để chỉ ra sự sai lệch của Accuracy; chạy **Logistic Regression** (bắt buộc bọc `StandardScaler` chỉ `fit` trên `train` và cân nhắc loại bớt biến vĩ mô tương quan $>0.9$ như `euribor3m`, `nr.employed`).
2. **Thí nghiệm Data Leakage:** Huấn luyện cùng một cấu hình mô hình trên `train.parquet` và `train_with_duration.parquet`, so sánh bằng cùng bộ chỉ số để chứng minh mức độ sai lệch do `duration` gây ra.
3. **Thí nghiệm mất cân bằng:** So sánh `class_weight`, Oversampling (SMOTE/RandomOverSampler) và Undersampling. **Bắt buộc** đặt bước resampling bên trong `imblearn.Pipeline` và nằm trong vòng Cross-Validation của `train` (tuyệt đối không resample trước khi chia tập).
4. Phân tích `feature_importance` và chuẩn hóa style vẽ biểu đồ (ROC, PR, Confusion Matrix) thống nhất cho toàn bộ báo cáo.
5. Phối hợp cùng TV3 chạy thí nghiệm so sánh hiệu năng Spark và đơn máy.
6. Viết **Mục 5** (Thảo luận).

---

## 6. Quy tắc làm việc chung (Cả nhóm)

- **Git Workflow:** Mỗi thành viên tạo nhánh riêng (ví dụ: `feat/tv2-tree-models`, `feat/tv3-spark-demo`, `feat/tv4-experiments`), không làm việc trực tiếp hay ghi đè notebook của người khác, merge vào `main` qua Pull Request.
- **Thống nhất đánh giá:** Mọi bảng so sánh mô hình đều phải chạy trên cùng bộ split (`data/processed/`), cùng `RANDOM_STATE = 42` và cùng gọi hàm `evaluate()` trong `src/metrics.py`.
- **Đồng bộ số liệu:** Tổ chức họp ngắn ngay sau khi TV2 và TV4 có kết quả chạy đầu tiên để chốt bảng số liệu chung trước khi viết báo cáo.
- **Hoàn thiện cuối kỳ:** Ghép Mục 6, Mục 7, xuất báo cáo PDF và làm slide thuyết trình.

## Chạy lại và lấy kết quả TV4

Dùng Python 3.12 và cài `requirements.txt`. Phiên bản scikit-learn 1.6.1 khớp các mô hình TV2 đã lưu. Chạy toàn bộ `notebooks/05_experiments_tv4.ipynb` từ thư mục gốc hoặc thư mục notebooks. StandardScaler và bước lấy mẫu được fit trong từng fold train.

Các bảng so sánh mô hình dùng ngưỡng 0,5. Kịch bản kinh doanh đọc ngưỡng, chi phí và doanh thu từ `models/threshold.json`. Phép chia theo thời gian dùng `TimeSeriesSplit` để chọn ngưỡng trên train_time.

Mục 5 nằm trong [reports/tv4/05_thao_luan.md](reports/tv4/05_thao_luan.md). Bảng `reports/tv4/tv2_threshold_metrics.csv` chứa kết quả ngưỡng trên hai cách chia. Hình mới dùng tiền tố `tv4_` trong `reports/figures`, xuất 300 dpi.

Benchmark TV3 trong `reports/spark_vs_sklearn.csv` dùng RF 30 cây, sâu 8. `reports/bench.csv` dùng RF 50 cây, sâu 10. Phần Mục 5 dẫn cả hai nguồn theo đúng cấu hình đo. Các lượt Decision Tree một luồng trên Windows được giữ trong `reports/tv4/benchmark_runs.csv` và `benchmark_summary.csv`.
