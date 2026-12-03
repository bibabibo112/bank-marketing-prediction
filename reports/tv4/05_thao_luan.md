# 5 Thảo luận

Phần này dùng bộ Parquet chung gồm 32.940 dòng train và 8.236 dòng test, trong đó test có 928 khách đăng ký (11,27%). Mô hình cây bỏ duration lấy từ các artifact TV2 đã nộp trên main. Bảng đối chứng dùng ngưỡng 0,5, còn kịch bản kinh doanh đọc ngưỡng và giả định chi phí từ models/threshold.json. PR-AUC trong các bảng là Average Precision (AP), tính bằng hàm evaluate dùng chung. [Notebook TV4](../../notebooks/05_experiments_tv4.ipynb)

## 5.1 Baseline và mô hình cây

Baseline luôn dự đoán no đạt Accuracy 88,73% dù bỏ sót cả 928 khách đăng ký. Recall và F1 của lớp yes đều bằng 0. AP bằng tỷ lệ khách đăng ký, tức 0,1127. Vì vậy việc đánh giá cần xem AP và các chỉ số của lớp yes cùng với Accuracy.

| Mô hình bỏ duration | Precision | Recall | F1 | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Luôn dự đoán no | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0,1127 |
| Logistic Regression đầy đủ | 0,3593 | 0,6455 | 0,4617 | 0,8002 | 0,4460 |
| Logistic Regression giảm biến | 0,3483 | 0,6530 | 0,4543 | 0,7987 | 0,4444 |
| Decision Tree tinh chỉnh TV2 | 0,6687 | 0,2349 | 0,3477 | 0,8030 | 0,4686 |
| Random Forest tinh chỉnh TV2 | 0,6737 | 0,2425 | 0,3566 | 0,8121 | 0,4879 |

Random Forest hơn Decision Tree 1,93 điểm phần trăm AP và hơn Logistic Regression đầy đủ 4,19 điểm. Decision Tree giới hạn độ sâu 10 và yêu cầu ít nhất 100 quan sát ở nút lá. Random Forest lấy trung bình từ 300 cây, sâu tối đa 12, thử tập con đặc trưng ở mỗi nút. Cách kết hợp nhiều cây giúp giảm phụ thuộc vào điểm chia của một cây. Hai mô hình cây khớp kết quả mới nhất của TV2. [Bảng mô hình](model_metrics.csv)

Logistic Regression dùng class_weight balanced và StandardScaler trong Pipeline, cùng lưới C gồm 0,01, 0,1, 1 và 10. Bản đầy đủ đạt AP CV 0,4457 với C bằng 1. Bản bỏ emp.var.rate và nr.employed đạt AP CV 0,4364 với C bằng 0,01. Lựa chọn theo CV giữ bản đầy đủ. F1 của Logistic Regression ở ngưỡng 0,5 cao hơn mô hình cây, trong khi AP thấp hơn. Trọng số lớp và ngưỡng tác động tới quyết định gọi, còn AP phản ánh chất lượng xếp hạng xác suất. [So sánh biến vĩ mô](macro_comparison.csv)

## 5.2 Ảnh hưởng của duration

| Mô hình | AP bỏ duration | AP có duration | Mức tăng AP |
| --- | ---: | ---: | ---: |
| Decision Tree | 0,4686 | 0,6342 | 16,56 điểm phần trăm |
| Random Forest | 0,4879 | 0,6657 | 17,78 điểm phần trăm |

Bản bỏ duration sử dụng mô hình TV2 đã huấn luyện. Bản có duration clone cùng siêu tham số và fit trên các dòng train tương ứng. Thời lượng cuộc gọi chỉ có sau khi cuộc gọi kết thúc. Vì vậy mức tăng trên lượng hóa lợi thế từ thông tin tương lai khi mục tiêu là chọn khách trước cuộc gọi. Kết quả triển khai trước cuộc gọi lấy từ bộ bỏ duration. [Bảng đối chứng duration](duration_metrics.csv)

## 5.3 Xử lý mất cân bằng

Bốn chiến lược đều fit lại Random Forest 300 cây trên cùng môi trường, với cùng cách chia 5 fold và seed 42. RandomOverSampler và RandomUnderSampler nằm trong imblearn.Pipeline, được fit trong từng fold train. Tập validation và test giữ phân bố ban đầu.

| Chiến lược | AP CV | AP test | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dữ liệu gốc | 0,4692 | 0,4876 | 0,6746 | 0,2435 | 0,3579 |
| Class weight | 0,4688 | 0,4884 | 0,4199 | 0,6325 | 0,5047 |
| Oversampling | 0,4677 | 0,4889 | 0,4134 | 0,6379 | 0,5017 |
| Undersampling | 0,4577 | 0,4622 | 0,3999 | 0,6476 | 0,4944 |

Theo AP CV, dữ liệu gốc đứng đầu với chênh lệch nhỏ so với class weight và oversampling. Ở ngưỡng 0,5, class weight có F1 cao nhất và phát hiện 587 khách đăng ký, với 811 dương tính giả. Cấu hình gốc phát hiện 226 khách và có 109 dương tính giả. Cần đánh giá chi phí gọi cùng số khách phát hiện được khi lựa chọn cách cân bằng. [Bảng mất cân bằng](imbalance_metrics.csv)

Bản fit lại trên Windows có AP 0,4876, còn artifact TV2 cho AP 0,4879. Cả hai dùng scikit-learn 1.6.1 và cùng siêu tham số. Việc fit lại ở môi trường khác có thể thay đổi một số điểm chia, nên bảng đối chiếu TV2 dùng artifact đã nộp, còn bốn chiến lược lấy mẫu được so sánh trong cùng một môi trường.

## 5.4 Đặc trưng và nhóm khách ưu tiên gọi

Permutation importance của Random Forest cho mức giảm AP trung bình lớn nhất ở nr.employed (0,0338), euribor3m (0,0262) và emp.var.rate (0,0184). Nhóm contact đạt 0,0169 sau khi cộng đóng góp các cột one-hot. Các biến vĩ mô có tương quan cao, nên đóng góp của từng biến phụ thuộc vào tập biến còn lại. Các tổng theo nhóm one-hot là tổng mức thay đổi khi hoán vị riêng từng cột. [Bảng độ quan trọng](feature_importance.csv)

Với ngân sách gọi khoảng 10% khách, nhóm 824 khách có điểm Random Forest cao nhất chứa 430 lượt đăng ký, tương ứng 52,18%. Nhóm từng có chiến dịch thành công có 172 lượt đăng ký trong 279 khách, tương ứng 61,65%. Lịch sử phản hồi tích cực và điểm mô hình giúp xác định danh sách ưu tiên. Hai nhóm có thể trùng khách. [Bảng nhóm khách](outreach_priorities.csv)

Với chi phí 5 mỗi cuộc gọi và doanh thu 50 mỗi lượt đăng ký, ngưỡng 0,10 do TV2 chọn trên train cho 1.772 lượt gọi, 624 lượt đăng ký và lợi nhuận mô phỏng 22.340 đơn vị trên test. Ngưỡng 0,5 cho 334 lượt gọi và 9.580 đơn vị. Kịch bản gọi toàn bộ đạt 5.220 đơn vị. Các giá trị lợi nhuận phụ thuộc trực tiếp vào giả định chi phí và doanh thu. [Bảng kịch bản ngưỡng](tv2_threshold_metrics.csv)

## 5.5 Đối chiếu Spark với scikit-learn

TV3 đo Random Forest 30 cây, sâu 8, tối thiểu 10 mẫu mỗi lá trên Mac arm64 có 8 luồng CPU và 8 GiB RAM. Spark chạy local[*] với heap 6 GiB. Bảng sau dùng trung bình ba lần đo, lấy trực tiếp từ số liệu TV3 đã công bố.

| Mức | Dòng train | scikit-learn fit (giây) | Spark fit (giây) | scikit-learn RSS (MB) | Spark RSS (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1× | 32.940 | 0,167 | 2,851 | 517,4 | 779,4 |
| 5× | 164.700 | 0,714 | 8,287 | 695,2 | 981,3 |
| 10× | 329.400 | 1,534 | 12,790 | 728,5 | 1.073,1 |
| 25× | 823.500 | 5,949 | 28,982 | 862,0 | 1.229,1 |

Spark chậm hơn khoảng 17 lần ở 1× và 4,87 lần ở 25× trong bộ đo này. Chi phí điều phối, chuyển đổi dữ liệu và JVM chiếm tỷ trọng đáng kể khi dữ liệu vừa một máy. Phương pháp đo TV3 cộng RSS của Python và các tiến trình con trong cùng phiên notebook. JVM đã chạy trong lúc đo scikit-learn, nên số RAM này bao gồm bộ nhớ nền của phiên đo. [Số liệu TV3](../spark_vs_sklearn.csv)

Nguồn reports/bench.csv lưu đủ 24 lượt đo riêng cho Random Forest 50 cây, sâu 10. Tổng hợp lại ba lượt mỗi mốc cho kết quả ở 25× là 8,832 giây với scikit-learn và 97,845 giây với Spark. Bảng này có cấu hình và cách khởi tạo tiến trình riêng, nên được trình bày như một phép đối chiếu bổ sung. [Bảng tổng hợp 50 cây](../tv4_bench_summary.csv)

Thí nghiệm Decision Tree một luồng của TV4 trên Windows bổ sung các mức 1×, 10×, 50× và 100×. Tại 100×, thời gian fit trung bình là 34,01 giây với scikit-learn và 58,99 giây với Spark local[1]. Đây là phép đo trên mô hình và phần cứng khác với bảng Random Forest TV3. [Bảng Decision Tree](benchmark_summary.csv)

Khi dữ liệu vừa RAM và khối lượng xử lý chủ yếu nằm trên một máy, scikit-learn giảm chi phí điều phối. Spark có lợi thế tiềm năng khi dữ liệu và các bước xử lý được phân vùng trên nhiều worker. Các phép đo local hiện tại cần được bổ sung bằng dữ liệu thực trên cụm để đánh giá lợi thế đó.

## 5.6 Độ bền theo thời gian và hạn chế

Khi fit lại Random Forest trên train_time và chấm trên test_time, ROC-AUC giảm từ 0,8121 xuống 0,7481. AP trên lần chạy Windows đạt 0,5459, đi kèm tỷ lệ đăng ký nền 30,83%, so với 11,27% của test ngẫu nhiên. AP chia tỷ lệ nền giảm từ 4,33 xuống 1,77. Điều này cho thấy AP cần được đọc cùng phân bố lớp. TV2 công bố AP thời gian 0,5468 trong môi trường của họ.

Ở test thời gian, ngưỡng 0,10 cho 5.037 lượt gọi và 83.865 đơn vị lợi nhuận mô phỏng. TimeSeriesSplit trên train_time chọn ngưỡng 0,07, cho 6.359 lượt gọi và 87.005 đơn vị trên test_time. Kịch bản gọi toàn bộ đạt 85.770 đơn vị. Việc chọn ngưỡng đã dùng các fold có thứ tự thời gian, mỗi fold chỉ huấn luyện trên quan sát trước validation. [Số liệu thời gian](tv2_threshold_metrics.csv)

Tập dữ liệu sạch có 41.176 dòng và phần test ngẫu nhiên mất cân bằng mạnh. Chia ngẫu nhiên có thể đưa quan sát cùng giai đoạn vào cả train và test. Dữ liệu nhân bản trong benchmark tăng tải nhưng giữ nguyên độ đa dạng của dữ liệu gốc. Hai thư viện tìm điểm chia theo cách riêng và Spark dùng phân bin. Phần dự đoán Spark trong mã benchmark dùng count, có thể được tối ưu bỏ bước tính xác suất, nên các nhận xét hiệu năng ở đây dựa trên thời gian fit và phạm vi RAM đã ghi.
