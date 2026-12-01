# Phân loại ảnh kiện hàng bằng ResNet-18

## 1. Ứng dụng và tải

Kịch bản đã chọn mô phỏng 100 camera ở các trạm phân loại, tăng từ một camera. Mỗi camera gửi tối đa 10 ảnh cắt sẵn mỗi giây, một ảnh mỗi request. Nhãn trả về hỗ trợ định tuyến kiện. Giả định **1.000 request/s ở peak**, **500 request/s trung bình** và **SLO p95 end-to-end 200 ms**. [Cấu hình thiết kế](design.yaml)

## 2. Nút thắt và bằng chứng

Tiền xử lý một process đo **6.607,44 ảnh/s**, trung bình **0,157 ms/ảnh** trên ảnh đã giải mã. GPU với batch 64 đo **2.439,97 ảnh/s**, **p95 10,52 ms mỗi batch** và cold start **0,529 s**. Ở cùng mức sử dụng mục tiêu, công suất ước tính của tầng GPU thấp hơn tầng CPU. Replay S2 cho p95 chờ **131 s theo CPU** và **1 s theo queue**, nên queue được dùng làm tín hiệu cho tầng inference. SLO của dịch vụ cần được kiểm bằng load test end-to-end. [CPU](../../results/s3/preprocess_cpu.json) · [GPU](../../results/s1.json) · [Replay S2](../../results/s2.json)

## 3. Sizing

Mọi request qua cả hai tầng. Với mức sử dụng mục tiêu `ρ = 0,7`, sizing peak dùng `ceil(λ / (X × ρ))`. Little dùng `L = λ × W` với `W` là thời gian trung bình của tầng.

| Tầng | X mỗi replica (request/s) | Replica tối thiểu / peak | W dùng cho sizing | L ở peak |
|---|---:|---:|---:|---:|
| Tiền xử lý CPU | 6.607,44 | 1 / 1 | 0,157 ms | 0,157 |
| Inference GPU | 2.439,97 | 1 / 1 | 7,545 ms | 7,545 |

W của inference được tính bằng mean thời gian forward, lấy trọng số theo số ảnh của từng batch. Phạm vi này chưa gồm queue, gom batch và mạng. Với 1.000 request/s, khoảng **529 request đến** trong **0,529 s** cold start GPU. Khi triển khai cần đo thêm thời gian kéo image và tải weights. Cold start CPU **1 s** là giả định. [Benchmark FP16](../../results/s1/bench_infer-fp16.json)

## 4. Kiến trúc

```text
Camera → tiền xử lý CPU → hàng đợi → inference GPU → trả nhãn
                              │
                              └→ metric adapter → HPA inference
```

Deployment tiền xử lý dùng tín hiệu CPU. HPA inference dùng số request chờ với mục tiêu **32 request mỗi replica**, tối thiểu 1 và tối đa 4 replica. Batch tối đa 64 ảnh, thời gian gom batch giới hạn 30 ms. [HPA](manifests/hpa.yaml) · [Deployment](manifests/deployment.yaml)

## 5. Cấp GPU

Mỗi replica inference xin một GPU NVIDIA chuyên dụng. Cấp GPU riêng giúp inference tránh tranh chấp tài nguyên tính toán và bộ nhớ với các tác vụ khác. Điều này giúp thời gian trả nhãn ổn định hơn và hỗ trợ định tuyến kiện hàng kịp thời. Đổi lại, GPU có thể nhàn rỗi khi tải thấp. RTX 2050 là mốc định cỡ đã đo. Cần đo lại công suất nếu cluster dùng GPU khác hoặc thường xuyên gom được batch nhỏ hơn 64 ảnh. Sizing peak cần một replica.

Cụm GPU phục vụ một nhóm vận hành hệ thống phân loại kiện hàng. Dịch vụ dự trù một GPU cho replica tối thiểu. HPA cho phép tăng đến bốn replica khi tải vượt giả định. Để chạy đủ bốn replica, nhóm cần được cấp quyền sử dụng bốn GPU và cụm phải có đủ GPU khả dụng.

## 6. Manifest

Deployment khai GPU và `/readyz`, Service định tuyến đến pod Ready, HPA đọc queue qua metric adapter. Container phải trả readiness thành công sau khi nạp và warmup model. Khi triển khai cần hiện thực image phục vụ, PVC `parcel-model` và metric `parcel_inference_queue_depth`. [Deployment](manifests/deployment.yaml) · [Service](manifests/service.yaml) · [HPA](manifests/hpa.yaml)

## 7. Khi hệ thống hỏng

| Tình huống | Phát hiện | Xử lý đã chọn |
|---|---|---|
| Ảnh lỗi | Kiểm tra ảnh trước inference và đếm lỗi theo camera. | Ghi log, bỏ qua ảnh lỗi và tiếp tục xử lý ảnh khác. |
| Queue dồn | Theo dõi số yêu cầu đang chờ và thời gian chờ. | Giới hạn đầu vào hoặc tăng worker nếu còn đủ tài nguyên. |
| Model lỗi tải | Kiểm tra model ngay khi khởi động và theo dõi lỗi tải. | Giữ pod chưa Ready, ghi log, thử lại giới hạn và thông báo khi vẫn thất bại. |

## 8. Chi phí và phương án rẻ hơn

Giả định **0,50 USD/GPU-giờ** để tính kịch bản. Một GPU chạy 24 giờ tốn **12 USD/ngày**. Với `500 × 86.400 = 43.200.000` request/ngày, chi phí GPU khoảng **0,000278 USD/1.000 request**. Cấu hình tính được ở min và peak cùng là một replica, tương đương 24 GPU-giờ/ngày nếu giữ mức đó suốt ngày. Giá này chưa gồm CPU, lưu trữ hoặc mạng.

Một phương án rẻ hơn là đưa ảnh ngoài giờ vào hàng đợi bền vững rồi xử lý theo lô trong ca có GPU. Nếu nghiệp vụ cho phép tắt GPU 6 giờ mỗi ngày và vẫn xử lý đủ số request, chi phí giảm từ **12 xuống 9 USD/ngày**, tiết kiệm **6 GPU-giờ**, tương đương **25%**. Tải trung bình cần xử lý trong 18 giờ chạy tăng lên khoảng **667 request/s**. Ảnh định tuyến cần nhãn ngay phải tiếp tục dùng quy trình giữ GPU nóng để đáp ứng SLO 200 ms.
