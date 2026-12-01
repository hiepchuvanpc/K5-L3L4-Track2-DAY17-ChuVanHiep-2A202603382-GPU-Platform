# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên:Chử Văn Hiệp
- MSSV:2A202603382
- Lớp:L3
- Email:26ai.hiepcv@vinuni.edu.vn
- Link repo bài nộp:https://github.com/hiepchuvanpc/K5-L3L4-Track2-DAY17-ChuVanHiep-2A202603382-GPU-Platform
- Ngày học Day17 theo lịch lớp:1/12/2026
- S1 chạy trên Windows 11, Python 3.12.16, PyTorch `2.10.0+cu128` và NVIDIA GeForce RTX 2050 4 GB.
- S2 chạy trên Windows 11, Python 3.12.16 và máy có 12 CPU logic. Matrix dùng 8 worker.
- S1 dùng benchmark GPU thật trên laptop và export từ lượt `infer-fp16`. [Môi trường GPU](../../results/env.json) · [Môi trường laptop](../../results/local.json)

## 2. Tóm tắt cách làm

CP1 chuẩn bị GPU và kiểm tra `spawn` trên Windows. CP2 lưu baseline, profile và ba lượt tối ưu có tag riêng. CP3 ghi dự đoán trước khi chạy matrix rồi so sánh tuần tự, threads, processes và async. CP4 đo shard và replay hai policy cùng seed, cùng cold start. CP5 lấy số CPU/GPU để định cỡ hệ thống phân loại ảnh kiện hàng. S3 dùng tải giả định và đã kiểm nhất quán bằng checker local.

## 3. Kết quả và bằng chứng

### S1 — GPU

Tag gồm `baseline`, `fused-sgd`, `infer-batch-64` và `infer-fp16`. Lượt export đạt **2.439,97 ảnh/s**, p95 **10,52 ms mỗi batch** và agreement **99,85%**. Bảng đối chiếu từng lượt và giải thích về batch 64 nằm trong OPTIMISE. [STACK](../../submission/s1/STACK.md) · [OPTIMISE](../../submission/s1/OPTIMISE.md) · [Profile](../../results/s1/profile_baseline_summary.json) · [S1 export](../../results/s1.json)

### S2 — Cụm worker

Commit `107e74f` lưu dự đoán trước matrix starter `5be9a94`. Matrix sau sửa đạt **12/12 ô**. Shard xử lý đúng một lần cả **6.000 kiện** với imbalance **1,0313**. Trong replay, p95 chờ của policy CPU và queue lần lượt là **131 s** và **1 s**. [Dự đoán](../../submission/s2/predictions.yaml) · [FINDINGS](../../submission/s2/FINDINGS.md) · [Matrix](../../results/s2/matrix.json) · [Scaling W1](../../results/s2/scale_w1_processes.json) · [Shard](../../results/s2/shard.json) · [S2 export](../../results/s2.json)

### S3 — Thiết kế scale

Thiết kế **phân loại ảnh kiện hàng bằng ResNet-18** dùng kịch bản 100 camera, 1.000 request/s ở peak và SLO p95 end-to-end 200 ms. Tám câu hỏi nằm trong DESIGN. [Cấu hình S3](../../submission/s3/design.yaml) · [Thiết kế](../../submission/s3/DESIGN.md) · [Deployment](../../submission/s3/manifests/deployment.yaml) · [Service](../../submission/s3/manifests/service.yaml) · [HPA](../../submission/s3/manifests/hpa.yaml)

### Bonus

Các phép đo bổ sung gồm YOLOX-tiny với PyTorch và ONNX Runtime CUDA, Gloo all-reduce và Ray local. Verification ladder ghi phiên bản driver, Toolkit và thử tensor trên GPU. Bằng chứng tự cài driver và Toolkit cần đối chiếu với lịch sử cài đặt. [YOLOX](../../submission/yolox/SETUP-yolox.md) · [Gloo, Ray và GPU local](../../submission/bonus/README.md)

## 4. Quyết định kỹ thuật

- **Batch 64:** Khi inference giảm từ 1.753,22 xuống 1.579,61 ảnh/s, nhận định của học viên là tài nguyên xử lý có thể đã gần giới hạn. Batch lớn làm tăng lượng dữ liệu và bộ nhớ dùng mỗi lượt. Có thể lặp lại phép đo và xem GPU utilization để kiểm tra giả thuyết. [Đối chiếu S1](../../submission/s1/OPTIMISE.md)
- **W1 processes:** Học viên dự kiến chi phí tạo process và truyền dữ liệu trên Windows có thể làm giảm lợi ích chạy song song. Ô này đo **2,34×** so với dự đoán **3,20×**. Ô lệch nhiều nhất trong matrix là W3 threads. [Đối chiếu S2](../../submission/s2/FINDINGS.md)
- **Số cho vấn đáp:** Cold start **0,529 s** lấy từ benchmark `infer-fp16`. Với tải giả định **1.000 yêu cầu/giây**, khoảng **529 yêu cầu mới đến** trong khoảng này. Khi cold start tăng gấp đôi lên **1,058 giây** và tốc độ gửi yêu cầu vẫn là **1.000 yêu cầu/giây**, số yêu cầu mới đến cũng tăng gấp đôi, thành khoảng **1.058 yêu cầu**. [Benchmark FP16](../../results/s1/bench_infer-fp16.json) · [S1 export](../../results/s1.json)

## 5. Khó khăn và cách xử lý

- Matrix starter lỗi ở các ô process vì `lambda` không pickle được dưới `spawn`, và W3 async còn báo `NotImplementedError`. Sau khi dùng callable cấp module và giới hạn async bằng semaphore, cả 12 ô đều chạy được. [Matrix sau sửa](../../results/s2/matrix.json)
- Lượt so YOLOX–ONNX đầu tiên có sai khác vượt ngưỡng ở một phần output. Sau khi tắt TF32 ở cả hai backend, phép so đạt ngưỡng và profiler xác nhận 83 convolution chạy trên CUDA. [Kết quả export](../../results/bonus/yolox_onnx.json)

## 6. Tự đánh giá

`s3 check` đạt 19/19. Điểm trong `score_public.json` là tự kiểm phần script, còn phần phân tích, vấn đáp và bonus do TA chấm. S1 cải thiện inference **1,24×** so với baseline. Ngưỡng tự kiểm GPU trong rubric vẫn là ngưỡng tạm thời. [Điểm tự kiểm](../../results/score_public.json) · [Rubric](../../RUBRIC.md)

AI được dùng để đọc đề, hỗ trợ cài môi trường, chạy lệnh, chỉnh phần kỹ thuật, đối chiếu số đo và trình bày tài liệu từ các nhận định học viên cung cấp. Dự đoán S2 do học viên nhập, được lưu nguyên văn trước lần chạy matrix đầu tiên.

## 7. Tài liệu tham khảo

- Dữ liệu CIFAR-10, dùng bản lưu trữ đã đối chiếu checksum của `torchvision`. [Nguồn dữ liệu](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python)
- Tương thích driver, CUDA và mã GPU. [Tài liệu NVIDIA](https://docs.nvidia.com/deploy/cuda-compatibility/)
- Mã nguồn, weights và ảnh mẫu YOLOX-tiny. [Thiết lập YOLOX và nguồn upstream](../../submission/yolox/SETUP-yolox.md)
