# S1 — Bảng số đo và ghi chú từng thử nghiệm

Baseline và profile được chốt tại commit `9baa99f`. Profile train FP32 ghi median **5,6835 ms** chờ dữ liệu và **21,1382 ms** truyền dữ liệu kèm tính toán mỗi bước. Trace baseline ghi khoảng **4,7 ms CUDA** cho mỗi `SGD.step`. [Tóm tắt profile](../../results/s1/profile_baseline_summary.json)

| Tag | Commit cấu hình | Train ảnh/s | Loss đuôi | Infer ảnh/s | p95 batch (ms) | Cold start (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` | `9baa99f` | 571,70 | 1,8669 | 1.969,99 | 5,87 | 0,2141 | 100% |
| `fused-sgd` | `04df980` | 785,47 | 1,9196 | 1.753,22 | 6,83 | 0,1674 | 100% |
| `infer-batch-64` | `c6ab0e2` | 542,97 | 1,8988 | 1.579,61 | 12,77 | 0,3028 | 100% |
| `infer-fp16` | `1723ced` | 795,42 | 1,8839 | 2.439,97 | 10,52 | 0,5288 | 99,85% |

Các cấu hình kế thừa lượt liền trước. Dùng cặp lượt liền nhau khi đánh giá tác động của một thay đổi. [Baseline](../../results/s1/bench_baseline.json) · [Fused SGD](../../results/s1/bench_fused-sgd.json) · [Batch 64](../../results/s1/bench_infer-batch-64.json) · [FP16](../../results/s1/bench_infer-fp16.json)

## Nhận định cho từng lượt

- **`fused-sgd`** — Profile cho thấy `SGD.step` là một phần đáng kể của mỗi bước, nên thử `fused=True` để gộp các cập nhật tham số. Giả thuyết nằm ở `04df980`. Train tăng từ 571,70 lên 785,47 ảnh/s. Loss đuôi tăng từ 1,8669 lên 1,9196 và vẫn nằm trong ngưỡng tự kiểm khoảng 2,147. Lượt này chỉ đổi optimizer train, vì vậy biến động throughput inference cần được đọc như độ lệch giữa hai phép đo.
- **`infer-batch-64`** — Giả thuyết ở `c6ab0e2` là batch lớn hơn sẽ tận dụng GPU tốt hơn. Sau khi đổi từ 16 lên 64 ảnh, inference giảm từ 1.753,22 xuống 1.579,61 ảnh/s và p95 batch tăng từ 6,83 lên 12,77 ms. Nhận định của học viên là tài nguyên xử lý có thể đã gần giới hạn, nên batch lớn làm tăng lượng dữ liệu và bộ nhớ mỗi lượt mà chưa tăng thông lượng. Đây là giả thuyết. Có thể kiểm chứng bằng cách lặp các lượt batch 16 và 64 trên cùng cấu hình rồi so GPU utilization, VRAM và thời gian chuẩn bị batch.
- **`infer-fp16`** — Lượt `1723ced` thử autocast FP16 cho inference vì batch 64 FP32 còn chậm. Ở cùng batch 64, throughput tăng từ 1.579,61 lên 2.439,97 ảnh/s và p95 giảm từ 12,77 xuống 10,52 ms. Cold start tăng từ 0,303 lên 0,529 s. Agreement 99,85% vượt ngưỡng 98%, nên đây là lượt được chọn để định cỡ S3.

Lượt đã export là `infer-fp16`. Inference đạt **1,24×** và train đạt **1,39×** so với baseline. [File export](../../results/s1.json)
