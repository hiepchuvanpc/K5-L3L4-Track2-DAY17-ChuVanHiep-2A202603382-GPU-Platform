# S2 — Đối chiếu dự đoán và số đo

Dự đoán dùng 8 worker, commit `107e74f` đứng trước lượt matrix starter ở `5be9a94`. Speed-up trong bảng lấy thời gian `sequential` chia cho thời gian của từng mode trong matrix sau khi sửa. [Dự đoán gốc](predictions.yaml) · [Matrix](../../results/s2/matrix.json)

| Workload | Thread dự đoán → đo | Process dự đoán → đo | Async dự đoán → đo |
|---|---:|---:|---:|
| W1 · tính toán Python | 1,00 → 1,04× | 3,20 → 2,34× | 1,00 → 1,00× |
| W2 · checksum | 2,80 → 5,59× | 2,50 → 2,00× | 1,00 → 0,96× |
| W3 · IO | 3,80 → 9,16× | 3,20 → 5,91× | 3,90 → 7,90× |

- **W1 processes:** Học viên dự đoán Windows có chi phí `spawn` và truyền dữ liệu giữa các process. Thực tế ô này đạt **2,34×** so với **3,20×** dự đoán, lệch khoảng **0,86×**. Chi phí bắt đầu pool và truyền công việc là những yếu tố cần xét khi lượng tính toán không đủ lớn.
- **W2 threads:** Đo được **5,59×** so với dự đoán **2,80×**. Một cách giải thích phù hợp với workload là các lần SHA-256 cập nhật khối 1 MiB có thể nhả GIL, cho phép nhiều thread làm việc cùng lúc.
- **W3 threads:** Đây mới là ô lệch nhiều nhất theo chênh lệch tuyệt đối, **9,16×** so với **3,80×**, lệch khoảng **5,36×**. Các thread có thể chồng thời gian chờ IO. Tỷ số 9,16 lấy từ hai thời gian đo **7,050 s / 0,770 s**. Chênh lệch overhead giữa hai cách chạy và biến động khi đo cũng có thể ảnh hưởng tỷ số này.
- **W3 processes:** Đo được **5,91×** so với dự đoán **3,20×**. Cùng 8 worker, processes mất **1,193 s** và threads mất **0,770 s**. Một cách giải thích là Windows cần thêm thời gian để khởi tạo các process và truyền dữ liệu giữa chúng, trong khi threads có chi phí khởi tạo thấp hơn và có thể chia sẻ bộ nhớ. Benchmark đo tổng thời gian của cả lượt chạy.
- **W3 async:** Đo được **7,90×** so với dự đoán **3,90×**, với thời gian thực tế **0,892 s**. Trong lúc chờ một yêu cầu phản hồi, async có thể gửi thêm các yêu cầu khác, giúp nhiều khoảng thời gian chờ diễn ra đồng thời và giảm tổng thời gian xử lý.

## Scaling, spawn và shard

| Process W1 | Thời gian (s) | Speed-up | Hiệu suất |
|---:|---:|---:|---:|
| 1 | 2,716 | 1,00× | 100% |
| 2 | 1,694 | 1,60× | 80% |
| 4 | 1,222 | 2,22× | 56% |
| 8 | 0,947 | 2,87× | 36% |

Fit bình phương sai số trên các điểm speed-up theo `S(n) = 1 / (s + (1-s)/n)` cho **`s = 0,2578`**. Demo spawn chạy qua, matrix có 12/12 ô và shard xử lý đủ 6.000 kiện đúng một lần, imbalance **1,0313**. [Scaling W1](../../results/s2/scale_w1_processes.json) · [Shard](../../results/s2/shard.json)


`s ≈ 25,78%` là phần không tăng tốc theo số process mà mô hình fit nhìn thấy. Trong phép đo này nó có thể gộp cả thời gian tuần tự và overhead của pool. Từ hai lên tám process, thời gian vẫn giảm, nhưng hiệu suất giảm từ 80% xuống 36%.

## So sánh hai policy

Hai replay dùng seed `1206`, cold start **0,5288 s** và cùng xử lý **1.681 tác vụ**. Chi phí mô phỏng tính bằng worker-giây cộng `0,2 × late_task_seconds`.

| Policy | p95 chờ (s) | Vượt SLO chờ | Worker-giây | Chi phí mô phỏng |
|---|---:|---:|---:|---:|
| CPU | 131 | 91,31% | 213 | 20.897 |
| Queue | 1 | 0% | 315 | 315 |

Workload IO có thể làm queue dài trong khi CPU của worker Ready chỉ quanh 15% lúc bận. Policy CPU không scale trong lượt đo này. Policy queue dùng thêm **102 worker-giây**, giảm p95 chờ **130 giây** và đưa tỷ lệ vượt SLO chờ về 0% trên trace đã chạy.

[Replay CPU](../../results/s2/autoscale_cpu_sim.json) · [Replay queue](../../results/s2/autoscale_queue_sim.json) · [Tổng hợp S2](../../results/s2.json)
