# Bằng chứng bonus Lab 17

Các phép đo chạy trên laptop Windows 11 của bài lab. Chạy các lệnh từ root repo trong PowerShell với `vinai` đã kích hoạt. Môi trường bonus nằm dưới `data/bonus-envs/`.

## Gloo all-reduce trên CPU

```powershell
python -m venv --system-site-packages data/bonus-envs/gloo
$glooPython = '.\data\bonus-envs\gloo\Scripts\python.exe'
& $glooPython -m pip install 'torch==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu
& $glooPython -m submission.bonus.gloo_allreduce
```

PyTorch 2.10.0+cu128 trên máy tìm thấy backend Gloo, nhưng khởi tạo nhóm báo `makeDeviceForHostname(): unsupported gloo device`. Bản CPU 2.11.0 chạy được trong môi trường riêng và dùng `FileStore`. Pip cảnh báo torchvision kế thừa từ `vinai` yêu cầu Torch 2.10. Thí nghiệm chỉ import Torch và chạy CPU. [Bản sửa Gloo cho Windows](https://github.com/pytorch/pytorch/pull/170491)

Dùng tensor float32, ba lượt warmup và mười lượt đo. Mỗi rank điền giá trị `rank + 1`, rồi kiểm tổng sau khi all-reduce. Thời gian của một lượt là giá trị lớn nhất giữa các rank. Băng thông `B` lấy từ một phép gửi điểm–điểm riêng trên cùng payload. Dự báo ring dùng `2(N−1)/N × S/B`.

| Rank | Payload | Median Gloo | Mô hình ring |
|---:|---:|---:|---:|
| 2 | 1 MiB | 1,689 ms | 0,347 ms |
| 2 | 16 MiB | 46,947 ms | 2,555 ms |
| 2 | 64 MiB | 196,386 ms | 10,086 ms |
| 4 | 1 MiB | 2,460 ms | 0,733 ms |
| 4 | 16 MiB | 24,129 ms | 3,635 ms |
| 4 | 64 MiB | 96,324 ms | 15,420 ms |

Mô hình chỉ tính thành phần truyền dữ liệu từ một băng thông điểm–điểm. All-reduce còn thực hiện phép cộng, sao chép bộ đệm và phối hợp nhiều rank trên cùng máy. Kết quả cho thấy vì sao cần đo collective trực tiếp trước khi dùng công thức ring để dự báo latency. [Kết quả thô](../../results/bonus/gloo_allreduce.json)

## Ray local

```powershell
python -m venv --system-site-packages data/bonus-envs/ray
$rayPython = '.\data\bonus-envs\ray\Scripts\python.exe'
& $rayPython -m pip install 'ray==2.60.1'
$env:RAY_USAGE_STATS_ENABLED = '0'
& $rayPython -m submission.bonus.ray_shard
```

So sánh multiprocessing `spawn` và bốn Ray actor trên cùng danh sách 6.000 kiện, cùng cách shard và cùng phép SHA-256. Mỗi backend chạy một lượt warmup và ba lượt đo. Thời gian khởi động kết thúc khi đủ bốn worker Ready. Số đo phần xử lý tính cả việc truyền input và nhận kết quả giữa process.

| Backend | Khởi động | Median xử lý | Kiện mất/trùng |
|---|---:|---:|---:|
| Multiprocessing | 0,265 s | 0,944 s | 0/0 |
| Ray | 8,515 s | 0,948 s | 0/0 |

Hai backend cho cùng số kiện trên từng rank. Median xử lý gần nhau trong thí nghiệm này. Ray cần khởi động runtime và actor, nên startup dài hơn. Actor giữ rank và nhận danh sách qua object store. `multiprocessing.Pool` truyền các đối số vào từng job và dùng hàng đợi để báo worker Ready. Lượt đầu vô tình khiến process con import Ray, nên số dùng để so sánh lấy từ lượt sau khi tách import. [Kết quả chính](../../results/bonus/ray_shard.json) · [Lượt đầu](../../results/bonus/ray_shard_initial.json)

Cụm Ray dùng loopback và xác thực mặc định. Nếu terminal bị giới hạn quyền ghi thư mục hồ sơ Windows, lần tạo tệp xác thực đầu tiên có thể báo `Access is denied`. Chạy ở terminal có quyền ghi hồ sơ của mình và giữ tệp xác thực ngoài repo. [Tài liệu xác thực Ray](https://docs.ray.io/en/latest/ray-security/token-auth.html)

## Verification ladder GPU local

```powershell
& .\submission\bonus\local_gpu.ps1
```

Lệnh lưu bằng chứng theo thứ tự driver nhận RTX 2050, `nvcc` nhận Toolkit 12.9, thông tin đăng ký cài Toolkit, phiên bản PyTorch CUDA và phép toán thực thi trên GPU. Phiên bản Toolkit là 12.9. Wheel PyTorch dùng CUDA 12.8. Để yêu cầu điểm tự cài, học viên cần đối chiếu thêm nhật ký hoặc ảnh của lần tự cài phần mềm. [Verification ladder](../../results/bonus/local_gpu_verification.txt) · [Benchmark GPU](../../results/s1/bench_baseline.json)

## YOLOX-tiny

[Thiết lập, benchmark và export ONNX Runtime GPU](../yolox/SETUP-yolox.md)
