# Stack GPU của Lab 17

| Tầng | Giá trị đã kiểm tra trên máy lab |
|---|---|
| GPU | NVIDIA GeForce RTX 2050, 4.096 MiB, compute capability 8.6 (`sm_86`) |
| Driver NVIDIA | `610.88` |
| CUDA Toolkit trên Windows | `12.9`, theo `nvcc --version` |
| CUDA của bản build PyTorch | `12.8` |
| cuDNN | `91002` theo PyTorch |
| Framework | PyTorch `2.10.0+cu128`, torchvision `0.25.0+cu128`, Python `3.12.16` |
| Workload | ResNet-18 trên dữ liệu ảnh của lab. PyTorch nhận GPU và benchmark có `valid: true`. |

Nguồn kiểm tra. [Môi trường GPU](../../results/env.json) · [Verification ladder](../../results/bonus/local_gpu_verification.txt) · [Baseline GPU](../../results/s1/bench_baseline.json)

## Hai câu hỏi của đề

1. **Wheel PyTorch đòi CUDA mới hơn mức tương thích của driver.** Lỗi xảy ra ở khâu khởi tạo CUDA giữa runtime của wheel và driver, chẳng hạn `cudaErrorInsufficientDriver`. `nvidia-smi` vẫn có thể thấy card. Kiểm tra `torch.cuda.is_available()` và thử tạo tensor trên GPU để xác minh đường đi qua PyTorch. [Tương thích CUDA và driver](https://docs.nvidia.com/deploy/cuda-compatibility/)
2. **Image chỉ có mã `sm_90`.** `sm_90` là mã máy cho GPU compute capability 9.0. RTX 2050 trong lab có compute capability 8.6, nên CUDA không tìm được kernel tương thích nếu image chỉ chứa mã đó. Cần mã máy phù hợp với `sm_86` hoặc PTX có target và phiên bản được thiết bị, driver hỗ trợ. [Tương thích binary và PTX](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)
