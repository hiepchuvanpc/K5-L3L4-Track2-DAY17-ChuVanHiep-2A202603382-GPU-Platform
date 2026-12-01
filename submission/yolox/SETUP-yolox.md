# YOLOX-tiny trên RTX 2050

Phép thử dùng Windows 11, Python 3.12.16, PyTorch `2.10.0+cu128` và torchvision `0.25.0+cu128` từ `vinai`. Các gói YOLOX được cài trong môi trường riêng dưới `data/bonus-envs/yolox`.

## Tái lập

Chạy từ root repo. Dùng source YOLOX 0.3.0 và weights upstream 0.1.1rc0. Ảnh `dog.jpg` lấy từ cùng archive với source. [Source 0.3.0](https://github.com/Megvii-BaseDetection/YOLOX/tree/0.3.0) · [Weights 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)

```powershell
conda activate vinai
New-Item -ItemType Directory -Force data/yolox | Out-Null
curl.exe --fail --location --output data/yolox/YOLOX-0.3.0.zip https://codeload.github.com/Megvii-BaseDetection/YOLOX/zip/refs/tags/0.3.0
curl.exe --fail --location --output data/yolox/yolox_tiny.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth
@'
from pathlib import Path
from zipfile import ZipFile

root = Path('data/yolox')
with ZipFile(root / 'YOLOX-0.3.0.zip') as archive:
    for name in archive.namelist():
        relative = name.removeprefix('YOLOX-0.3.0/')
        if relative.startswith(('yolox/', 'tools/', 'exps/default/')) or relative in {
            'assets/dog.jpg', 'requirements.txt', 'README.md', 'LICENSE'
        }:
            archive.extract(name, root)
'@ | python -

python -m venv --system-site-packages data/bonus-envs/yolox
$yoloxPython = '.\data\bonus-envs\yolox\Scripts\python.exe'
& $yoloxPython -m pip install --no-cache-dir `
  'onnxruntime-gpu==1.26.0' 'onnx==1.23.2' 'opencv-python-headless==4.14.0.94' `
  'pycocotools==2.0.11' 'thop==0.1.1.post2209072238'
& $yoloxPython -m submission.yolox.benchmark
```

SHA-256 của weights là `9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0`. SHA-256 của ảnh là `5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866`.

## Lỗi setup đã gặp

- `Expand-Archive` gặp hai đường dẫn Java khác nhau về chữ hoa và chữ thường trong demo Android. Trên Windows, chỉ giải nén các phần cần cho inference và ảnh mẫu như đoạn script trên.
- Pip báo `No matching distribution found` cho `onnxruntime-gpu==1.20.1` trong môi trường Windows Python 3.12. Bản 1.26.0 có wheel phù hợp và thuộc dòng CUDA 12.8/cuDNN 9. [Bảng tương thích ONNX Runtime CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- Lần so sánh đầu có 0,47% phần tử vượt ngưỡng kiểm sai khác. Tắt TF32 ở cả PyTorch và CUDA Execution Provider rồi đo lại. Kết quả PyTorch của lượt đầu được giữ nguyên trong [JSON ban đầu](../../results/bonus/yolox_pytorch_initial.json).

## Phương pháp đo

Mỗi cấu hình dùng ảnh `dog.jpg`, input 416×416, warmup 5 lượt và lấy median của 20 lượt. Batch 4 lặp cùng một ảnh bốn lần để đo throughput. Các mốc tách tiền xử lý CPU, suy luận có truyền dữ liệu CPU–GPU và NMS trên CPU. FP16 được so với FP32 ở cùng batch 1. `channels_last` được so với FP16 batch 1 ở layout mặc định.

Export ONNX dùng opset 17. Phép so PyTorch–ONNX Runtime dùng cùng input FP32, đo sai khác trước NMS và xác nhận CUDA qua provider của các convolution trong profiler. Weights, ONNX và trace profiler nằm dưới `data/yolox/`.

## Kết quả trên ảnh mẫu

| Cấu hình | Tiền xử lý ms | Suy luận và truyền ms | NMS ms | Tổng ms mỗi batch | Ảnh/s |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 batch 1 | 1,60 | 9,37 | 1,42 | 12,36 | 80,93 |
| PyTorch FP32 batch 4 | 5,81 | 21,52 | 4,71 | 32,22 | 124,14 |
| PyTorch FP16 batch 1 | 1,65 | 14,24 | 1,44 | 17,50 | 57,13 |
| PyTorch FP16 `channels_last` batch 1 | 1,76 | 15,90 | 1,60 | 19,35 | 51,67 |
| ONNX Runtime FP32 batch 1 | 2,04 | 7,66 | 1,77 | 11,40 | 87,69 |

Suy luận kèm truyền dữ liệu là mốc lớn nhất ở cả năm cấu hình. FP32 batch 4 tăng throughput khoảng 1,53 lần, với tổng latency mỗi batch tăng từ 12,36 lên 32,22 ms. FP16 và `channels_last` làm batch 1 chậm hơn trong phép thử này.

Profiler đếm **83 convolution chạy qua CUDA Execution Provider**. Sai khác tuyệt đối lớn nhất trước NMS là **0,00294**, và sai khác lớn nhất trên các điểm số là **0,00000566**. Hai backend trả về năm detection trên ảnh mẫu. [Số đo PyTorch](../../results/bonus/yolox_pytorch.json) · [Số đo ONNX Runtime](../../results/bonus/yolox_onnx.json)
