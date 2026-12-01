param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '../..')
$evidenceDirectory = Join-Path $root 'results/bonus'
New-Item -ItemType Directory -Path $evidenceDirectory -Force | Out-Null
$evidenceFile = Join-Path $evidenceDirectory 'local_gpu_verification.txt'

& {
    'Timestamp'
    Get-Date -Format o
    'NVIDIA GPU, driver and memory'
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
    'CUDA Toolkit compiler'
    nvcc --version
    if ($LASTEXITCODE -ne 0) { throw 'nvcc failed' }
    'Windows installer registration for the CUDA Toolkit'
    Get-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*' -ErrorAction SilentlyContinue |
        Where-Object DisplayName -Match '^NVIDIA CUDA Toolkit' |
        Select-Object DisplayName, DisplayVersion, InstallDate | Format-Table -AutoSize | Out-String
    'PyTorch CUDA verification'
    @'
import sys
import torch
import torchvision

print('Python:', sys.version.split()[0])
print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('PyTorch CUDA:', torch.version.cuda)
print('cuDNN:', torch.backends.cudnn.version())
print('GPU:', torch.cuda.get_device_name(0))
print('Capability:', torch.cuda.get_device_capability(0))
value = (torch.ones(1, device='cuda') + 1).item()
print('CUDA tensor result:', value)
if value != 2.0:
    raise RuntimeError('Unexpected GPU result')
'@ | & $Python -
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch GPU verification failed' }
} | Tee-Object -FilePath $evidenceFile
