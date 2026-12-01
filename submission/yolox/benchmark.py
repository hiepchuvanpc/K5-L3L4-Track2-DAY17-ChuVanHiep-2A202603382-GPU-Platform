"""Local YOLOX-tiny benchmark using the lab's upstream source, weights and sample."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lab.common import DATA, RESULTS, fingerprint, now, sha256_file, write_json

ASSETS = DATA / "yolox"
SOURCE = ASSETS / "YOLOX-0.3.0"


def measure(run, preprocess, postprocess, image, batch, warmup, repeats):
    measurements = {key: [] for key in ("preprocessing_ms", "inference_ms", "nms_ms", "total_ms")}
    for iteration in range(warmup + repeats):
        start = time.perf_counter()
        inputs = np.stack([preprocess(image) for _ in range(batch)])
        ready = time.perf_counter()
        prediction = run(inputs)
        inferred = time.perf_counter()
        detections = postprocess(torch.from_numpy(prediction.copy()), 80, 0.25, 0.45)
        finished = time.perf_counter()
        if iteration >= warmup:
            for key, seconds in zip(measurements, (ready-start, inferred-ready, finished-inferred, finished-start)):
                measurements[key].append(seconds * 1000)
    medians = {key: statistics.median(values) for key, values in measurements.items()}
    return {
        "batch": batch, "median_ms": medians, "samples_ms": measurements,
        "images_per_second": batch * 1000 / medians["total_ms"],
        "detections_per_image": [0 if row is None else len(row) for row in detections],
    }


def make_torch_runner(model, *, fp16=False, channels_last=False):
    @torch.inference_mode()
    def run(inputs):
        images = torch.from_numpy(inputs).cuda()
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            prediction = model(images)
        output = prediction.float().cpu().numpy()
        torch.cuda.synchronize()
        return output

    return run


def export_and_verify(model, pixels, torch_runner):
    import onnx
    import onnxruntime as ort

    onnx_path = ASSETS / "yolox_tiny.onnx"
    torch.onnx.export(model, (torch.from_numpy(pixels).cuda(),), str(onnx_path), dynamo=False,
                      input_names=["images"], output_names=["predictions"], opset_version=17)
    onnx.checker.check_model(str(onnx_path))
    profiling = ort.SessionOptions()
    profiling.enable_profiling = True
    profiling.profile_file_prefix = str(ASSETS / "onnx_profile")
    providers = [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"]
    profiled_session = ort.InferenceSession(str(onnx_path), sess_options=profiling, providers=providers)
    profiled_session.disable_fallback()
    if "CUDAExecutionProvider" not in profiled_session.get_providers():
        raise RuntimeError(f"CUDA provider unavailable: {profiled_session.get_providers()}")
    observed = profiled_session.run(None, {"images": pixels})[0]
    profile_path = Path(profiled_session.end_profiling())
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    gpu_convolutions = sum(
        event.get("args", {}).get("provider") == "CUDAExecutionProvider"
        and "Conv" in event.get("args", {}).get("op_name", "")
        for event in events
    )
    if not gpu_convolutions:
        raise RuntimeError("ONNX Runtime profiling did not observe convolution on CUDA")
    del profiled_session

    reference = torch_runner(pixels)
    np.testing.assert_allclose(observed, reference, rtol=1e-3, atol=2e-2)
    difference = np.abs(observed - reference)
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    session.disable_fallback()
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA provider unavailable for timed inference")

    def run(inputs):
        return session.run(None, {"images": inputs})[0]

    return run, {
        "version": ort.__version__, "providers": session.get_providers(),
        "profiled_cuda_convolutions": gpu_convolutions,
        "output_shape": list(reference.shape), "max_absolute_difference": float(difference.max()),
        "mean_absolute_difference": float(difference.mean()),
        "score_max_absolute_difference": float(difference[..., 4:].max()),
        "opset": 17, "sha256": sha256_file(onnx_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--skip-onnx", action="store_true")
    args = parser.parse_args()
    if args.batch < 2 or args.warmup < 1 or args.repeats < 1:
        parser.error("Batch must be at least two and warmup/repeats must be positive")
    if not torch.cuda.is_available():
        parser.error("YOLOX GPU benchmark requires CUDA")
    sys.path.insert(0, str(SOURCE))
    from yolox.data.data_augment import ValTransform
    from yolox.exp import get_exp
    from yolox.utils import postprocess

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    exp = get_exp(str(SOURCE / "exps" / "default" / "yolox_tiny.py"), None)
    image_path = SOURCE / "assets" / "dog.jpg"
    weights = ASSETS / "yolox_tiny.pth"
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read {image_path}")
    model = exp.get_model()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.eval().cuda()
    transform = ValTransform(legacy=False)

    def preprocess(image):
        return transform(image, None, exp.test_size)[0]

    fp32 = make_torch_runner(model)
    fp16 = make_torch_runner(model, fp16=True)
    channels_last = make_torch_runner(copy.deepcopy(model).to(memory_format=torch.channels_last),
                                      fp16=True, channels_last=True)
    configs = [
        ("fp32_batch_1", fp32, 1), (f"fp32_batch_{args.batch}", fp32, args.batch),
        ("fp16_batch_1", fp16, 1), ("fp16_channels_last_batch_1", channels_last, 1),
    ]
    rows = {}
    for name, runner, batch in configs:
        rows[name] = measure(runner, preprocess, postprocess, image, batch, args.warmup, args.repeats)
    if not any(rows["fp32_batch_1"]["detections_per_image"]):
        raise RuntimeError("Expected detections on the upstream sample image")

    evidence = {
        "time": now(), "fingerprint": fingerprint(), "source_tag": "0.3.0",
        "image_sha256": sha256_file(image_path), "weights_sha256": sha256_file(weights),
        "opencv": cv2.__version__, "torchvision": importlib.metadata.version("torchvision"),
        "input_size": list(exp.test_size), "warmup": args.warmup, "repeats": args.repeats,
        "tf32_enabled": False,
        "cases": rows,
    }
    output_dir = RESULTS / "bonus"
    print(write_json(output_dir / "yolox_pytorch.json", evidence))
    if not args.skip_onnx:
        ort_runner, onnx_evidence = export_and_verify(model, preprocess(image)[None, ...], fp32)
        output = measure(ort_runner, preprocess, postprocess, image, 1, args.warmup, args.repeats)
        print(write_json(output_dir / "yolox_onnx.json", {
            "time": now(), "fingerprint": fingerprint(), "warmup": args.warmup, "repeats": args.repeats,
            "tf32_enabled": False,
            "pytorch_fp32_batch_1": rows["fp32_batch_1"], "onnx_fp32_batch_1": output,
            **onnx_evidence,
        }))


if __name__ == "__main__":
    main()
