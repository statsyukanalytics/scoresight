"""Export ScoreboardLayoutNet and ScoreboardOcrNet checkpoints to pure ONNX for T4/CPU workers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.scoreboard.models_torch import ScoreboardLayoutNet, ScoreboardOcrNet  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_models(src_dir: Path, dest_dir: Path) -> dict:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    # 1. Export ScoreboardLayoutNet (batch=1 + dynamic_axes)
    layout_pt = src_dir / "scoreboard_layout.pt"
    layout_onnx = dest_dir / "scoreboard_layout.onnx"
    layout_net = ScoreboardLayoutNet().eval()
    l_ckpt = torch.load(str(layout_pt), map_location="cpu", weights_only=True)
    layout_net.load_state_dict(
        l_ckpt["model_state_dict"] if "model_state_dict" in l_ckpt else l_ckpt,
        strict=True,
    )

    dummy_frame = torch.rand(1, 3, 360, 640, dtype=torch.float32)
    torch.onnx.export(
        layout_net,
        (dummy_frame,),
        str(layout_onnx),
        input_names=["frames_bgr"],
        output_names=["heatmap_logits", "wh", "offset"],
        dynamic_axes={
            "frames_bgr": {0: "batch"},
            "heatmap_logits": {0: "batch"},
            "wh": {0: "batch"},
            "offset": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(layout_onnx)))

    # 2. Export ScoreboardOcrNet (batch=1 + explicit dynamic GRU h0 + dynamic_axes)
    ocr_pt = src_dir / "scoreboard_ocr.pt"
    ocr_onnx = dest_dir / "scoreboard_ocr.onnx"
    ocr_net = ScoreboardOcrNet().eval()
    o_ckpt = torch.load(str(ocr_pt), map_location="cpu", weights_only=True)
    ocr_net.load_state_dict(
        o_ckpt["model_state_dict"] if "model_state_dict" in o_ckpt else o_ckpt,
        strict=True,
    )

    dummy_clk = torch.rand(1, 3, 32, 96, dtype=torch.float32)
    dummy_per = torch.rand(1, 3, 32, 96, dtype=torch.float32)
    torch.onnx.export(
        ocr_net,
        (dummy_clk, dummy_per),
        str(ocr_onnx),
        input_names=["clock_bgr", "period_bgr"],
        output_names=[
            "clock_ctc",
            "period_ctc",
            "period_cls",
            "clock_valid",
            "joint_valid",
        ],
        dynamic_axes={
            "clock_bgr": {0: "batch"},
            "period_bgr": {0: "batch"},
            "clock_ctc": {0: "batch"},
            "period_ctc": {0: "batch"},
            "period_cls": {0: "batch"},
            "clock_valid": {0: "batch"},
            "joint_valid": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(ocr_onnx)))

    # 3. Also test FP16 ONNX conversion if onnxruntime.transformers.float16 is available
    fp16_benchmarks = {}
    ocr_fp16_onnx = dest_dir / "scoreboard_ocr_fp16.onnx"
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16

        m_fp32 = onnx.load(str(ocr_onnx))
        m_fp16 = convert_float_to_float16(m_fp32, keep_io_types=True)
        onnx.save(m_fp16, str(ocr_fp16_onnx))
        fp16_benchmarks["fp16_exported"] = True
    except Exception as exc:
        fp16_benchmarks["fp16_exported"] = False
        fp16_benchmarks["reason"] = str(exc)

    # 4. Verify dynamic batch sizes [1, 2, 13, 64, 128] on CUDA and CPU providers + benchmark FP32 vs FP16
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    cuda_prov = [
        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
        "CPUExecutionProvider",
    ]
    l_sess = ort.InferenceSession(str(layout_onnx), opts, providers=cuda_prov)
    o_sess = ort.InferenceSession(str(ocr_onnx), opts, providers=cuda_prov)

    max_layout_diff = 0.0
    max_ocr_diff = 0.0
    for bsz in (1, 2, 13, 64, 128):
        x_l = np.random.RandomState(bsz).rand(bsz, 3, 360, 640).astype(np.float32)
        with torch.no_grad():
            pt_l = [t.numpy() for t in layout_net(torch.from_numpy(x_l))]
        ort_l = l_sess.run(None, {"frames_bgr": x_l})
        max_layout_diff = max(
            max_layout_diff,
            max(float(np.max(np.abs(a - b))) for a, b in zip(pt_l, ort_l)),
        )

        x_c = np.random.RandomState(bsz + 100).rand(bsz, 3, 32, 96).astype(np.float32)
        x_p = np.random.RandomState(bsz + 200).rand(bsz, 3, 32, 96).astype(np.float32)
        with torch.no_grad():
            pt_o = [
                t.numpy() for t in ocr_net(torch.from_numpy(x_c), torch.from_numpy(x_p))
            ]
        ort_o = o_sess.run(None, {"clock_bgr": x_c, "period_bgr": x_p})
        max_ocr_diff = max(
            max_ocr_diff, max(float(np.max(np.abs(a - b))) for a, b in zip(pt_o, ort_o))
        )

    # Benchmark batch=64 speed FP32 vs FP16 ONNX on CUDA
    xc64 = np.random.RandomState(7).rand(64, 3, 32, 96).astype(np.float32)
    xp64 = np.random.RandomState(8).rand(64, 3, 32, 96).astype(np.float32)
    for _ in range(15):
        o_sess.run(None, {"clock_bgr": xc64, "period_bgr": xp64})
    t0 = time.perf_counter()
    for _ in range(200):
        o_sess.run(None, {"clock_bgr": xc64, "period_bgr": xp64})
    fp32_ms = (time.perf_counter() - t0) / 200.0 * 1000.0

    if ocr_fp16_onnx.exists():
        o16_sess = ort.InferenceSession(str(ocr_fp16_onnx), opts, providers=cuda_prov)
        out16 = o16_sess.run(None, {"clock_bgr": xc64, "period_bgr": xp64})
        out32 = o_sess.run(None, {"clock_bgr": xc64, "period_bgr": xp64})
        fp16_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(out32, out16))
        for _ in range(15):
            o16_sess.run(None, {"clock_bgr": xc64, "period_bgr": xp64})
        t0 = time.perf_counter()
        for _ in range(200):
            o16_sess.run(None, {"clock_bgr": xc64, "period_bgr": xp64})
        fp16_ms = (time.perf_counter() - t0) / 200.0 * 1000.0
        fp16_benchmarks.update(
            {
                "fp32_ms_batch64": round(fp32_ms, 3),
                "fp16_ms_batch64": round(fp16_ms, 3),
                "fp16_max_logit_diff": round(fp16_diff, 4),
                "fp16_bytes": ocr_fp16_onnx.stat().st_size,
            }
        )
        # Remove exploratory fp16 copy unless chosen; keep directory clean until decided
        ocr_fp16_onnx.unlink()

    manifest = {
        "schema_version": 1,
        "layout_model": {
            "filename": layout_onnx.name,
            "sha256": sha256_file(layout_onnx),
            "size_bytes": layout_onnx.stat().st_size,
            "max_abs_diff_vs_pytorch": round(max_layout_diff, 6),
        },
        "ocr_model": {
            "filename": ocr_onnx.name,
            "sha256": sha256_file(ocr_onnx),
            "size_bytes": ocr_onnx.stat().st_size,
            "max_abs_diff_vs_pytorch": round(max_ocr_diff, 6),
            "fp32_ms_batch64_rtx4060": round(fp32_ms, 3),
            "calibration": o_ckpt.get("calibration", {}),
        },
        "thresholds": {
            "accept_conf": 0.82,
            "valid_prob": 0.88,
            "blank_valid_max": 0.05,
            "blank_cls_min": 0.93,
        },
        "fp16_experiment": fp16_benchmarks,
    }
    (dest_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", type=Path, default=ROOT / "output" / "multiclock")
    ap.add_argument(
        "--dest-dir",
        type=Path,
        default=ROOT / "studio" / "scoreboard" / "models" / "dedicated",
    )
    args = ap.parse_args()
    export_models(args.source_dir, args.dest_dir)


if __name__ == "__main__":
    main()
