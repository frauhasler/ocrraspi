# Models

Detection models per accelerator backend. Paths are configured in
`config.yaml` under `models:` (defaults in `ocr_service/config.py`).

| Key | Backend | Format | Default path |
| --- | --- | --- | --- |
| `edgetpu` | Google Coral USB | fully-quantized `.tflite` | `models/dbnet_int8_edgetpu.tflite` |
| `xdna2` | AMD Ryzen AI NPU | quantized `.onnx` | `models/dbnet_xdna2.onnx` |
| `vulkan` | Vulkan GPU (ncnn) | `.param`/`.bin` | issue #28 |

## XDNA2 (Ryzen AI NPU) conversion pipeline (issue #27)

Target hardware: Ryzen AI 300 (XDNA2) / Ryzen 7000-8000 with NPU, with the
[Ryzen AI SW](https://github.com/amd/RyzenAI-SW) stack installed
(`onnxruntime-vitisai` wheels, `/dev/accel` present).

1. **Source model**: PaddleOCR DBNet text detector (MobileNetV3 backbone).
2. **Paddle -> ONNX**: `paddle2onnx --model_dir ch_PP-OCRv3_det ...` or export
   via `paddle2onnx` from a trained inference model.
3. **ONNX cleanup**: `onnxslim` / `onnxsim` to fold constants and fix shapes.
4. **NPU quantization**: `vai_q_onnx` from the Ryzen AI SW (VoE path) with a
   small calibration set of document crops:
   ```bash
   python -m vai_q_onnx.quantize --input_model dbnet.onnx \
       --calibrate --calibration_dataset ../../calib/ --output_dir . \
       --quant_format QDQ --target npu_precision_mix_int16
   ```
   XDNA2 supports int16/fp16 mixed precision; int8 also works but is less
   accurate for the DBNet probability head.
5. **Validate on CPU first** (`CPUExecutionProvider`), then on the NPU, and
   compare region output against the Edge TPU model on the same pages.

`scripts/get_model.sh xdna2` automates steps 2-4 when the tooling is
available and just downloads the finished artifact otherwise.
