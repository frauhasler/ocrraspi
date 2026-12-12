# Models

Detection models per accelerator backend. Paths are configured in
`config.yaml` under `models:` (defaults in `ocr_service/config.py`).

| Key | Backend | Format | Default path |
| --- | --- | --- | --- |
| `edgetpu` | Google Coral USB | fully-quantized `.tflite` | `models/dbnet_int8_edgetpu.tflite` |
| `xdna2` | AMD Ryzen AI NPU | quantized `.onnx` | `models/dbnet_xdna2.onnx` |
| `vulkan` | Vulkan GPU (ncnn) | `.param` + `.bin` | `models/dbnet_ncnn.param` |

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

## Vulkan GPU (ncnn) conversion pipeline (issue #28)

Target hardware: any GPU with a Vulkan driver - discrete GPUs on AMD64 and
the Raspberry Pi 4/5 V3D driver (Mesa). Prerequisites: `libvulkan1` plus the
platform driver (`mesa-vulkan-drivers` on Debian/Ubuntu; `vulkan-tools` for
`vulkaninfo` debugging), and the `ncnn` python wheel with Vulkan support.

1. **Source model**: the same cleaned fp32 DBNet ONNX as for XDNA2 (step 1-3
   above) - one export, every backend.
2. **ONNX -> ncnn**: modern path uses `pnnx`:
   ```bash
   pnnx dbnet.onnx inputshape=[1,3,736,736] \
       && pnnx dbnet_ncnn.param dbnet_ncnn.bin
   ```
   The legacy alternative is `onnx2ncnn dbnet.onnx dbnet_ncnn.param dbnet_ncnn.bin`.
3. **Blob names**: rename the input/output blobs to `input` / `prob` with
   `tools/ncnn2table`-style editors or `sed` on the `.param` header lines -
   the backend addresses them by these names.
4. **Optional fp16 storage**: `ncnnoptimize dbnet_ncnn.param dbnet_ncnn.bin \
       dbnet_fp16.param dbnet_fp16.bin 0 1` halves the weights; the Vulkan
   path benefits on bandwidth-limited devices like the Pi.
5. **Validate on CPU** (`opt.use_vulkan_compute = False`) before comparing
   the GPU result against the Edge TPU model on the same pages.

Performance expectations: on a Pi 5 the V3D Vulkan path roughly matches the
CPU backend for tiny DBNet inputs but pulls ahead with growing input sizes;
discrete GPUs are far ahead of both. Measure with `benchmark: true` in the
service and pick `accelerator` accordingly.

`scripts/get_model.sh vulkan` converts locally when `pnnx`/`onnx2ncnn` is
available and downloads the finished artifact otherwise.
