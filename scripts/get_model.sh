#!/usr/bin/env bash
# Download / convert detection models (issues #27, #28).
#
# Usage:
#   scripts/get_model.sh edgetpu   # quantized DBNet .tflite for the Coral
#   scripts/get_model.sh xdna2     # DBNet ONNX, quantized for the Ryzen AI NPU
#   scripts/get_model.sh vulkan    # DBNet as ncnn .param/.bin for Vulkan GPUs
#
# Every path prefers a prebuilt artifact; when the conversion tooling is
# installed locally it converts the fp32 ONNX model instead.
set -euo pipefail

REPO_MIRROR="${OCRRASPI_MODEL_MIRROR:-https://github.com/frauhasler/ocrraspi-models/releases/download/v0.1}"
MODEL_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$MODEL_DIR"

get_edgetpu() {
    target="$MODEL_DIR/dbnet_int8_edgetpu.tflite"
    if [ -f "$target" ]; then
        echo "edgetpu model already present: $target"
        return 0
    fi
    echo "downloading $REPO_MIRROR/dbnet_int8_edgetpu.tflite"
    curl -fsSL -o "$target" "$REPO_MIRROR/dbnet_int8_edgetpu.tflite"
}

get_xdna2() {
    target="$MODEL_DIR/dbnet_xdna2.onnx"
    if [ -f "$target" ]; then
        echo "xdna2 model already present: $target"
        return 0
    fi
    if command -v python3 >/dev/null 2>&1 \
       && python3 -c "import vai_q_onnx" >/dev/null 2>&1; then
        # local quantization: fp32 ONNX -> NPU-ready (Ryzen AI SW installed)
        echo "quantizing with vai_q_onnx (needs calibration images in models/calib/)"
        python3 -m vai_q_onnx.quantize \
            --input_model "$MODEL_DIR/dbnet_fp32.onnx" \
            --calibrate --calibration_dataset "$MODEL_DIR/calib" \
            --output_dir "$MODEL_DIR" --quant_format QDQ \
            --target npu_precision_mix_int16
    else
        echo "vai_q_onnx not found, downloading prebuilt artifact"
        curl -fsSL -o "$target" "$REPO_MIRROR/dbnet_xdna2.onnx"
    fi
}

get_vulkan() {
    target="$MODEL_DIR/dbnet_ncnn.param"
    if [ -f "$target" ] && [ -f "$MODEL_DIR/dbnet_ncnn.bin" ]; then
        echo "vulkan model already present: $target"
        return 0
    fi
    src="$MODEL_DIR/dbnet_fp32.onnx"
    if command -v pnnx >/dev/null 2>&1 && [ -f "$src" ]; then
        # modern conversion path: ONNX -> ncnn via pnnx
        echo "converting $src with pnnx"
        (cd "$MODEL_DIR" && pnnx "$src" inputshape=[1,3,736,736])
    elif command -v onnx2ncnn >/dev/null 2>&1 && [ -f "$src" ]; then
        # legacy conversion path
        echo "converting $src with onnx2ncnn"
        onnx2ncnn "$src" "$MODEL_DIR/dbnet_ncnn.param" "$MODEL_DIR/dbnet_ncnn.bin"
    else
        echo "pnnx/onnx2ncnn not found, downloading prebuilt artifact"
        curl -fsSL -o "$MODEL_DIR/dbnet_ncnn.param" "$REPO_MIRROR/dbnet_ncnn.param"
        curl -fsSL -o "$MODEL_DIR/dbnet_ncnn.bin" "$REPO_MIRROR/dbnet_ncnn.bin"
    fi
}

case "${1:-}" in
    edgetpu) get_edgetpu ;;
    xdna2) get_xdna2 ;;
    vulkan) get_vulkan ;;
    *)
        echo "usage: $0 {edgetpu|xdna2|vulkan}" >&2
        exit 1
        ;;
esac
