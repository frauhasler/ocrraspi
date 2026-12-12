#!/usr/bin/env bash
# Download / convert detection models (issue #27).
#
# Usage:
#   scripts/get_model.sh edgetpu   # quantized DBNet .tflite for the Coral
#   scripts/get_model.sh xdna2     # DBNet ONNX, quantized for the Ryzen AI NPU
#
# The XDNA2 path prefers a prebuilt artifact; when vai_q_onnx (Ryzen AI SW)
# is available, it converts an fp32 ONNX model locally instead.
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

case "${1:-}" in
    edgetpu) get_edgetpu ;;
    xdna2) get_xdna2 ;;
    *)
        echo "usage: $0 {edgetpu|xdna2}" >&2
        exit 1
        ;;
esac
