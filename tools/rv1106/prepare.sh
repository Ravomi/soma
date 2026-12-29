#!/usr/bin/env bash
# Keep RKNN's older PyTorch in its own environment. All downloads stay under out/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LC_ALL=C
d=out/rv1106
mkdir -p "$d"
case "${1:-core}" in
  core|vision) ;;
  *) echo "Usage: $0 [core|vision]" >&2; exit 2 ;;
esac

fetch() {
  local url=$1 file=$2 sha=$3
  if ! echo "$sha  $file" | sha256sum --check --status 2>/dev/null; then
    curl --fail --location --retry 2 --max-time 180 -o "$file.part" "$url"
    echo "$sha  $file.part" | sha256sum --check
    mv "$file.part" "$file"
  fi
}
base=https://raw.githubusercontent.com/airockchip
api="$base/rknn-toolkit2/v2.3.2/rknpu2/runtime/Linux/librknn_api"
fetch "$api/include/rknn_api.h" "$d/rknn_api.h" c48e11a6f41b451a5fd1e4ad774ea60252d3d94f78bee9b21ea3d21b21deba9a
fetch "$api/armhf-uclibc/librknnmrt.so" "$d/librknnmrt.so" 5dcaf6201a019b24d99bb05560b79a1a53fdf81451b89e0ada541ccf31cd3e84
if [[ ! -x "$d/venv/bin/python" ]]; then uv venv --python 3.11 "$d/venv"; fi
py="$d/venv/bin/python"
uv pip install --python "$py" rknn-toolkit2==2.3.2 torch==2.2.0+cpu \
  numpy==1.26.4 onnx==1.16.2 onnxruntime==1.20.1 opencv-python==4.10.0.84 'setuptools<80' \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

export_core() {
  PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python tools/rv1106/export.py "$d/w$1" "$1"
}
if [[ ${1:-core} == core ]]; then
  for w in 64 128 256 512; do export_core "$w"; done
  "$py" tools/rv1106/convert.py "$d"/w{64,128,256,512}
else
  export_core 128
  mkdir -p "$d/vision/subset"
  cd "$d/vision"
  zoo="$base/rknn_model_zoo/main"
  fetch 'https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/yolov5/yolov5s_relu.onnx' \
    yolov5s_relu.onnx 4811e423a87dfe3bc7a2c872c0b0af0db8385871954f56510a69dd75ffe2d086
  fetch "$zoo/examples/yolov5/model/bus.jpg" bus.jpg fb4914d123d97c440cd127ef0e98d4bdc68cd88e2683657528928b4a34014e16
  fetch "$zoo/datasets/COCO/coco_subset_20.txt" manifest 291aae7a22566fd2efd902ebb668e3077ac9e23d3c00dd5fb416714ed9cbc0db
  while read -r image || [[ -n $image ]]; do
    if [[ ! -s $image ]]; then
      curl --fail --location --retry 2 --max-time 45 -o "$image.part" "$zoo/datasets/COCO/$image"
      mv "$image.part" "$image"
    fi
  done < manifest
  [[ $(sha256sum subset/*.jpg | sha256sum | cut -d' ' -f1) == 2dac877fe7e0b2f35f32e525efab45cbffdda83977d10241ad1ad0589ae0fc16 ]] ||
    { echo 'Unexpected calibration data' >&2; exit 1; }
  case "${2:-640}" in
    640) ;;
    320|448) mkdir -p "../vision$2"; cd "../vision$2" ;;
    *) echo "Expected side 320, 448 or 640" >&2; exit 2 ;;
  esac
  ../venv/bin/python ../../../tools/rv1106/vision.py --side "${2:-640}"
fi
