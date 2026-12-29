#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=out/rv1106
width=${1:-128}

case "$width" in
  vision)
    arg=${2:-640}
    case "$arg" in
      640) folder=vision ;;
      320|448) folder=vision$arg ;;
      *) echo "Expected side 320, 448 or 640" >&2; exit 2 ;;
    esac
    header="$d/w128"
    source=vision.c
    files=(vision.rknn reference.txt frame.rgb)
    ;;
  64|128|256|512)
    arg=${2:-1000}
    [[ $arg =~ ^[1-9][0-9]{0,4}$ ]] || exit 2
    folder="w$width"
    header="$d/$folder"
    source=bench.c
    files=(current0.rknn current1.rknn)
    ;;
  *) echo "Usage: $0 {64|128|256|512} [steps] or $0 vision [side]" >&2; exit 2 ;;
esac
dir="$d/$folder"
cc=${CC_RV1106:-../../RV1106/sdk/luckfox-pico/tools/linux/toolchain/arm-rockchip830-linux-uclibcgnueabihf/bin/arm-rockchip830-linux-uclibcgnueabihf-gcc}
"$cc" -std=c99 -O3 -mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard -s \
  -Wall -Wextra -Werror -I"$header" -isystem "$d" "tools/rv1106/$source" -L"$d" -lrknnmrt -lm -lrt -lpthread -o "$dir/bench"
result=$(mktemp "$dir/results.XXXXXX")
trap 'unlink "$result" 2>/dev/null || true' EXIT
tar -C "$d" -cf - librknnmrt.so -C "$folder" bench "${files[@]}" |
  ssh -T -o BatchMode=yes -o ConnectTimeout=8 "${RV_HOST:-kunrv}" '
    set -eu
    test -c /dev/rknpu || { echo "No /dev/rknpu" >&2; exit 1; }
    dir=$(mktemp -d /tmp/soma-rv.XXXXXX)
    trap '\''cd /; rm -r "$dir"'\'' EXIT
    cd "$dir"
    tar xf -
    LD_LIBRARY_PATH="$PWD" ./bench '"$arg" |
  tee "$result"
mv "$result" "$dir/results.jsonl"
trap - EXIT
