"""Prepare Rockchip YOLOv5s-ReLU INT8 and a held-out RGB test frame."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from rknn.api import RKNN

from convert import check


def resized_model(source, side):
    # This particular network resizes feature maps by fixed ratios. Its
    # convolution weights and all internal nodes are independent of input size.
    model = onnx.load(source)
    graph = model.graph
    for tensor, grid in zip([graph.input[0], *graph.output], [side, side//8, side//16, side//32]):
        shape = tensor.type.tensor_type.shape.dim
        shape[2].dim_value = shape[3].dim_value = grid
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, 'resized.onnx')
    return 'resized.onnx'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', type=int, choices=[320, 448, 640], default=640)
    side = parser.parse_args().side
    data = Path('../vision').resolve()
    model = str(data / 'yolov5s_relu.onnx')
    rgb = cv2.cvtColor(cv2.imread(str(data / 'bus.jpg')), cv2.COLOR_BGR2RGB)
    if rgb.shape != (640, 640, 3):
        raise ValueError('Expected the 640x640 Rockchip test frame')
    if side != 640:
        model = resized_model(model, side)
        rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
    rgb.tofile('frame.rgb')
    session = ort.InferenceSession(model, providers=['CPUExecutionProvider'])
    outputs = session.run(None, {'images': rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255})
    # Compare maximum objectness * class probability before NMS on the same image.
    scores = np.zeros(80)
    for output in outputs:
        a = output.reshape(3, 85, -1)
        scores = np.maximum(scores, (a[:, 4:5] * a[:, 5:]).max(axis=(0, 2)))
    print('ONNX person and bus peaks:', scores[[0, 5]])
    Path('reference.txt').write_text(f'{scores[0]} {scores[5]}\n')
    api = RKNN()
    try:
        check(api.config(target_platform='rv1106', mean_values=[[0, 0, 0]],
                         std_values=[[255, 255, 255]]))
        check(api.load_onnx(model=model))
        check(api.build(do_quantization=True, dataset=str(data / 'manifest')))
        check(api.export_rknn('vision.rknn'))
    finally:
        api.release()


if __name__ == '__main__':
    main()
