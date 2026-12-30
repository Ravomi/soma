"""Convert one Soma projection per layer, in the isolated RKNN Toolkit environment."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from rknn.api import RKNN


def compile_projection(source, tmp):
    weight = np.load(source)
    w = weight.shape[0]
    shape = [1, w, 1, 1]
    op = helper.make_node('Conv', ['x', 'W'], ['y'], kernel_shape=[1, 1])
    graph = helper.make_graph(
        [op], 'current',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, shape)],
        [numpy_helper.from_array(weight[:, :, None, None], 'W')],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)], ir_version=7)
    onnx.checker.check_model(model)
    onnx.save(model, source.with_suffix('.onnx'))
    rng = np.random.default_rng(123)
    paths = []
    for i in range(32):
        x = rng.standard_normal(shape).astype(np.float32)
        x /= np.sqrt(np.mean(x*x))
        path = tmp / f'{i}.npy'
        np.save(path, x)
        paths.append(str(path))
    dataset = tmp / 'dataset.txt'
    dataset.write_text('\n'.join(paths) + '\n')
    api = RKNN()
    try:
        check(api.config(target_platform='rv1106', quantized_dtype='asymmetric_quantized-8'))
        check(api.load_onnx(model=str(source.with_suffix('.onnx'))))
        check(api.build(do_quantization=True, dataset=str(dataset)))
        check(api.export_rknn(str(source.with_suffix('.rknn'))))
    finally:
        api.release()


def check(status):
    if status != 0:
        raise RuntimeError(f'RKNN returned {status}')


if __name__ == '__main__':
    with TemporaryDirectory() as d:
        for folder in sys.argv[1:]:
            for layer in range(2):
                compile_projection(Path(folder) / f'current{layer}.npy', Path(d))
