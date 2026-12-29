import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from export_soma_c import export_soma_core_to_c, format_budget_summary
from model.model_soma_core import SomaCore, SomaCoreConfig


HARNESS_TEMPLATE = r"""
#include <stdio.h>
#include "soma_core.h"

int main(void) {
    SomaCoreState state;
    soma_core_reset(&state);

    int steps = 0;
    if (scanf("%d", &steps) != 1) {
        return 1;
    }
    printf("STATE_BYTES %zu\n", sizeof(SomaCoreState));

    float x_in[SOMA_WIDTH];
    float y_out[SOMA_WIDTH];
    for (int t = 0; t < steps; ++t) {
        for (int i = 0; i < SOMA_WIDTH; ++i) {
            if (scanf("%f", &x_in[i]) != 1) {
                return 2;
            }
        }
        soma_core_step(&state, x_in, y_out);
        for (int i = 0; i < SOMA_WIDTH; ++i) {
            if (i > 0) putchar(' ');
            printf("%.9g", y_out[i]);
        }
        putchar('\n');
    }
    return 0;
}
"""


@unittest.skipIf(shutil.which('gcc') is None, 'gcc not available')
class TestExportSomaC(unittest.TestCase):
    def _run_export_and_compare(
        self,
        *,
        seed: int,
        dynamic_decay: bool,
        hard_sigmoid: bool,
        voltage_clamp: float | None = 4.0,
        quantize_int8: bool = False,
        sigmoid_lut: bool = False,
        max_diff_tol: float = 1e-4,
        width: int = 8,
        layers: int = 2,
        steps: int = 12,
    ) -> tuple[float, dict]:
        torch.manual_seed(seed)
        cfg = SomaCoreConfig(
            width=width,
            num_hidden_layers=layers,
            dynamic_decay=dynamic_decay,
            hard_sigmoid=hard_sigmoid,
            voltage_clamp=voltage_clamp,
        )
        core = SomaCore(cfg).eval()

        # Perturb default-constant weights so every branch is exercised.
        with torch.no_grad():
            for layer in core.layers:
                layer.norm.weight.copy_(torch.empty(width).uniform_(0.5, 1.5))
                if layer.decay_proj is not None:
                    layer.decay_proj.weight.copy_(torch.randn(width, width) * 0.25)
            core.norm.weight.copy_(torch.empty(width).uniform_(0.5, 1.5))

        x = torch.randn(1, steps, width) * 1.5

        # PyTorch streaming reference (dequantized if quantize_int8 to verify exact kernel math)
        ref_core = core
        if quantize_int8:
            import copy
            from export_soma_c import _quantize_rows_int8
            ref_core = copy.deepcopy(core)
            with torch.no_grad():
                for layer in ref_core.layers:
                    for lin in (layer.current, layer.recurrent, layer.readout):
                        q, s = _quantize_rows_int8(lin.weight)
                        q_t = torch.tensor(q, dtype=torch.float32).view_as(lin.weight)
                        s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(1)
                        lin.weight.copy_(q_t * s_t)
                    if layer.decay_proj is not None:
                        q, s = _quantize_rows_int8(layer.decay_proj.weight)
                        q_t = torch.tensor(q, dtype=torch.float32).view_as(layer.decay_proj.weight)
                        s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(1)
                        layer.decay_proj.weight.copy_(q_t * s_t)

        py_state = None
        py_outputs = []
        with torch.no_grad():
            for t in range(steps):
                y_t, py_state, _ = ref_core(x[:, t:t + 1], py_state)
                py_outputs.append(y_t.squeeze(0).squeeze(0))
        py_mat = torch.stack(py_outputs, dim=0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            header_path = tmp_dir / 'soma_core.h'
            harness_path = tmp_dir / 'harness.c'
            binary_path = tmp_dir / 'harness'

            header_src, budget = export_soma_core_to_c(
                core,
                header_path,
                quantize_int8=quantize_int8,
                sigmoid_lut=sigmoid_lut,
            )
            self.assertNotIn('malloc(', header_src)
            self.assertNotIn('calloc(', header_src)
            self.assertNotIn('realloc(', header_src)
            self.assertIn('SOMA_WIDTH', header_src)
            self.assertIn('SOMA_LAYERS', header_src)
            self.assertIn('SOMA_DYNAMIC_DECAY', header_src)
            self.assertIn('SOMA_HARD_SIGMOID', header_src)
            self.assertIn('SOMA_SIGMOID_LUT', header_src)
            self.assertIn('SOMA_VOLTAGE_CLAMP', header_src)
            self.assertIn('uint8_t spikes[SOMA_LAYERS][SOMA_WIDTH];', header_src)
            if dynamic_decay:
                self.assertIn('SOMA_DECAY_LOGIT', header_src)
                self.assertNotIn('SOMA_STATIC_DECAY', header_src)
                if sigmoid_lut:
                    self.assertNotIn('expf(', header_src)
                    self.assertIn('SOMA_SIGMOID_LUT_TABLE', header_src)
            else:
                self.assertIn('SOMA_STATIC_DECAY', header_src)
                self.assertNotIn('SOMA_DECAY_LOGIT', header_src)
                self.assertNotIn('SOMA_SIGMOID_LUT_TABLE', header_src)
                self.assertNotIn('expf(', header_src)
                self.assertEqual(budget['lut_bytes'], 0)
            if quantize_int8:
                self.assertIn('int8_t', header_src)
                self.assertIn('if (spikes[j] != 0u) acc += (int32_t)row[j];', header_src)
                self.assertIn('soma_matvec_int8_sparse(SOMA_RECURRENT_WEIGHT_Q[l]', header_src)
                self.assertIn('soma_matvec_int8_sparse(SOMA_READOUT_WEIGHT_Q[l]', header_src)
            else:
                self.assertIn('if (spikes[j] != 0u) acc += row[j];', header_src)
                self.assertIn('soma_matvec_sparse(SOMA_RECURRENT_WEIGHT[l]', header_src)
                self.assertIn('soma_matvec_sparse(SOMA_READOUT_WEIGHT[l]', header_src)
            self.assertIn('RV1106 CPU', format_budget_summary(budget))
            self.assertIn('SOMA_PROJECT_CURRENT(l, normed, current)', header_src)

            # Verify budget matches exact static array bytes.
            n_mats = 4 if dynamic_decay else 3
            vec_bytes = (layers * (2 * width + 2) + width) * 4
            expected_fp32_bytes = layers * n_mats * (width * width * 4) + vec_bytes
            expected_int8_bytes = layers * n_mats * (width * width + width * 4) + vec_bytes
            self.assertEqual(budget['fp32_weight_bytes'], expected_fp32_bytes)
            self.assertEqual(budget['int8_weight_bytes'], expected_int8_bytes)

            harness_path.write_text(HARNESS_TEMPLATE, encoding='utf-8')
            compile_res = subprocess.run(
                [
                    'gcc',
                    '-std=c99',
                    '-O2',
                    '-Wall',
                    '-Wextra',
                    '-Werror',
                    str(harness_path),
                    '-lm',
                    '-o',
                    str(binary_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                msg=f'gcc failed:\nstdout:\n{compile_res.stdout}\nstderr:\n{compile_res.stderr}',
            )

            stdin_lines = [str(steps)]
            for t in range(steps):
                stdin_lines.append(' '.join(f'{v:.9g}' for v in x[0, t].tolist()))
            run_res = subprocess.run(
                [str(binary_path)],
                input='\n'.join(stdin_lines) + '\n',
                capture_output=True,
                text=True,
                check=True,
            )

        out_lines = [line.strip() for line in run_res.stdout.splitlines() if line.strip()]
        self.assertEqual(len(out_lines), steps + 1)
        header_line = out_lines[0].split()
        self.assertEqual(header_line[0], 'STATE_BYTES')
        c_state_bytes = int(header_line[1])
        self.assertEqual(c_state_bytes, budget['state_ram_bytes'])
        self.assertEqual(budget['fp32_state_bytes'], core.state_bytes(4))

        c_rows = [[float(tok) for tok in line.split()] for line in out_lines[1:]]
        c_mat = torch.tensor(c_rows, dtype=torch.float32)
        max_diff = (c_mat - py_mat).abs().max().item()
        self.assertLess(
            max_diff,
            max_diff_tol,
            msg=f'Max abs diff {max_diff:.6e} exceeded {max_diff_tol}',
        )
        return max_diff, budget

    def test_dynamic_decay_hard_sigmoid(self):
        self._run_export_and_compare(
            seed=7,
            dynamic_decay=True,
            hard_sigmoid=True,
            voltage_clamp=4.0,
        )

    def test_static_decay_standard_sigmoid(self):
        self._run_export_and_compare(
            seed=11,
            dynamic_decay=False,
            hard_sigmoid=False,
            voltage_clamp=4.0,
            max_diff_tol=1e-5,
        )

    def test_no_voltage_clamp(self):
        self._run_export_and_compare(
            seed=19,
            dynamic_decay=True,
            hard_sigmoid=False,
            voltage_clamp=None,
        )

    def test_int8_static_decay_hard_sigmoid(self):
        self._run_export_and_compare(
            seed=23,
            dynamic_decay=False,
            hard_sigmoid=True,
            voltage_clamp=4.0,
            quantize_int8=True,
            max_diff_tol=1e-5,
        )

    def test_static_decay_ignores_sigmoid_lut_exact(self):
        self._run_export_and_compare(
            seed=29,
            dynamic_decay=False,
            hard_sigmoid=False,
            voltage_clamp=4.0,
            sigmoid_lut=True,
            max_diff_tol=1e-5,
        )

    def test_int8_static_decay_ignores_sigmoid_lut_exact(self):
        self._run_export_and_compare(
            seed=31,
            dynamic_decay=False,
            hard_sigmoid=False,
            voltage_clamp=4.0,
            quantize_int8=True,
            sigmoid_lut=True,
            max_diff_tol=1e-5,
        )

    def test_dynamic_decay_sigmoid_lut(self):
        self._run_export_and_compare(
            seed=37,
            dynamic_decay=True,
            hard_sigmoid=False,
            voltage_clamp=4.0,
            sigmoid_lut=True,
            max_diff_tol=5e-3,
        )

    def test_odd_width_state_padding_budget(self):
        self._run_export_and_compare(
            seed=41,
            dynamic_decay=False,
            hard_sigmoid=True,
            voltage_clamp=4.0,
            width=7,
            layers=1,
            max_diff_tol=1e-5,
        )


if __name__ == '__main__':
    unittest.main()
