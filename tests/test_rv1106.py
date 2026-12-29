"""CPU-only tests of the boundary between the C step and RV1106 projections."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from tools.rv1106.export import export


@unittest.skipUnless(shutil.which('gcc'), 'gcc required')
class RV1106ExportTest(unittest.TestCase):
    def test_projected_weights_and_hook_match_cpu(self):
        # Inspect the actual C arrays rather than duplicating the quantizer here.
        harness = r"""
#include <stdio.h>
static void project(int l, const float *x, float *y);
#define SOMA_PROJECT_CURRENT project
#include "core.h"

static int calls;
static void project(int l, const float *x, float *y) {
    ++calls;
    soma_matvec_int8(SOMA_CURRENT_WEIGHT_Q[l], SOMA_CURRENT_SCALE[l], x, y);
}
int main(void) {
    SomaCoreState state;
    soma_core_reset(&state);
    float x[SOMA_WIDTH] = {1.f}, y[SOMA_WIDTH];
    soma_core_step(&state, x, y);
    if (calls != SOMA_LAYERS || !isfinite(y[0])) return 1;
    for (int l = 0; l < SOMA_LAYERS; ++l) {
        for (int i = 0; i < SOMA_WIDTH*SOMA_WIDTH; ++i) {
            float w = SOMA_CURRENT_WEIGHT_Q[l][i] * SOMA_CURRENT_SCALE[l][i/SOMA_WIDTH];
            if (fwrite(&w, sizeof(w), 1, stdout) != 1) return 2;
        }
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            export(folder, 64)
            exe = folder / 'probe'
            subprocess.run(['gcc', '-std=c99', '-Werror', '-Wall', '-I', d, '-x', 'c',
                            '-', '-lm', '-o', exe], input=harness, text=True, check=True)
            weights = np.frombuffer(subprocess.check_output([exe]), dtype=np.float32)
            for i, matrix in enumerate(weights.reshape(2, 64, 64)):
                np.testing.assert_array_equal(matrix, np.load(folder / f'current{i}.npy'))
