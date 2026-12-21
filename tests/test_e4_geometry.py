import unittest

import torch

from experiments.neurips.e4_geometry import (
    SMOKE_AGES,
    SMOKE_SIZES,
    cosine_matrix,
    fit_ridge,
    principal_angles_deg,
    projection_snr,
    run,
)


class E4GeometryTests(unittest.TestCase):
    def test_cosine_matrix_identical_and_orthogonal(self):
        g = torch.Generator().manual_seed(7)
        d = 16
        # Orthonormal vectors
        e0 = torch.zeros(d)
        e0[0] = 1.0
        e1 = torch.zeros(d)
        e1[1] = 1.0
        cos = cosine_matrix([e0, 2.5 * e0, e1])
        self.assertAlmostEqual(cos[0][0], 1.0, places=6)
        self.assertAlmostEqual(cos[0][1], 1.0, places=6)
        self.assertAlmostEqual(cos[0][2], 0.0, places=6)
        self.assertAlmostEqual(cos[1][2], 0.0, places=6)

        # Recovered ridge directions on synthetic data
        sizes = (128, 32, 64)
        total = sum(sizes)
        x_base = torch.randn(total, d, generator=g)
        labels = torch.randint(0, 2, (total,), generator=g)
        y_signed = (labels.double() * 2 - 1).float()
        f0 = x_base + 5.0 * y_signed[:, None] * e0
        f0_copy = x_base + 5.0 * y_signed[:, None] * e0
        f1 = x_base + 5.0 * y_signed[:, None] * e1
        w0, c0, _ = fit_ridge(f0, labels, sizes)
        w0_copy, _, _ = fit_ridge(f0_copy, labels, sizes)
        w1, _, _ = fit_ridge(f1, labels, sizes)
        recovered = cosine_matrix([w0, w0_copy, w1])
        self.assertAlmostEqual(recovered[0][1], 1.0, places=6)
        self.assertLess(abs(recovered[0][2]), 0.15)
        scores = (f0[-sizes[-1]:].double() - c0) @ w0
        self.assertGreater(projection_snr(scores, labels[-sizes[-1]:]), 3.0)

    def test_principal_angles_deg(self):
        d = 12
        eye = torch.eye(d, dtype=torch.float64)
        span_01 = eye[:, [0, 1]]
        span_23 = eye[:, [2, 3]]
        span_02 = eye[:, [0, 2]]

        for a in principal_angles_deg(span_01, span_01):
            self.assertAlmostEqual(a, 0.0, places=5)
        for a in principal_angles_deg(span_01, span_23):
            self.assertAlmostEqual(a, 90.0, places=5)
        mixed = principal_angles_deg(span_01, span_02)
        self.assertAlmostEqual(mixed[0], 0.0, places=5)
        self.assertAlmostEqual(mixed[1], 90.0, places=5)

    def test_smoke_run_schema(self):
        rec = run('binary', 51, 4, 0.003, ages=SMOKE_AGES, sizes=SMOKE_SIZES, smoke=True)
        for field in (
            'seed', 'mode', 'updates', 'lr', 'width', 'params', 'state_bytes',
            'ages', 'sizes', 'split_seeds', 'keys', 'principal_angles_deg',
        ):
            self.assertIn(field, rec)
        self.assertEqual(rec['ages'], list(SMOKE_AGES))
        self.assertEqual(rec['state_bytes'], 768)
        self.assertEqual(set(rec['keys'].keys()), {'0', '1'})
        for key in ('0', '1'):
            k = rec['keys'][key]
            self.assertEqual(len(k['cosine']), 2)
            self.assertEqual(len(k['norms']), 2)
            self.assertEqual(len(k['snr']), 2)
            self.assertEqual(len(k['acc_own']), 2)
            self.assertEqual(len(k['acc_age4']), 2)
        self.assertEqual(len(rec['principal_angles_deg']), 2)
        self.assertEqual(len(rec['principal_angles_deg'][0][1]), 2)


if __name__ == '__main__':
    unittest.main()
