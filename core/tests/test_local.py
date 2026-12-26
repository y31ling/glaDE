"""Small analytic point-lens tests for the differentiable proposal evaluator.

Run with python -m unittest core.tests.test_local or pytest. No glafic binding,
CUDA device, observational file or optimization run is needed.
"""
from __future__ import annotations

from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from core.format import lint_text
from core.format.values import Bounds, Component, Fixed, SharedBounds
from core.micro_audit import Distances, theta_e_point_arcsec
from core.optimize.local import LocalError, LocalEvaluator
from core.optimize.problem import OptProblem


def _double():
    """Analytic double with a nonzero centre offset and a sky x-flip."""
    beta = np.array([0.017, 0.011])
    x = np.r_[beta, 9., 0., 0.]
    dis = Distances.build(.3, .7, -1., .216, .409)
    re = theta_e_point_arcsec(1.e9, dis)
    b = np.linalg.norm(beta)
    rad = (b + np.array([1., -1.]) * np.sqrt(b*b + 4 * re*re)) / 2
    theta = rad[:, None] * beta / b
    mu = 1. / (1. - (re / rad)**4)
    data = (theta * [-1., 1.] + [.01535, .0322]) * 1000
    text = f"""
omega = 0.3
lambda_cosmo = 0.7
weos = -1.
hubble = 0.7
lens_z = 0.216
source_z = 0.409
xmin, ymin = -0.5, -0.5
xmax, ymax = 0.5, 0.5
source_x = {{-0.05, 0.05}}
source_y = {{-0.05, 0.05}}
'pm': (1, 'point', lens_z, {{1.e8, 1.e10}}, {{-0.02, 0.02}}, {{-0.02, 0.02}})
obs_positions_mas_list = {data.tolist()}
obs_magnifications_list = {mu.tolist()}
obs_mag_errors_list = [0.1, 0.2]
obs_pos_sigma_mas_list = [0.8, 1.3]
center_offset_x = 0.01535
center_offset_y = 0.0322
obs_x_flip = True
"""
    cfg, issues = lint_text(text, backend="gpu", with_defaults=True)
    assert not any(i.is_error for i in issues), [str(i) for i in issues]
    return cfg, x, theta, mu


@skipUnless(find_spec("torch"), "requires torch")
class TestLocal(TestCase):
    def setUp(self):
        self.cfg, self.x, self.theta, self.mu = _double()
        self.ev = LocalEvaluator(OptProblem(self.cfg))

    def test_correct_joint_image_rays(self):
        point = self.ev.evaluate_local(self.x)
        rays = np.column_stack((point.positions, point.mu))
        trials = np.tile(self.x, (3, 1))
        trials[:, 0] += [1e-5, 0., -2e-5]
        widths = np.zeros_like(trials)
        widths[:, :2] = .001
        self.ev._chunk = 2
        out = self.ev.match_rays_batch(trials, np.repeat(rays[None], 3, axis=0), widths)
        np.testing.assert_allclose(out, np.tile(self.x, (3, 1)), atol=1.e-9)
        with self.assertRaises(ValueError):
            self.ev.match_rays_batch(trials, rays, widths)

    def test_analytic_roots_and_frame(self):
        point = self.ev.evaluate_local(self.x)
        np.testing.assert_allclose(point.positions, self.theta, atol=1e-10)
        np.testing.assert_allclose(point.mu, self.mu, rtol=1e-7)
        np.testing.assert_allclose(point.residuals, 0., atol=1e-6)
        # Fixed source and a log10 mass use the same local solver.
        self.cfg.source.update(source_x=self.x[0], source_y=self.x[1])
        ev = LocalEvaluator(OptProblem(self.cfg))
        np.testing.assert_allclose(ev.evaluate_local(self.x[2:]).mu, self.mu, rtol=1e-7)

    def test_implicit_jacobian_includes_motion(self):
        x = self.x + [1.e-4, -2.e-4, .003, 3.e-4, -1.e-4]
        r, j, mu = self.ev.residual_jacobian(x, return_mu=True)
        self.assertEqual(j.shape, (6, 5))
        point = self.ev.evaluate_local(x)
        np.testing.assert_allclose(r, point.residuals)
        np.testing.assert_allclose(mu, point.mu)
        for i, dx in enumerate(1.e-7 * np.eye(5)):
            plus = self.ev.evaluate_local(x + dx).residuals
            minus = self.ev.evaluate_local(x - dx).residuals
            np.testing.assert_allclose(j[:, i], (plus-minus) / 2.e-7,
                                       rtol=2.e-5, atol=1.e-5)

    def test_augmented_jacobian_at_infeasible_positions(self):
        p = self.theta + [[1.e-4, -2.e-4], [0., 1.e-4]]
        r, eq, jr, je = self.ev.augmented(self.x, p)
        self.assertEqual(jr.shape, (6, 9))
        self.assertEqual(je.shape, (4, 9))
        self.assertGreater(np.linalg.norm(eq), .01)

        def values(z):
            v, f, g, h = self.ev.augmented(z[:5], z[5:].reshape(2, 2), jac=False)
            self.assertIsNone(g)
            self.assertIsNone(h)
            return np.r_[v, f]

        z = np.r_[self.x, p.ravel()]
        np.testing.assert_allclose(values(z), np.r_[r, eq])
        for i, dz in enumerate(1.e-7 * np.eye(9)):
            fd = (values(z + dz) - values(z - dz)) / 2.e-7
            np.testing.assert_allclose(np.r_[jr[:, i], je[:, i]], fd,
                                       rtol=2.e-5, atol=1.e-5)

    def test_single_image_signed_derivative(self):
        # The negative-parity image distinguishes signed dmu from d|mu|.
        p0 = self.theta[1] + [.0001, .0002]
        pos, mu, grad = self.ev.point_branch(self.x, p0)
        np.testing.assert_allclose(pos, self.theta[1], atol=1.e-10)
        self.assertLess(mu, 0.)
        for i, dx in enumerate(1.e-7 * np.eye(5)):
            _, plus, g = self.ev.point_branch(self.x + dx, p0, jac=False)
            _, minus, _ = self.ev.point_branch(self.x - dx, p0, jac=False)
            self.assertIsNone(g)
            np.testing.assert_allclose(grad[i], (plus-minus) / 2.e-7,
                                       rtol=2.e-5, atol=1.e-5)
        with self.assertRaises(LocalError):
            self.ev.point_branch(self.x, [.49, .49])

    def test_kernel_parameter_derivatives_at_fixed_rays(self):
        # Include the free density-Sersic index: requesting the potential
        # here would incorrectly require differentiating gammainc in n.
        models = [
            ("sie", 3, [118., .002, .0275, .157, 29., .001]),
            ("pert", 3, [.409, .002, .0275, .03, 29., 0., .01]),
            ("pow", 6, [.409, .002, .0275, .157, 29., .3, 2.1]),
            ("sers", 6, [9.9e9, .002, .0275, .298, 112., .3939, 1.058]),
            ("nfw", 5, [1.e9, .002, .0275, .05, 29., 14.]),
            ("anfw", 5, [1.e9, .002, .0275, .05, 29., 14.]),
            ("king", 6, [1.e7, .278, -.0275, .05, 29., .01, 1.3]),
        ]
        pos = np.array([[.281385, -.031773], [-.103485, -.254127]])
        for name, index, values in models:
            with self.subTest(model=name):
                params = [Fixed(v) for v in values]
                value = values[index]
                params[index] = Bounds(.8*value, 1.2*value)
                self.cfg.components = [Component(name, name, Fixed(.216), params, index=1)]
                problem = OptProblem(self.cfg)
                x = np.r_[self.x[:2], np.log10(value) if problem.dims[-1].log else value]
                ev = LocalEvaluator(problem)
                _, _, jr, je = ev.augmented(x, pos)
                dx = np.array([0., 0., 1.e-5])
                rp, fp, _, _ = ev.augmented(x + dx, pos, jac=False)
                rm, fm, _, _ = ev.augmented(x - dx, pos, jac=False)
                fd = np.r_[rp-rm, fp-fm] / 2.e-5
                np.testing.assert_allclose(np.r_[jr[:, 2], je[:, 2]], fd,
                                           rtol=2.e-4, atol=1.e-5)

    def test_source_fit_and_bounds(self):
        start = self.x[None].copy()
        start[0, :2] = 0.
        for inverse in (True, False):
            old, unchanged = self.ev.evaluate_fast(start, fit_source=False, inverse=inverse)
            score, best = self.ev.evaluate_fast(start, inverse=inverse)
            self.assertLess(score[0], old[0])
            np.testing.assert_allclose(best[0], self.x, atol=1e-10)
            np.testing.assert_array_equal(unchanged, start)
        self.cfg.source.update(source_y=.011, source_x=Bounds(-.05, .015))
        ev = LocalEvaluator(OptProblem(self.cfg))
        _, best = ev.evaluate_fast(start[:, [0, 2, 3, 4]])
        self.assertAlmostEqual(best[0, 0], .015)

    def test_singular_seed_isolated_and_batch_polish_descends(self):
        seeds = np.stack((self.x, self.x, self.x))
        seeds[0, 0] += .0004
        seeds[1, :2] = 0.  # Einstein ring
        seeds[2, 0] = np.nan
        r, good = self.ev.evaluate_batch(seeds)
        np.testing.assert_array_equal(good, [True, False, False])
        with self.assertRaises(LocalError):
            self.ev.residual_jacobian(seeds[1])
        result = self.ev.polish_batch(seeds, steps=3)
        np.testing.assert_array_equal(result[1:], seeds[1:])
        new = self.ev.evaluate_local(result[0])
        self.assertLess(new.residuals @ new.residuals, r[0] @ r[0])
        np.testing.assert_array_equal(np.sign(new.mu), np.sign(self.mu))

    def test_oom_retry_and_empty_batch(self):
        seeds = np.stack((self.x, self.x))
        old_gn = self.ev._gn

        def mock_limit(x, steps):
            if len(x) > 1:
                raise RuntimeError("CUDA out of memory")
            return old_gn(x, steps)

        self.ev._chunk = 2
        with patch.object(self.ev, "_gn", mock_limit):
            result = self.ev.polish_batch(seeds, steps=1)
        self.assertEqual(self.ev._chunk, 1)
        np.testing.assert_allclose(result, seeds, atol=1.e-9)
        self.assertEqual(self.ev.evaluate_batch(seeds[:0])[0].shape, (0, 6))

    def test_fixed_field_uses_shared_dimensions_and_restores_on_exit(self):
        # Fixed macro component plus two perturbers sharing a centre coordinate.
        shared = SharedBounds(-.02, .02, "shared_x")
        self.cfg.components[0].params[1] = shared
        self.cfg.components += [
            Component("pm2", "point", Fixed(.216),
                      [Fixed(1.e6), shared, Fixed(.012)], index=2),
            Component("s", "sie", Fixed(.216),
                      [Bounds(80., 140.), Fixed(0.), Fixed(0.)], index=3),
        ]
        ev = LocalEvaluator(OptProblem(self.cfg))
        x = np.r_[self.x, np.log10(100.)]
        xx = np.stack([x, x.copy()])
        xx[1, 3] = .001
        expected, _ = ev.evaluate_fast(xx)
        with ev.fixed_field(x, [3]):
            with patch.object(ev, "_sum", wraps=ev._sum) as calls:
                actual, _ = ev.evaluate_fast(xx)
                self.assertEqual([s[0] for s in calls.call_args.args[1]], ["point", "point"])
            np.testing.assert_allclose(actual, expected, rtol=1e-10)
            xx[0, -1] += .01
            with self.assertRaises(LocalError):
                ev.evaluate_fast(xx)
            # Other evaluators must ignore the cache, even in the same scope.
            r = ev.augmented(xx[0], self.theta, jac=False)[0]
        np.testing.assert_allclose(ev.augmented(xx[0], self.theta, jac=False)[0], r)
        self.assertTrue(np.isfinite(ev.evaluate_fast(xx)[0]).all())

    def test_unsupported(self):
        self.cfg.obs["mag_type"] = "ratio"
        with self.assertRaises(NotImplementedError):
            LocalEvaluator(OptProblem(self.cfg))
        self.cfg.obs["mag_type"] = "abs"
        self.cfg.components[0].type = "serspot"
        with self.assertRaises(NotImplementedError):
            LocalEvaluator(OptProblem(self.cfg))
