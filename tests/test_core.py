import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optloop_lab.core import (  # noqa: E402
    Model, Params, analytic_grid, exhaustive, greedy_insert,
    greedy_loop_upgrade, online_exit, pareto_dp, pick, profile_tables,
    spearman, threshold_cache, uniform_loop, uniform_skip, variance_shares,
)


class TestModel(unittest.TestCase):
    def setUp(self):
        self.m = Model()

    def test_cost_model(self):
        self.assertEqual(self.m.cost(0), 0.0)
        self.assertAlmostEqual(self.m.cost(4), 1.0)
        self.assertAlmostEqual(self.m.cost(1), 0.376 + 0.624 / 4)
        self.assertAlmostEqual(self.m.cost(2, c_fix=0.0), 0.5)

    def test_ushape_sensitivity(self):
        self.assertGreater(self.m.eact[2][1], 3 * self.m.eact[50][1])
        self.assertGreater(self.m.eact[98][1], 3 * self.m.eact[50][1])

    def test_nonconvex_gains(self):
        g = Params().gains
        self.assertLess(g[2] - g[3], g[3] - g[4])  # convexity violated

    def test_cache_error_grows_with_lag_middle(self):
        errs = [self.m.ecache(50, lag, 4) for lag in (1, 2, 3, 6)]
        self.assertEqual(errs, sorted(errs))

    def test_cache_error_includes_anchor_truncation(self):
        self.assertGreater(self.m.ecache(50, 1, 1), self.m.ecache(50, 1, 4))
        self.assertAlmostEqual(
            self.m.ecache(50, 1, 1),
            math.hypot(abs(self.m.h(0.50) - self.m.h(0.49)),
                       self.m.eact[49][1]))

    def test_full_depth_zero_error(self):
        s = tuple([4] * self.m.p.T)
        self.assertEqual(self.m.surrogate_error(s), 0.0)
        self.assertEqual(self.m.true_final_error(s), 0.0)

    def test_skip_before_anchor_rejected(self):
        with self.assertRaises(ValueError):
            self.m.surrogate_error((0, 4, 4))

    def test_taylor_cache_beats_reuse_middle(self):
        self.assertLess(self.m.ecache(50, 6, 4, "taylor"),
                        self.m.ecache(50, 6, 4, "reuse"))


class TestDP(unittest.TestCase):
    def setUp(self):
        self.m = Model()
        self.small = Model(Params(T=12))

    def test_dp_matches_exhaustive(self):
        fr = pareto_dp(self.small)
        for rho in (0.15, 0.25, 0.4, 0.6, 1.0):
            dp_err = pick(fr, rho * 12)[1]
            ex_err, _ = exhaustive(self.small, (0, 1, 2, 3, 4), rho * 12)
            self.assertAlmostEqual(dp_err, ex_err, places=9)

    def test_frontier_monotone(self):
        fr = pareto_dp(self.small)
        costs = [q[0] for q in fr]
        errs = [q[1] for q in fr]
        self.assertEqual(costs, sorted(costs))
        self.assertEqual(errs, sorted(errs, reverse=True))

    def test_joint_dominates_restricted(self):
        frj = pareto_dp(self.m)
        frs = pareto_dp(self.m, actions=(0, 4))
        frl = pareto_dp(self.m, actions=(1, 2, 3, 4))
        for rho in (0.06, 0.10, 0.25):
            self.assertLessEqual(pick(frj, rho * 100)[1],
                                 pick(frs, rho * 100)[1] + 1e-9)
        self.assertLessEqual(pick(frj, 60)[1], pick(frl, 60)[1] + 1e-9)

    def test_schedule_shape_and_first_active(self):
        fr = pareto_dp(self.m)
        s = pick(fr, 10)[2]
        self.assertEqual(len(s), 100)
        self.assertGreater(s[0], 0)
        self.assertLessEqual(self.m.schedule_cost(s), 10 + 1e-9)
        self.assertAlmostEqual(self.m.surrogate_error(s), pick(fr, 10)[1])

    def test_rmax_respected(self):
        fr = pareto_dp(self.m, r_max=3)
        s = pick(fr, 30)[2]
        run = 0
        for a in s:
            run = run + 1 if a == 0 else 0
            self.assertLessEqual(run, 3)

    def test_quantised_costs_never_underestimate(self):
        fr = pareto_dp(self.m, quantise=10)
        pt = pick(fr, 10)
        self.assertLessEqual(self.m.schedule_cost(pt[2]), pt[0] + 1e-9)

    def test_mixed_depth_helps_tight_zero_overhead(self):
        frj = pareto_dp(self.m, c_fix=0.0)
        frs = pareto_dp(self.m, actions=(0, 4), c_fix=0.0)
        self.assertLess(pick(frj, 6)[1], 0.9 * pick(frs, 6)[1])

    def test_step_only_optimal_moderate_budget(self):
        frj = pareto_dp(self.m)
        frs = pareto_dp(self.m, actions=(0, 4))
        self.assertAlmostEqual(pick(frj, 25)[1], pick(frs, 25)[1], places=9)


class TestBaselines(unittest.TestCase):
    def setUp(self):
        self.m = Model()

    def test_uniform_skip_budget(self):
        s = uniform_skip(self.m, 25)
        self.assertEqual(sum(1 for a in s if a > 0), 25)
        self.assertEqual(s[0], 4)

    def test_uniform_loop_infeasible_tight(self):
        self.assertIsNone(uniform_loop(self.m, 10))
        self.assertIsNotNone(uniform_loop(self.m, 60))

    def test_analytic_and_threshold_within_budget(self):
        for s in (analytic_grid(self.m, 10), threshold_cache(self.m, 10)):
            self.assertLessEqual(self.m.schedule_cost(s), 10 + 1e-9)
            self.assertGreater(s[0], 0)

    def test_greedy_within_budget_and_beats_uniform(self):
        g = greedy_insert(self.m, 25)
        self.assertLessEqual(self.m.schedule_cost(g), 25 + 1e-9)
        self.assertLess(self.m.surrogate_error(g),
                        self.m.surrogate_error(uniform_skip(self.m, 25)))

    def test_greedy_loop_upgrade(self):
        g = greedy_loop_upgrade(self.m, 75)
        self.assertIsNotNone(g)
        self.assertLessEqual(self.m.schedule_cost(g), 75 + 1e-9)
        self.assertIsNone(greedy_loop_upgrade(self.m, 10))

    def test_online_exit_cannot_reach_tight_budget(self):
        s, cost = online_exit(self.m, 25, probe=0.05)
        self.assertGreater(cost, 25)  # every step pays c_fix + probe


class TestProfiling(unittest.TestCase):
    def setUp(self):
        self.m = Model()

    def test_profile_tables_shape(self):
        ea, ec = profile_tables(self.m, 3, seed=0)
        self.assertGreater(ea(50, 1), 0)
        self.assertGreater(ec(50, 3, 4), 0)

    def test_more_prompts_better_profile(self):
        def excess(m_prompts):
            ea, ec = profile_tables(self.m, m_prompts, seed=1)
            fr = pareto_dp(self.m, eact_fn=ea, ecache_fn=ec)
            s = pick(fr, 10)[2]
            return self.m.surrogate_error(s)
        self.assertLess(excess(48), excess(1) + 0.5)

    def test_variance_shares_sum_to_one(self):
        shares = variance_shares(self.m)
        self.assertAlmostEqual(sum(shares), 1.0, places=6)
        self.assertGreater(shares[0], shares[1])  # timestep > prompt

    def test_surrogate_correlates_with_true(self):
        rng = random.Random(0)
        sur, tru = [], []
        for _ in range(120):
            s = [4] + [rng.choice((0, 0, 0, 1, 2, 3, 4))
                       for _ in range(99)]
            sur.append(self.m.surrogate_error(s))
            tru.append(self.m.true_final_error(s))
        self.assertGreater(spearman(sur, tru), 0.8)


if __name__ == "__main__":
    unittest.main()
