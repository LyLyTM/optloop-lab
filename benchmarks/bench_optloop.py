"""Benchmark tables for optloop-lab (16 tables, pure Python)."""

import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optloop_lab.core import (  # noqa: E402
    Model, Params, analytic_grid, exhaustive, greedy_insert,
    greedy_loop_upgrade, mean, online_exit, pareto_dp, pick,
    profile_tables, spearman, threshold_cache, uniform_loop, uniform_skip,
    variance_shares,
)

M = Model()
T = M.p.T


def hdr(n, title):
    print(f"\n=== {n}. {title} ===")


def main():
    t_start = time.time()

    hdr(1, "DP exactness vs exhaustive enumeration (T=12)")
    small = Model(Params(T=12))
    fr = pareto_dp(small)
    for rho in (0.15, 0.25, 0.4, 0.6):
        B = rho * 12
        dp_err = pick(fr, B)[1]
        ex_err, _ = exhaustive(small, (0, 1, 2, 3, 4), B)
        print(f"rho={rho}: DP={dp_err:.6f} exhaustive={ex_err:.6f} "
              f"diff={abs(dp_err - ex_err):.2e}")

    hdr(2, "Error per unit saved latency by region (skip vs truncate)")
    for name, i in (("early t=0.02", 2), ("middle t=0.50", 50),
                    ("late t=0.98", 98)):
        row = []
        for lag in (1, 3, 6):
            if i - lag >= 0:
                row.append(f"skip lag{lag}={M.ecache(i, lag, 4):.3f}")
        for k in (3, 2, 1):
            saved = 1.0 - M.cost(k)
            row.append(f"k={k}: err={M.eact[i][k]:.3f} "
                       f"per-saved={M.eact[i][k] / saved:.3f}")
        print(name, " | ".join(row))

    hdr(3, "Regime diagram: joint gain over step-only (%) by c_fix x budget")
    print("c_fix\\rho  " + "  ".join(f"{r:>6}" for r in
                                     (0.06, 0.10, 0.15, 0.25, 0.40)))
    for cfix in (0.0, 0.175, 0.376, 0.638, 0.85):
        frj = pareto_dp(M, c_fix=cfix)
        frs = pareto_dp(M, actions=(0, 4), c_fix=cfix)
        cells = []
        for rho in (0.06, 0.10, 0.15, 0.25, 0.40):
            pj, ps = pick(frj, rho * T), pick(frs, rho * T)
            cells.append(f"{100 * (ps[1] - pj[1]) / ps[1]:6.1f}")
        print(f"{cfix:8}  " + "  ".join(cells))

    hdr(4, "Baselines: surrogate / true final error by budget (c_fix=0.376)")
    frj = pareto_dp(M)
    frs = pareto_dp(M, actions=(0, 4))
    frl = pareto_dp(M, actions=(1, 2, 3, 4))
    for rho in (0.06, 0.10, 0.25, 0.40):
        B = rho * T
        cands = {
            "joint DP": pick(frj, B)[2],
            "step-only DP": pick(frs, B)[2],
            "uniform skip": uniform_skip(M, B),
            "analytic grid": analytic_grid(M, B),
            "threshold cache": threshold_cache(M, B),
            "greedy insert": greedy_insert(M, B),
        }
        pl = pick(frl, B)
        if pl:
            cands["loop-only DP"] = pl[2]
        ul = uniform_loop(M, B)
        if ul:
            cands["uniform loop"] = ul
        print(f"rho={rho} (budget {B:.0f})")
        for name, s in cands.items():
            print(f"  {name:16} cost={M.schedule_cost(s):6.2f} "
                  f"surrogate={M.surrogate_error(s):8.3f} "
                  f"true={M.true_final_error(s):.4f} "
                  f"actions={dict(sorted(Counter(s).items()))}")

    hdr(5, "Surrogate vs true error; bound looseness; true-objective regret")
    rng = random.Random(0)
    sur, tru = [], []
    for _ in range(300):
        s = [4] + [rng.choice((0, 0, 0, 1, 2, 3, 4)) for _ in range(T - 1)]
        sur.append(M.surrogate_error(s))
        tru.append(M.true_final_error(s))
    print(f"random schedules: Spearman(surrogate, true)={spearman(sur, tru):.3f}")
    for rho in (0.10, 0.25):
        s = pick(frj, rho * T)[2]
        bound = M.surrogate_error(s, alpha=M.weights("lipschitz"))
        print(f"rho={rho}: Prop.1 bound={bound:.4f} true={M.true_final_error(s):.4f} "
              f"looseness={bound / M.true_final_error(s):.1f}x")
    fr_small = pareto_dp(small)
    for rho in (0.25, 0.4):
        B = rho * 12
        s_dp = pick(fr_small, B)[2]
        true_opt, _ = exhaustive(small, (0, 1, 2, 3, 4), B, objective="true")
        print(f"T=12 rho={rho}: DP schedule true={small.true_final_error(s_dp):.4f} "
              f"exhaustive true optimum={true_opt:.4f} "
              f"regret={100 * (small.true_final_error(s_dp) / true_opt - 1):.1f}%")

    hdr(6, "Step weights alpha: surrogate-optimal schedule, true error")
    for kind in ("uniform", "st", "lipschitz", "endpoint"):
        fr = pareto_dp(M, alpha=M.weights(kind))
        cells = []
        for rho in (0.10, 0.25):
            s = pick(fr, rho * T)[2]
            cells.append(f"rho={rho}: true={M.true_final_error(s):.4f} "
                         f"surrogate={M.surrogate_error(s):.3f}")
        print(f"{kind:10} " + " | ".join(cells))

    hdr(7, "Profiling with M prompts: schedule transfer to true tables")
    print("variance shares (timestep / prompt / interaction):",
          tuple(round(x, 3) for x in variance_shares(M)))
    base = pick(frj, 0.10 * T)[1]
    for m_prompts in (1, 3, 12, 48):
        errs = []
        for seed in range(3):
            ea, ec = profile_tables(M, m_prompts, seed)
            fr = pareto_dp(M, eact_fn=ea, ecache_fn=ec)
            s = pick(fr, 0.10 * T)[2]
            errs.append(M.surrogate_error(s))
        print(f"M={m_prompts:2}: true surrogate={mean(errs):.3f} "
              f"(oracle profile {base:.3f}, excess "
              f"{100 * (mean(errs) / base - 1):.1f}%)")

    hdr(8, "Transfer under shift: profile on base, deploy on shifted model")
    s_base = pick(frj, 0.10 * T)[2]
    shifts = {
        "act_scale x1.5 (CFG)": Params(act_scale=1.5),
        "act_scale x0.67": Params(act_scale=0.67),
        "drift x1.5": Params(drift_scale=1.5),
        "drift x0.67": Params(drift_scale=0.67),
        "endpoint tau x0.5": Params(tau_early=0.035, tau_late=0.03),
        "middle curvature x2": Params(drift_amp=0.60),
    }
    for name, params in shifts.items():
        dep = Model(params)
        fr = pareto_dp(dep)
        oracle = pick(fr, 0.10 * T)[1]
        transferred = dep.surrogate_error(s_base)
        print(f"{name:22} transferred={transferred:.3f} "
              f"re-profiled={oracle:.3f} "
              f"excess={100 * (transferred / oracle - 1):.1f}%")

    hdr(9, "Greedy stall: non-convex vs convex loop gains (loop-only)")
    for name, gains in (("non-convex (paper-like)", Params().gains),
                        ("convex", (0.0, 0.300, 0.120, 0.040, 0.0))):
        mod = Model(Params(gains=gains))
        fr = pareto_dp(mod, actions=(1, 2, 3, 4))
        for rho in (0.60, 0.75):
            B = rho * T
            dp_err = pick(fr, B)[1]
            g = greedy_loop_upgrade(mod, B)
            g_err = mod.surrogate_error(g)
            print(f"{name:24} rho={rho}: DP={dp_err:.3f} greedy={g_err:.3f} "
                  f"greedy excess={100 * (g_err / dp_err - 1):.1f}%")

    hdr(10, "Max skip run R_max and latency quantisation")
    for r_max in (3, 6, 12, 35, 99):
        fr = pareto_dp(M, r_max=r_max)
        cells = " | ".join(
            f"rho={rho}: " + (f"{pick(fr, rho * T)[1]:.3f}"
                              if pick(fr, rho * T) else "infeasible")
            for rho in (0.06, 0.10, 0.25))
        print(f"R_max={r_max:2}: {cells}")
    for q in (5, 10, 20, 100, None):
        fr = pareto_dp(M, quantise=q)
        cells = []
        for rho in (0.10, 0.25):
            pt = pick(fr, rho * T)
            cells.append(f"rho={rho}: err={pt[1]:.3f} true-cost="
                         f"{M.schedule_cost(pt[2]):.2f}")
        print(f"quantise q={q}: " + " | ".join(cells))

    hdr(11, "Online early exit (probe overhead) vs static DP")
    for probe in (0.0, 0.02, 0.05, 0.10):
        s, cost = online_exit(M, 0.75 * T, probe)
        print(f"probe={probe:.2f}/step: cost={cost:.1f} "
              f"surrogate={M.surrogate_error(s):.3f} "
              f"depths={dict(sorted(Counter(s).items()))} | "
              f"static DP at same cost: "
              f"{pick(frj, cost)[1]:.3f}")
    s, cost = online_exit(M, 0.25 * T, 0.05)
    print(f"online exit asked rho=0.25, probe=0.05: cheapest possible "
          f"cost={cost:.1f} (all k=1 + probes) -- budget unreachable")

    hdr(12, "Trained loop-count support K_train")
    for actions in ((0, 4), (0, 1, 4), (0, 2, 4), (0, 1, 2, 4),
                    (0, 1, 2, 3, 4)):
        fr = pareto_dp(M, actions=actions)
        cells = " | ".join(f"rho={rho}: {pick(fr, rho * T)[1]:.3f}"
                            for rho in (0.06, 0.10, 0.25))
        print(f"actions={actions}: {cells}")

    hdr(13, "Stronger reuse: hidden-residual (act err /3) and Taylor cache")
    fr_res = pareto_dp(M, act_factor=1.0 / 3.0)
    fr_tay = pareto_dp(M, cache_mode="taylor")
    for rho in (0.06, 0.10, 0.25):
        B = rho * T
        s_tay = pick(fr_tay, B)[2]
        print(f"rho={rho}: joint={pick(frj, B)[1]:.3f} "
              f"residual-reuse={pick(fr_res, B)[1]:.3f} "
              f"(mixed share {sum(1 for a in pick(fr_res, B)[2] if 0 < a < 4)}) "
              f"taylor-surrogate={pick(fr_tay, B)[1]:.3f} "
              f"taylor true={M.true_final_error(s_tay, 'taylor'):.4f} "
              f"taylor-fd true={M.true_final_error(s_tay, 'taylor_fd'):.4f} "
              f"joint true={M.true_final_error(pick(frj, B)[2]):.4f}")

    hdr(14, "Batch size changes effective c_fix (launch overhead amortises)")
    # c_fix_eff(bs) = f / (f + (1-f)*bs) with f=0.376 at bs=1, renormalised
    s_bs1 = pick(frj, 0.10 * T)[2]
    for bs in (1, 4, 8, 32):
        f = 0.376
        cfix_eff = f / (f + (1 - f) * bs)
        fr = pareto_dp(M, c_fix=cfix_eff)
        # budget in units of the bs full-step cost: rho*T
        oracle = pick(fr, 0.10 * T)[1]
        deployed_cost = M.schedule_cost(s_bs1, c_fix=cfix_eff)
        print(f"bs={bs:2}: c_fix_eff={cfix_eff:.3f} bs1-schedule cost="
              f"{deployed_cost:.2f} (budget 10) re-solved err={oracle:.3f} "
              f"mixed={sum(1 for a in pick(fr, 0.10 * T)[2] if 0 < a < 4)}")

    hdr(15, "DP scaling and profiling break-even")
    for t_steps in (25, 50, 100, 200):
        mod = Model(Params(T=t_steps))
        t0 = time.time()
        fr = pareto_dp(mod)
        print(f"T={t_steps:3}: frontier={len(fr)} solve={time.time() - t0:.2f}s "
              f"err@rho0.1={pick(fr, 0.1 * t_steps)[1]:.3f}")
    for rho in (0.06, 0.10, 0.25, 0.40):
        # profile = 12 full rollouts; saving per image = (1-rho) of full
        print(f"rho={rho}: profiling (12 prompts) breaks even after "
              f"{12 / (1 - rho):.1f} images")

    hdr(16, "Where DP puts anchors; cost of forcing endpoint skips")
    for rho in (0.06, 0.10, 0.25):
        s = pick(frj, rho * T)[2]
        anchors = [i for i, a in enumerate(s) if a > 0]
        early = sum(1 for i in anchors if i < 10)
        late = sum(1 for i in anchors if i >= 90)
        print(f"rho={rho}: anchors={len(anchors)} first-decile={early} "
              f"last-decile={late} middle={len(anchors) - early - late} "
              f"max skip run={max(len(r) for r in
                                  ''.join('0' if a == 0 else '1' for a in s).split('1'))}")
    s = list(pick(frj, 0.10 * T)[2])
    base_err = M.surrogate_error(s)
    anchors = [i for i, a in enumerate(s) if a > 0]
    for name, idxs in (("remove first anchor after step 1", anchors[1:2]),
                       ("remove last anchor", anchors[-1:]),
                       ("remove both endpoint anchors",
                        [anchors[1], anchors[-1]]),
                       ("remove a middle anchor",
                        [anchors[len(anchors) // 2]])):
        trial = list(s)
        for j in idxs:
            trial[j] = 0
        print(f"{name}: surrogate {base_err:.3f} -> "
              f"{M.surrogate_error(trial):.3f} "
              f"(saves {M.schedule_cost(s) - M.schedule_cost(trial):.2f} cost)")

    print(f"\ntotal {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
