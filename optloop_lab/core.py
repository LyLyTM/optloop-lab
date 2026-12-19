"""Toy simulation of OptLoop joint step-and-loop allocation.

OptLoop (arXiv:2612.28420) accelerates looped diffusion transformers by
choosing, for every denoising step, an action ``a_i`` in
``{0} union K_train``: ``0`` skips the step and reuses the cached velocity
from the most recent active anchor, ``k > 0`` runs ``k`` shared-block loops
at latency ``c(k) = c_fix + (1 - c_fix) * k / K_max`` (normalised so a full
step costs 1).  An offline profile of active-truncation errors
``e_act(i, k)`` and Markov cache-reuse errors ``e_cache(i, lag, k_last)``
feeds an exact dynamic program minimising the additive surrogate
``J(a) = sum_i alpha_i * e_i(a_i, lag_i, k_last)`` under a latency budget,
motivated by a discrete ODE error bound (Proposition 1 of the paper).

This module rebuilds that mechanism on a synthetic velocity field whose
ground truth is known exactly:

* reference velocity ``v*(t) = (1, h(t))`` with ``h`` curved near both
  endpoints and nearly straight in the middle (rectified-flow plateau);
* truncation error magnitude ``e_act(i, k) = s(t_i) * g(k)`` with a
  U-shaped sensitivity ``s`` and non-convex loop gains ``g`` (as measured
  in the paper: one-loop-at-a-time gains violate convexity);
* cache error ``e_cache(i, lag, k_last) = hypot(|h(t_i) - h(t_anchor)|,
  e_act(anchor, k_last))`` -- velocity drift plus the anchor's own
  truncation error, orthogonal by construction;
* true end-to-end error propagated through linearised error dynamics
  ``delta <- (1 - L dt) delta + dt * (applied - v*)`` so the surrogate
  can be checked against the quantity it bounds.

The DP here is an exact Pareto-frontier DP over (cost, surrogate error)
per Markov state ``(skip run, last depth)`` -- no latency quantisation --
so it returns the whole frontier for every budget at once.  A quantised
variant (the paper quantises ``c(K_max) = 100``) is included for
comparison, as are exhaustive search (small ``T``), uniform / analytic /
greedy / threshold-caching / online-early-exit baselines, profiling noise,
and schedule transfer under distribution shift.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class Params:
    T: int = 100
    K_max: int = 4
    c_fix: float = 0.376          # Looped-DiT B/16 measured value
    R_max: int = 35               # max skip run (paper default)
    # U-shaped truncation sensitivity s(t)
    sens_base: float = 0.30
    sens_early: float = 1.8
    tau_early: float = 0.07
    sens_late: float = 1.4
    tau_late: float = 0.06
    # loop gains g(k), indexed by k; g(K_max) = 0.  Gains 1->2, 2->3, 3->4
    # are 0.163, 0.039, 0.098: non-convex, as in the paper's measurements.
    gains: tuple = (0.0, 0.300, 0.137, 0.098, 0.0)
    act_scale: float = 1.0        # global truncation-error scale (CFG shift)
    # velocity profile h(t): endpoint curvature + gentle middle wave
    h_early: float = 0.9
    h_late: float = 0.7
    drift_amp: float = 0.30       # middle-trajectory curvature
    drift_scale: float = 1.0      # global drift scale (trajectory shift)
    lipschitz: float = 1.0        # L in the error dynamics / bound weights


class Model:
    """Synthetic looped-diffusion velocity field with exact ground truth."""

    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        p = self.p
        self.ts = [i / p.T for i in range(p.T)]
        self.eact = [
            {k: self.sens(t) * p.gains[k] * p.act_scale
             for k in range(1, p.K_max + 1)}
            for t in self.ts
        ]

    # -- profiles ---------------------------------------------------------
    def sens(self, t: float) -> float:
        p = self.p
        return (p.sens_base
                + p.sens_early * math.exp(-t / p.tau_early)
                + p.sens_late * math.exp(-(1.0 - t) / p.tau_late))

    def h(self, t: float) -> float:
        p = self.p
        return p.drift_scale * (
            p.h_early * math.exp(-t / p.tau_early)
            - p.h_late * math.exp(-(1.0 - t) / p.tau_late)
            + p.drift_amp * math.sin(2.0 * math.pi * t))

    def h_deriv(self, t: float) -> float:
        p = self.p
        return p.drift_scale * (
            -p.h_early / p.tau_early * math.exp(-t / p.tau_early)
            - p.h_late / p.tau_late * math.exp(-(1.0 - t) / p.tau_late)
            + p.drift_amp * 2.0 * math.pi * math.cos(2.0 * math.pi * t))

    def cost(self, k: int, c_fix: float | None = None) -> float:
        if k == 0:
            return 0.0
        cf = self.p.c_fix if c_fix is None else c_fix
        return cf + (1.0 - cf) * k / self.p.K_max

    def ecache(self, i: int, lag: int, k_last: int,
               mode: str = "reuse") -> float:
        """Cache-reuse velocity error at step i reusing anchor i-lag."""
        anchor = i - lag
        if mode == "taylor":
            # first-order extrapolation with the exact anchor slope
            drift = abs(self.h(self.ts[i]) - self.h(self.ts[anchor])
                        - self.h_deriv(self.ts[anchor])
                        * (self.ts[i] - self.ts[anchor]))
        else:
            drift = abs(self.h(self.ts[i]) - self.h(self.ts[anchor]))
        return math.hypot(drift, self.eact[anchor][k_last])

    # -- schedule evaluation ----------------------------------------------
    def schedule_cost(self, sched, c_fix: float | None = None) -> float:
        return sum(self.cost(a, c_fix) for a in sched)

    def surrogate_error(self, sched, alpha=None, cache_mode: str = "reuse",
                        act_factor: float = 1.0, eact_fn=None,
                        ecache_fn=None) -> float:
        """Additive Markov surrogate J(a) = sum alpha_i e_i."""
        total = 0.0
        anchor = None
        for i, a in enumerate(sched):
            w = 1.0 if alpha is None else alpha[i]
            if a > 0:
                e = eact_fn(i, a) if eact_fn else self.eact[i][a]
                if a < self.p.K_max:
                    e *= act_factor
                total += w * e
                anchor = (i, a)
            else:
                if anchor is None:
                    raise ValueError("schedule skips before first anchor")
                j, kl = anchor
                if ecache_fn:
                    e = ecache_fn(i, i - j, kl)
                elif act_factor != 1.0 and kl < self.p.K_max:
                    drift = abs(self.h(self.ts[i]) - self.h(self.ts[j]))
                    e = math.hypot(drift, act_factor * self.eact[j][kl])
                else:
                    e = self.ecache(i, i - j, kl, cache_mode)
                total += w * e
        return total

    def _errvec(self, i: int, k: int, act_factor: float = 1.0):
        mag = self.eact[i][k] * (act_factor if k < self.p.K_max else 1.0)
        theta = 0.9 * math.sin(0.35 * i) + 0.4
        return mag * math.cos(theta), mag * math.sin(theta)

    def true_final_error(self, sched, cache_mode: str = "reuse",
                         act_factor: float = 1.0) -> float:
        """End-to-end ||x_T - x_T*|| under linearised error dynamics."""
        p = self.p
        dt = 1.0 / p.T
        decay = 1.0 - p.lipschitz * dt
        dx = dy = 0.0
        anchor = None        # (i, k, applied velocity error vec at anchor)
        prev_anchor = None
        for i, a in enumerate(sched):
            if a > 0:
                ex, ey = self._errvec(i, a, act_factor)
                prev_anchor, anchor = anchor, (i, a, ex, ey)
            else:
                j, kl, ax, ay = anchor
                ex = ax
                ey = ay + (self.h(self.ts[j]) - self.h(self.ts[i]))
                if cache_mode == "taylor":
                    ey += self.h_deriv(self.ts[j]) * (self.ts[i] - self.ts[j])
                elif cache_mode == "taylor_fd" and prev_anchor is not None:
                    pj = prev_anchor[0]
                    slope = ((self.h(self.ts[j]) - self.h(self.ts[pj]))
                             / (self.ts[j] - self.ts[pj]))
                    ey += slope * (self.ts[i] - self.ts[j])
            dx = decay * dx + dt * ex
            dy = decay * dy + dt * ey
        return math.hypot(dx, dy)

    def weights(self, kind: str):
        p = self.p
        if kind == "uniform":
            return [1.0] * p.T
        if kind == "st":            # prediction weights alpha = s_t (paper)
            return [max(1.0 - t, 0.05) for t in self.ts]
        if kind == "lipschitz":     # Proposition 1 weights w_i * dt
            dt = 1.0 / p.T
            return [dt * (1.0 + p.lipschitz * dt) ** (p.T - 1 - i)
                    for i in range(p.T)]
        if kind == "endpoint":      # sensitivity-proportional
            return [self.sens(t) for t in self.ts]
        raise ValueError(kind)


# ----------------------------------------------------------------------
# Exact Pareto-frontier Markov DP
# ----------------------------------------------------------------------

def _prune(points):
    """Keep the Pareto frontier (cost asc, error strictly decreasing)."""
    points.sort(key=lambda q: (q[0], q[1]))
    out = []
    best_err = math.inf
    for q in points:
        if q[1] < best_err - 1e-12:
            out.append(q)
            best_err = q[1]
    return out


def pareto_dp(model: Model, actions=(0, 1, 2, 3, 4), c_fix=None,
              alpha=None, r_max=None, cache_mode: str = "reuse",
              act_factor: float = 1.0, quantise: int | None = None,
              eact_fn=None, ecache_fn=None):
    """Exact DP; returns frontier [(cost, surrogate_error, schedule)].

    State is (skip run r, last active depth k_last) exactly as in the
    paper's recurrence; instead of a quantised budget axis each state
    carries its Pareto frontier, so one solve covers every budget.
    ``quantise=q`` rounds each action cost up to a multiple of ``1/q``
    (the paper uses q=100), reproducing the quantised-budget DP.
    """
    p = model.p
    r_max = p.R_max if r_max is None else r_max
    alpha = alpha or [1.0] * p.T

    def act_cost(k):
        c = model.cost(k, c_fix)
        if quantise:
            c = math.ceil(c * quantise - 1e-9) / quantise
        return c

    def e_act(i, k):
        e = eact_fn(i, k) if eact_fn else model.eact[i][k]
        return e * act_factor if k < p.K_max else e

    def e_cache(i, lag, kl):
        if ecache_fn:
            return ecache_fn(i, lag, kl)
        if act_factor != 1.0 and kl < p.K_max:
            drift = abs(model.h(model.ts[i]) - model.h(model.ts[i - lag]))
            return math.hypot(drift, act_factor * model.eact[i - lag][kl])
        return model.ecache(i, lag, kl, cache_mode)

    # point = (cost, error, parent_point, action)
    states = {}
    for k in actions:
        if k > 0:
            states[(0, k)] = [(act_cost(k), alpha[0] * e_act(0, k), None, k)]
    for i in range(1, p.T):
        best_prev = _prune([q for fr in states.values() for q in fr])
        new = {}
        if 0 in actions:
            for (r, kl), fr in states.items():
                if r < r_max:
                    add = alpha[i] * e_cache(i, r + 1, kl)
                    new[(r + 1, kl)] = [(c, e + add, q, 0)
                                         for q in fr for c, e in [(q[0], q[1])]]
        for k in actions:
            if k == 0:
                continue
            ck = act_cost(k)
            add = alpha[i] * e_act(i, k)
            new[(0, k)] = [(q[0] + ck, q[1] + add, q, k) for q in best_prev]
        states = new
    frontier = _prune([q for fr in states.values() for q in fr])
    out = []
    for cost, err, parent, action in frontier:
        sched = [action]
        q = parent
        while q is not None:
            sched.append(q[3])
            q = q[2]
        out.append((cost, err, tuple(reversed(sched))))
    return out


def pick(frontier, budget: float):
    """Best (cost, error, schedule) on a frontier within budget."""
    best = None
    for point in frontier:
        if point[0] <= budget + 1e-9 and (best is None or point[1] < best[1]):
            best = point
    return best


def exhaustive(model: Model, actions, budget: float, objective: str = "surrogate",
               c_fix=None, r_max=None):
    """Brute-force optimum over all schedules (small T only)."""
    p = model.p
    r_max = p.R_max if r_max is None else r_max
    best = [math.inf, None]
    sched = []
    # deep actions first: finds a strong incumbent early for pruning
    ordered = sorted(actions, reverse=True)

    def rec(i, cost, run, anchor, partial):
        if cost > budget + 1e-9:
            return
        if objective == "surrogate" and partial >= best[0]:
            return  # remaining surrogate terms are non-negative
        if i == p.T:
            val = partial if objective == "surrogate" \
                else model.true_final_error(sched)
            if val < best[0]:
                best[0] = val
                best[1] = tuple(sched)
            return
        for a in ordered:
            if i == 0 and a == 0:
                continue
            if a == 0 and run >= r_max:
                continue
            if a > 0:
                add = model.eact[i][a]
                new_anchor = (i, a)
            else:
                j, kl = anchor
                add = model.ecache(i, i - j, kl)
                new_anchor = anchor
            sched.append(a)
            rec(i + 1, cost + model.cost(a, c_fix),
                run + 1 if a == 0 else 0, new_anchor, partial + add)
            sched.pop()

    rec(0, 0.0, 0, None, 0.0)
    return best[0], best[1]


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------

def uniform_skip(model: Model, budget: float):
    """Evenly spaced full-depth anchors (uniform step reduction)."""
    m = max(1, int(budget))
    if m == 1:
        anchors = {0}
    else:
        anchors = {round(i * (model.p.T - 1) / (m - 1)) for i in range(m)}
    return tuple(model.p.K_max if i in anchors else 0
                 for i in range(model.p.T))


def uniform_loop(model: Model, budget: float, c_fix=None):
    """Same loop depth every step; None if even k=1 busts the budget."""
    for k in range(model.p.K_max, 0, -1):
        if model.p.T * model.cost(k, c_fix) <= budget + 1e-9:
            return tuple([k] * model.p.T)
    return None


def analytic_grid(model: Model, budget: float):
    """Anchors placed by sensitivity density (AYS-style analytic grid)."""
    m = max(1, int(budget))
    density = [math.sqrt(model.sens(t) + abs(model.h_deriv(t)) * 0.05)
               for t in model.ts]
    total = sum(density)
    anchors = {0}
    acc = 0.0
    nxt = total / m
    for i, d in enumerate(density):
        acc += d
        if acc >= nxt and len(anchors) < m:
            anchors.add(i)
            nxt += total / m
    return tuple(model.p.K_max if i in anchors else 0
                 for i in range(model.p.T))


def greedy_insert(model: Model, budget: float, c_fix=None,
                  actions=(0, 1, 2, 3, 4)):
    """Greedy: repeatedly apply the upgrade with best error cut per cost.

    Upgrades are inserting an anchor at a skipped step or deepening an
    active step by one loop.  Exact surrogate re-evaluation per candidate.
    """
    sched = [0] * model.p.T
    sched[0] = min(k for k in actions if k > 0)
    cur_cost = model.schedule_cost(sched, c_fix)
    cur_err = model.surrogate_error(sched)
    while True:
        best = None
        for i in range(model.p.T):
            for nxt in actions:
                if nxt <= sched[i]:
                    continue
                dc = model.cost(nxt, c_fix) - model.cost(sched[i], c_fix)
                if cur_cost + dc > budget + 1e-9 or dc <= 0:
                    continue
                trial = list(sched)
                trial[i] = nxt
                gain = (cur_err - model.surrogate_error(trial)) / dc
                if best is None or gain > best[0]:
                    best = (gain, i, nxt, dc)
        if best is None or best[0] <= 0:
            return tuple(sched)
        _, i, nxt, dc = best
        sched[i] = nxt
        cur_cost += dc
        cur_err = model.surrogate_error(sched)


def greedy_loop_upgrade(model: Model, budget: float, c_fix=None):
    """Loop-only greedy: start at k=1 everywhere, upgrade one loop at a time."""
    sched = [1] * model.p.T
    cur_cost = model.schedule_cost(sched, c_fix)
    if cur_cost > budget + 1e-9:
        return None
    while True:
        best = None
        for i in range(model.p.T):
            if sched[i] >= model.p.K_max:
                continue
            dc = model.cost(sched[i] + 1, c_fix) - model.cost(sched[i], c_fix)
            if cur_cost + dc > budget + 1e-9:
                continue
            gain = (model.eact[i][sched[i]]
                    - model.eact[i][sched[i] + 1]) / dc
            if best is None or gain > best[0]:
                best = (gain, i, dc)
        if best is None:
            return tuple(sched)
        _, i, dc = best
        sched[i] += 1
        cur_cost += dc


def threshold_cache(model: Model, budget: float, cache_mode: str = "reuse"):
    """TeaCache-style: full-depth refresh when predicted reuse error > thr.

    Threshold bisected so total cost meets the budget.
    """
    def build(thr):
        sched = []
        anchor = None
        for i in range(model.p.T):
            if anchor is None or model.ecache(i, i - anchor,
                                              model.p.K_max,
                                              cache_mode) > thr:
                sched.append(model.p.K_max)
                anchor = i
            else:
                sched.append(0)
        return tuple(sched)

    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if model.schedule_cost(build(mid)) > budget:
            lo = mid
        else:
            hi = mid
    return build(hi)


def online_exit(model: Model, budget: float, probe: float, c_fix=None):
    """DynamicExit-style: every step active, smallest k with e_act <= tol,
    paying ``probe`` latency per step for the runtime halting check.
    Returns (schedule, total cost including probes) with tol bisected."""
    def build(tol):
        sched = []
        for i in range(model.p.T):
            k = model.p.K_max
            for cand in range(1, model.p.K_max + 1):
                if model.eact[i][cand] <= tol:
                    k = cand
                    break
            sched.append(k)
        cost = model.schedule_cost(sched, c_fix) + probe * model.p.T
        return tuple(sched), cost

    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if build(mid)[1] > budget:
            lo = mid
        else:
            hi = mid
    return build(hi)


# ----------------------------------------------------------------------
# Profiling noise / transfer
# ----------------------------------------------------------------------

def profile_tables(model: Model, m_prompts: int, seed: int,
                   prompt_sd: float = 0.25, step_sd: float = 0.45):
    """Estimated error tables from averaging ``m_prompts`` noisy prompts.

    Each prompt multiplies the true table by a prompt-level factor and a
    per-step factor (lognormal); the profile is the prompt mean, exactly
    the paper's single-pass calibration.  Returns (eact_fn, ecache_fn).
    """
    rng = random.Random(seed)
    p = model.p
    act_hat = [{k: 0.0 for k in range(1, p.K_max + 1)} for _ in range(p.T)]
    cache_hat = {}
    for _ in range(m_prompts):
        pf = math.exp(rng.gauss(0, prompt_sd))
        step_f = [pf * math.exp(rng.gauss(0, step_sd)) for _ in range(p.T)]
        for i in range(p.T):
            for k in range(1, p.K_max + 1):
                act_hat[i][k] += model.eact[i][k] * step_f[i] / m_prompts
            for lag in range(1, min(i, p.R_max) + 1):
                for kl in range(1, p.K_max + 1):
                    key = (i, lag, kl)
                    cache_hat[key] = (cache_hat.get(key, 0.0)
                                      + model.ecache(i, lag, kl)
                                      * step_f[i] / m_prompts)
    return (lambda i, k: act_hat[i][k],
            lambda i, lag, kl: cache_hat[(i, lag, kl)])


def variance_shares(model: Model, n_prompts: int = 60, seed: int = 0,
                    prompt_sd: float = 0.16, interact_sd: float = 0.28):
    """Two-way ANOVA-style variance shares for log cache error.

    log e(i, prompt) = timestep effect + prompt effect + interaction,
    mirroring the paper's finding that timestep/lag dominates prompt
    identity (92.75% vs 2.57% for cache error).
    """
    rng = random.Random(seed)
    p = model.p
    steps = list(range(4, p.T, 4))
    base = {i: math.log(model.ecache(i, 3, p.K_max) + 1e-9) for i in steps}
    prompt_eff = [rng.gauss(0, prompt_sd) for _ in range(n_prompts)]
    cells = {}
    for pr in range(n_prompts):
        for i in steps:
            cells[(pr, i)] = (base[i] + prompt_eff[pr]
                              + rng.gauss(0, interact_sd))
    grand = sum(cells.values()) / len(cells)
    ss_total = sum((v - grand) ** 2 for v in cells.values())
    ss_step = n_prompts * sum(
        (sum(cells[(pr, i)] for pr in range(n_prompts)) / n_prompts - grand) ** 2
        for i in steps)
    ss_prompt = len(steps) * sum(
        (sum(cells[(pr, i)] for i in steps) / len(steps) - grand) ** 2
        for pr in range(n_prompts))
    return (ss_step / ss_total, ss_prompt / ss_total,
            1.0 - ss_step / ss_total - ss_prompt / ss_total)


def mean(xs):
    return sum(xs) / len(xs)


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank, idx in enumerate(order):
            r[idx] = rank
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0
