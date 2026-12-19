"""optloop-lab: toy simulation of OptLoop joint step-and-loop allocation."""

from .core import (  # noqa: F401
    Model,
    Params,
    analytic_grid,
    exhaustive,
    greedy_insert,
    greedy_loop_upgrade,
    mean,
    online_exit,
    pareto_dp,
    pick,
    profile_tables,
    spearman,
    threshold_cache,
    uniform_loop,
    uniform_skip,
    variance_shares,
)

__version__ = "0.1.0"
