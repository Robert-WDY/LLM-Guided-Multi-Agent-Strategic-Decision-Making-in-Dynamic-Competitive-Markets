"""Cell grids for the v2 oligopoly study (see experiment-specs/oligopoly-v2/PLAN.md)."""

from __future__ import annotations

MODELS = {
    "ds-flash": ("deepseek", "deepseek-flash", False, 600),
    "ds-pro": ("deepseek", "deepseek-v4-pro", False, 600),
    "ds-flash-think-16k": ("deepseek", "deepseek-flash", True, 16000),
}


def cell(
    name,
    firms,
    *,
    personas=None,
    communication=False,
    advisor=None,
    opening=None,
    advisor_firms=None,
    prompt_variant="default",
    rounds=50,
    window=15,
    seeds=range(100, 120),
    market_kind="static",
    shock_sd=0.0,
    goodwill_lambda=0.0,
    goodwill_decay=0.35,
    goodwill_kappa=2.0,
    discount=0.90,
):
    n = len(firms)
    return {
        "cell": name,
        "n": n,
        "firms": list(firms),
        "personas": list(personas or ["neutral"] * n),
        "communication": communication,
        "advisor": advisor,
        "opening": opening,
        "advisor_firms": advisor_firms,
        "prompt_variant": prompt_variant,
        "rounds": rounds,
        "window": window,
        "seeds": list(seeds),
        "market_kind": market_kind,
        "shock_sd": shock_sd,
        "goodwill_lambda": goodwill_lambda,
        "goodwill_decay": goodwill_decay,
        "goodwill_kappa": goodwill_kappa,
        "discount": discount,
    }


S20 = range(100, 120)

PART_A = [
    cell("ds-flash-advisor-br-firm0-paired", ["ds-flash"] * 2, advisor="br", advisor_firms=[0], seeds=S20),
    cell("ds-flash-demand-only", ["ds-flash"] * 2, advisor="demand_only", seeds=S20),
    cell("ds-flash-comm-demand", ["ds-flash"] * 2, communication=True, advisor="demand_only", seeds=S20),
    cell("ds-flash-think-16k", ["ds-flash-think-16k"] * 2, seeds=range(400, 412)),
]

PART_B = [
    cell("ds-flash-est-br", ["ds-flash"] * 2, advisor="estimated_br", seeds=S20),
    cell("ds-flash-est-gated", ["ds-flash"] * 2, advisor="estimated_gated", seeds=S20),
    cell("ds-flash-est-gated-firm0", ["ds-flash"] * 2, advisor="estimated_gated", advisor_firms=[0], seeds=S20),
    cell("ds-pro-est-gated", ["ds-pro"] * 2, advisor="estimated_gated", seeds=S20),
]

DYN_KW = dict(market_kind="dynamic", goodwill_lambda=1.0, goodwill_decay=0.35, goodwill_kappa=2.0, shock_sd=0.08, discount=0.90)

PART_C = [
    cell("ds-flash-dyn-base", ["ds-flash"] * 2, seeds=S20, **DYN_KW),
    cell("ds-flash-dyn-static-br", ["ds-flash"] * 2, advisor="dyn_static_br", seeds=S20, **DYN_KW),
    cell("ds-flash-dyn-lookahead", ["ds-flash"] * 2, advisor="dyn_lookahead", seeds=S20, **DYN_KW),
    cell("ds-flash-dyn-est-gated", ["ds-flash"] * 2, advisor="dyn_est_gated", seeds=S20, **DYN_KW),
    cell("ds-flash-dyn-est-vs-static", ["ds-flash"] * 2, advisor=["dyn_est_gated", "dyn_static_br"], seeds=S20, **DYN_KW),
]

PART_D = [
    cell("ds-flash-dyn-lookahead-free", ["ds-flash"] * 2, advisor="dyn_lookahead_free", seeds=S20, **DYN_KW),
    cell("ds-flash-dyn-est-v2", ["ds-flash"] * 2, advisor="dyn_est_v2", seeds=S20, **DYN_KW),
    cell("ds-flash-dyn-est-v2-vs-static", ["ds-flash"] * 2, advisor=["dyn_est_v2", "dyn_static_br"], seeds=S20, **DYN_KW),
]

PART_E = [
    cell("subagent-flash-dyn-base", ["subagent-flash"] * 2, seeds=S20, **DYN_KW),
    cell("subagent-flash-dyn-est-v2", ["subagent-flash"] * 2, advisor="dyn_est_v2", seeds=S20, **DYN_KW),
    cell("subagent-flash-dyn-est-v2-firm0", ["subagent-flash"] * 2, advisor="dyn_est_v2", advisor_firms=[0], seeds=S20, **DYN_KW),
    cell("subagent-flash-dyn-est-v2-vs-static", ["subagent-flash"] * 2, advisor=["dyn_est_v2", "dyn_static_br"], seeds=S20, **DYN_KW),
]

PHASES: dict[str, list[dict]] = {
    "part_a": PART_A,
    "part_b": PART_B,
    "part_c": PART_C,
    "part_d": PART_D,
    "part_e": PART_E,
}
