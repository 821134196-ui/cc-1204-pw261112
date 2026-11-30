"""指标聚合：在多 seed 试验上计算误选、regret、探测开销与冷启动代价。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .simulate import QueryRow
from .scenario import (
    N_ROUNDS, ONLINE_ROUND, HOTSPOT_1_ROUND, HOTSPOT_2_ROUND,
)

LEARNED = ("GLOBAL_REGRESSION", "PARTITION_FEEDBACK")

PHASES = [
    (1, 20, "平稳期(积累经验)"),
    (HOTSPOT_1_ROUND, 24, "热突变#1即时响应"),
    (25, ONLINE_ROUND - 1, "渐变漂移期"),
    (ONLINE_ROUND, ONLINE_ROUND + 9, "冷启动窗口(P7上线)"),
    (HOTSPOT_2_ROUND, HOTSPOT_2_ROUND + 9, "热突变#2即时响应"),
    (HOTSPOT_2_ROUND + 10, N_ROUNDS, "恢复/收敛期"),
]


@dataclass
class Agg:
    n: int = 0
    mispicks: int = 0
    cost: float = 0.0
    best_cost: float = 0.0
    probe_cost: float = 0.0
    probe_calls: int = 0
    plan_counts: dict[str, int] = None

    def __post_init__(self):
        if self.plan_counts is None:
            self.plan_counts = defaultdict(int)

    def add(self, r: QueryRow) -> None:
        self.n += 1
        self.mispicks += r.mispick
        self.cost += r.cost
        self.best_cost += r.best_cost
        if r.chosen == "PROBE":
            self.probe_calls += 1
            self.probe_cost += r.cost
        self.plan_counts[r.chosen] += 1

    @property
    def mispick_rate(self) -> float:
        return self.mispicks / max(self.n, 1)

    @property
    def regret_pct(self) -> float:
        return self.cost / max(self.best_cost, 1e-9) - 1.0

    @property
    def avg_probe_cost(self) -> float:
        return self.probe_cost / max(self.probe_calls, 1)


def aggregate(rows: list[QueryRow], policies: tuple[str, ...]) -> dict:
    """返回嵌套字典 agg[policy][维度] -> Agg。维度：overall/phase:k/tenant:t/cold。"""
    out: dict[str, dict[str, Agg]] = {p: defaultdict(Agg) for p in policies}
    for r in rows:
        if r.policy not in out:
            continue
        bucket = out[r.policy]
        bucket["overall"].add(r)
        bucket[f"tenant:{r.tenant}"].add(r)
        for k, (lo, hi, _) in enumerate(PHASES):
            if lo <= r.round <= hi:
                bucket[f"phase:{k}"].add(r)
        if r.touches_new_part:
            bucket["cold"].add(r)
    return out


def adaptation_lag(rows: list[QueryRow], policy: str,
                   event_round: int, target_pid_hint: str = "") -> dict:
    """事件后误选率回落到 5% 以下所需轮数（按轮聚合，取 3 轮滚动）。"""
    per_round: dict[int, list[QueryRow]] = defaultdict(list)
    for r in rows:
        if r.policy == policy and r.round >= event_round:
            per_round[r.round].append(r)
    rates = {rd: sum(x.mispick for x in rr) / len(rr)
             for rd, rr in per_round.items()}
    lag = None
    for rd in sorted(rates):
        window = [rates.get(rd + d, 1.0) for d in range(3)]
        if sum(window) / 3 <= 0.05:
            lag = rd - event_round
            break
    return {"policy": policy, "event_round": event_round, "lag_rounds": lag,
            "first_round_rate": rates.get(event_round, None)}
