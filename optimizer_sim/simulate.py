"""模拟驱动：同一查询流上并行评估多个策略。

公平性保证：每个查询的真实选择率只抽样一次，三种计划的真实代价只算一次，
所有策略基于同一份世界状态决策并接收同一份反馈（反馈掩码按轮共享）。
"""
from __future__ import annotations

from dataclasses import dataclass

from .model import (
    World, Query, ExecResult, PLANS,
)
from .policies import (
    Policy, GlobalRegressionPolicy, PartitionFeedbackPolicy,
    _coverage, _estimated_costs,
)
from .scenario import (
    N_ROUNDS, QUERIES_PER_ROUND, build_world, apply_world_events,
    ONLINE_ROUND,
)


class OraclePolicy(Policy):
    """上帝视角：直接使用真实 m，作为最优计划上界（不参与学习对比的公平性）。"""

    name = "ORACLE"

    def select(self, world: World, q: Query) -> str:
        s_hat = {p: world.true_m(q.tenant, p) * _coverage(q, p) for p in q.pids}
        costs = _estimated_costs(world, q, s_hat)
        return min(PLANS, key=costs.get)

    def observe(self, world: World, result: ExecResult) -> None:
        pass


@dataclass
class QueryRow:
    qid: int
    round: int
    tenant: str
    policy: str
    chosen: str
    best: str
    cost: float
    best_cost: float
    observed: bool
    touches_new_part: bool
    probe_cost: float

    @property
    def mispick(self) -> int:
        return int(self.chosen != self.best)

    @property
    def regret_ratio(self) -> float:
        return self.cost / max(self.best_cost, 1e-9) - 1.0


def _build_policies() -> list[Policy]:
    return [
        GlobalRegressionPolicy(),
        PartitionFeedbackPolicy(),
        OraclePolicy(),
    ]


def run_trial(seed: int) -> tuple[list[QueryRow], PartitionFeedbackPolicy]:
    world = build_world(seed=seed)
    policies = _build_policies()
    rows: list[QueryRow] = []
    event_log: dict[int, list[str]] = {}
    qid = 0

    for round_no in range(1, N_ROUNDS + 1):
        events = apply_world_events(world, round_no)
        if events:
            event_log[round_no] = events
        world.resample_observations()  # 本轮反馈掩码，对所有策略一致

        for _ in range(QUERIES_PER_ROUND):
            qid += 1
            q = world.issue_query()
            # 真实世界只抽样一次：含噪真实选择率 + 无噪期望选择率。
            sels = world.true_selectivities(q)
            exp_sels = world.expected_selectivities(q)
            # 实际执行代价（含噪）与最优计划基准（无噪期望）分开。
            real_costs = {pl: world.plan_cost(q, sels, pl) for pl in PLANS}
            exp_costs = {pl: world.plan_cost(q, exp_sels, pl) for pl in PLANS}
            best = min(exp_costs, key=exp_costs.get)
            observed = all(world.parts[p].observed for p in q.pids) and len(q.pids) > 0
            new_pid = world.n - 1
            touches_new = (new_pid in q.pids
                           and world.parts[new_pid].online
                           and round_no < ONLINE_ROUND + 10)

            for pol in policies:
                chosen = pol.select(world, q)
                result = ExecResult(
                    query=q, plan=chosen, true_cost=real_costs[chosen],
                    best_plan=best, best_cost=exp_costs[best],
                    selectivities=dict(sels), observed=observed,
                )
                pol.observe(world, result)
                rows.append(QueryRow(
                    qid=qid,
                    round=round_no, tenant=q.tenant, policy=pol.name,
                    chosen=chosen, best=best, cost=real_costs[chosen],
                    best_cost=exp_costs[best], observed=observed,
                    touches_new_part=touches_new,
                    probe_cost=real_costs[chosen] if chosen == "PROBE" else 0.0,
                ))

    partition_pol = next(p for p in policies
                         if isinstance(p, PartitionFeedbackPolicy))
    partition_pol.event_log = event_log  # type: ignore[attr-defined]
    return rows, partition_pol


def run_all(seeds: range) -> tuple[list[QueryRow], list[PartitionFeedbackPolicy]]:
    all_rows: list[QueryRow] = []
    pols: list[PartitionFeedbackPolicy] = []
    for seed in seeds:
        rows, pol = run_trial(seed)
        all_rows.extend(rows)
        pols.append(pol)
    return all_rows, pols
