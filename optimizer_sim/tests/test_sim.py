"""关键不变量与行为测试。运行：python -m optimizer_sim.tests.test_sim"""
from __future__ import annotations

from ..model import Query, PRUNE, FULL, PROBE, PLANS
from ..simulate import run_trial
from ..scenario import build_world, apply_world_events, HOTSPOT_1_ROUND


def test_cost_ordering_probe_wins_when_cold() -> None:
    """冷分区（低 m）单分区查询：PROBE 应优于 PRUNE。"""
    w = build_world(0)
    q = Query("T1", 5.0, 9.0, (0,))
    w.base_m[("T1", 0)] = 0.01
    s = w.expected_selectivities(q)
    costs = {pl: w.plan_cost(q, s, pl) for pl in PLANS}
    assert costs[PROBE] < costs[PRUNE] < costs[FULL]


def test_cost_ordering_prune_wins_when_hot() -> None:
    """热分区（高 m）单分区查询：PRUNE 应优于 PROBE。"""
    w = build_world(0)
    q = Query("T1", 5.0, 9.0, (0,))
    w.base_m[("T1", 0)] = 0.20
    s = w.expected_selectivities(q)
    costs = {pl: w.plan_cost(q, s, pl) for pl in PLANS}
    assert costs[PRUNE] < costs[PROBE]


def test_full_scan_wins_on_wide_cold_query() -> None:
    """覆盖全部在线分区的宽冷查询：FULL 应优于 PRUNE（顺序读 + 固定开销更省）。"""
    w = build_world(0)
    q = Query("T2", 1.0, 79.0, tuple(range(w.n)))
    for p in range(w.n):
        w.base_m[("T2", p)] = 0.01
    s = w.expected_selectivities(q)
    costs = {pl: w.plan_cost(q, s, pl) for pl in PLANS}
    assert costs[FULL] < costs[PRUNE]


def test_hotspot_changes_base_m() -> None:
    w = build_world(0)
    before = w.true_m("T1", 3)
    w.shift_hotspot((3,), factor=8.0, tenant="T1")
    assert abs(w.true_m("T1", 3) / before - 8.0) < 1e-9
    # 另一租户不受租户定向突变影响。
    other_before_approx = w.true_m("T2", 3)
    w2 = build_world(0)
    assert abs(w2.true_m("T2", 3) - other_before_approx) < 1e-12


def test_feedback_mask_is_partial() -> None:
    """0.5 反馈概率下，一轮内必然出现部分分区无反馈（极大概率）。"""
    w = build_world(0)
    flags = []
    for _ in range(10):
        w.resample_observations()
        flags.append(sum(p.observed for p in w.parts))
    assert 0 < min(flags) < w.n or max(flags) < w.n
    assert all(0 <= f <= w.n for f in flags)


def test_cold_partition_offline_then_online() -> None:
    w = build_world(0)
    last = w.n - 1
    assert not w.parts[last].online
    apply_world_events(w, 41)
    assert w.parts[last].online
    assert w.true_m("T1", last) == 0.12


def test_partition_policy_detects_shock() -> None:
    """突变#1 后 5 轮内，分区反馈应对受冲击的 (T1,P3) 发出 PH 报警。"""
    _, pol = run_trial(seed=3)
    early = [a for a in pol.alarms
             if a[0] in range(HOTSPOT_1_ROUND, HOTSPOT_1_ROUND + 5)
             and a[1] == "T1" and a[2] == 3]
    assert early, f"未检测到 T1-P3 突变，alarms={pol.alarms}"


def test_partition_feedback_beats_global_on_drift_trial() -> None:
    """在漂移场景上，分区反馈整体误选率应低于全局回归（设计目标）。"""
    rows, _ = run_trial(seed=7)
    rates = {}
    for name in ("GLOBAL_REGRESSION", "PARTITION_FEEDBACK"):
        sub = [r for r in rows if r.policy == name]
        rates[name] = sum(r.mispick for r in sub) / len(sub)
    assert rates["PARTITION_FEEDBACK"] < rates["GLOBAL_REGRESSION"]


def test_oracle_never_mispicks() -> None:
    rows, _ = run_trial(seed=11)
    sub = [r for r in rows if r.policy == "ORACLE"]
    assert sum(r.mispick for r in sub) == 0


def test_shared_query_stream_fairness() -> None:
    """同一查询上三策略面对的最优计划一致（共享世界状态）。"""
    rows, _ = run_trial(seed=5)
    by_qid: dict[int, set[str]] = {}
    for r in rows:
        by_qid.setdefault(r.qid, set()).add(r.best)
    assert len(by_qid) > 0
    assert all(len(v) == 1 for v in by_qid.values())


def run_all() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  PASS {t.__name__}")
    print(f"\n{len(tests)} 个测试全部通过。")


if __name__ == "__main__":
    run_all()
