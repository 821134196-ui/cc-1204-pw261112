"""实验场景：80 轮 × 每轮 12 查询，两租户共享 8 个分区。

时间线（分布漂移事件）：
  r1-20  平稳期，两策略积累上一轮经验
  r21    热数据突变 #1：P3 在 T1 视角骤热 ×8（窄范围租户受冲击最大）
  r21    P6 在 T2 视角骤冷 ×0.15（宽范围租户的局部重分布）
  r25-60 渐变漂移：P4 每轮 ×1.05（T1），缓慢变热并跨过 PROBE/PRUNE 边界
  r41    冷启动：P7 上线，T1 基准很热（0.12），无任何历史
  r51    热数据突变 #2：P3 热度回退 ×0.125（恢复冷态），P5 在 T2 骤热 ×5
所有轮次中每分区仅以 0.5 概率回传执行反馈（部分可观测）。

两租户过滤范围不同（model.TENANT_WIDTH）：T1 窄（均值 3，常落在 1 个分区），
T2 宽（均值 22，常覆盖 2-3 个分区，尾部 6-8 个分区时进入全扫区间），
因此同一分区突变对两租户的计划选择影响不同。
"""
from __future__ import annotations

from .model import World

N_ROUNDS = 80
QUERIES_PER_ROUND = 12
N_PARTITIONS = 8
FEEDBACK_PROB = 0.5
ONLINE_ROUND = 41
HOTSPOT_1_ROUND = 21
HOTSPOT_2_ROUND = 51
DRIFT_START, DRIFT_END = 25, 60


def apply_world_events(world: World, round_no: int) -> list[str]:
    """在每轮 *开始时* 施加事件，返回本轮事件描述。"""
    events: list[str] = []
    if round_no == HOTSPOT_1_ROUND:
        world.shift_hotspot((3,), factor=8.0, tenant="T1")
        world.shift_hotspot((6,), factor=0.15, tenant="T2")
        events.append("突变#1: P3(T1)x8 骤热, P6(T2)x0.15 骤冷")
    if DRIFT_START <= round_no <= DRIFT_END:
        world.gradual_drift((4,), per_round=1.05, tenant="T1")
        if round_no == DRIFT_START:
            events.append("渐变漂移开始: P4(T1) 每轮 x1.05")
    if round_no == ONLINE_ROUND:
        world.bring_partition_online(N_PARTITIONS - 1, m_t1=0.12, m_t2=0.03,
                                     round_no=round_no)
        events.append(f"冷启动: P{N_PARTITIONS - 1} 上线 (T1 m=0.12, 无历史)")
    if round_no == HOTSPOT_2_ROUND:
        world.shift_hotspot((3,), factor=0.125, tenant="T1")
        world.shift_hotspot((5,), factor=5.0, tenant="T2")
        events.append("突变#2: P3(T1) 热度回退, P5(T2)x5 骤热")
    return events


def build_world(seed: int) -> World:
    return World(n_partitions=N_PARTITIONS, seed=seed,
                 feedback_prob=FEEDBACK_PROB)
