"""查询优化器代价选择模拟器 —— 领域模型。

三种候选计划（plan）：
  * PRUNE : 分区裁剪，只扫与查询范围重叠的分区
  * FULL  : 全扫，扫所有在线分区
  * PROBE : 索引探测，对命中行做索引查找（探测单价远高于逐行扫描）

优化器只能基于 *估计* 的每分区选择率选择计划；真实选择率由 World 持有，
并随热数据突变 / 渐变漂移而变化，优化器只能通过稀疏的执行反馈观测到。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

PRUNE = "PRUNE"
FULL = "FULL"
PROBE = "PROBE"
PLANS = (PRUNE, FULL, PROBE)

# 代价单位：相对代价。顺序扫描一行 1.0；一次索引探测 60.0
# （索引树遍历 + 随机 IO + 回表，远贵于顺序读一行）。
# 该比例下单分区 m≈0.023 是 PROBE 与裁剪/全扫的分界，基准 m 落在其两侧，
# 热突变会把分区推过分界 → 计划选择真正依赖于学到的选择率。
SCAN_UNIT = 1.0
PROBE_UNIT = 60.0
# 分区裁剪每分区有元数据/裁剪开销；全扫顺序读单价更低但要扫全部在线分区。
FULL_SCAN_UNIT = 0.8
META_PER_PARTITION = 4.0
# 全扫额外的固定开销（调度、汇总）。
FULL_FIXED = 15.0

# 两个租户：T1 窄过滤范围（均值 3，通常落在 1 个分区），
# T2 宽过滤范围（均值 22，常覆盖 2–3 个分区，尾部可达 6–8 个 → 全扫区间）。
TENANTS = ("T1", "T2")
TENANT_WIDTH = {"T1": 3.0, "T2": 22.0}
# 租户在查询流中的混合比例。
TENANT_MIX = (0.5, 0.5)

SIGMA = 0.25  # 选择率乘性噪声（对数正态），同一查询内各分区共享一个噪声因子。
SPLIT = 10.0  # 分区键域长度，分区 [10j, 10(j+1))。


@dataclass
class Partition:
    """一个分区的物理状态。

    m_p      : T1 视角的基准选择率（T2 视角存于 World.base_m）
    observed : 该分区本轮是否返回执行反馈（部分可观测性）
    online   : 是否在线（冷启动场景中分区中途上线）
    born_at  : 上线轮次
    """

    pid: int
    m: float
    observed: bool = True
    online: bool = True
    born_at: int = 0


@dataclass
class Query:
    tenant: str
    lo: float
    hi: float
    pids: tuple[int, ...]


@dataclass
class ExecResult:
    """一次执行的结果（策略只能在 observed 时看到）。"""

    query: Query
    plan: str
    true_cost: float
    best_plan: str
    best_cost: float
    # 每个重叠分区的真实选择率（带噪声），供反馈学习。
    selectivities: dict[int, float]
    observed: bool


def overlaps(lo: float, hi: float, pid: int) -> bool:
    return hi > pid * SPLIT and lo < (pid + 1) * SPLIT


class World:
    """真实数据分布 + 代价模型 + 反馈掩码。

    每轮开始调用 ``resample_observations`` 决定本轮哪些分区回传反馈；
    ``issue_query`` 产生带真实选择率的查询；``execute`` 计算三种计划的真实代价。
    """

    def __init__(self, n_partitions: int = 8, seed: int = 0,
                 feedback_prob: float = 0.5):
        self.n = n_partitions
        self.rng = random.Random(seed)
        self.feedback_prob = feedback_prob
        # 初始基准选择率：T1 偏热（0.02 量级），T2 偏冷（0.06 量级）。
        # 注意：两个租户共享物理分区，但租户查询模式不同，基准按 (租户, 分区) 维护。
        self.base_m: dict[tuple[str, int], float] = {}
        for t in TENANTS:
            for p in range(n_partitions):
                center = 0.022 if t == "T1" else 0.055
                self.base_m[(t, p)] = center * math.exp(self.rng.uniform(-0.35, 0.35))
        self.parts: list[Partition] = [
            Partition(pid=p, m=self._m0(p)) for p in range(n_partitions)
        ]
        # P8 初始离线，第 41 轮上线（冷启动事件）。
        for p in self.parts:
            if p.pid >= n_partitions - 1:
                p.online = False
                p.observed = False
        self.round_no = 0

    def _m0(self, pid: int) -> float:
        # 分区对象上的 m 是 T1 视角的基准；T2 视角从 base_m 取。
        return self.base_m[("T1", pid)]

    # ------------------------------------------------------------------ #
    # 分布漂移事件
    # ------------------------------------------------------------------ #
    def shift_hotspot(self, target_pids: tuple[int, ...], factor: float,
                      tenant: str | None = None) -> None:
        """热数据突变：目标分区基准选择率乘以 factor（>1 变热，<1 变冷）。"""
        for t in ((tenant,) if tenant else TENANTS):
            for p in target_pids:
                self.base_m[(t, p)] *= factor
        for p in target_pids:
            self.parts[p].m = self.base_m[("T1", p)]

    def gradual_drift(self, target_pids: tuple[int, ...], per_round: float,
                      tenant: str | None = None) -> None:
        """每轮缓慢乘性漂移。"""
        for t in ((tenant,) if tenant else TENANTS):
            for p in target_pids:
                self.base_m[(t, p)] *= per_round
        for p in target_pids:
            self.parts[p].m = self.base_m[("T1", p)]

    def bring_partition_online(self, pid: int, m_t1: float, m_t2: float,
                               round_no: int) -> None:
        """新分区上线：冷启动。"""
        self.base_m[("T1", pid)] = m_t1
        self.base_m[("T2", pid)] = m_t2
        part = self.parts[pid]
        part.m = m_t1
        part.online = True
        part.born_at = round_no

    # ------------------------------------------------------------------ #
    # 一轮的生命周期
    # ------------------------------------------------------------------ #
    def resample_observations(self) -> None:
        """每轮重新抽取反馈掩码：实测数据只覆盖部分分区。"""
        self.round_no += 1
        for p in self.parts:
            p.observed = p.online and self.rng.random() < self.feedback_prob

    def issue_query(self) -> Query:
        tenant = TENANTS[0] if self.rng.random() < TENANT_MIX[0] else TENANTS[1]
        width = max(0.5, self.rng.expovariate(1.0 / TENANT_WIDTH[tenant]))
        lo = self.rng.uniform(0.0, self.n * SPLIT - width)
        hi = lo + width
        pids = tuple(p.pid for p in self.parts
                     if p.online and overlaps(lo, hi, p.pid))
        return Query(tenant=tenant, lo=lo, hi=hi, pids=pids)

    def expected_selectivities(self, q: Query) -> dict[int, float]:
        """无噪声期望选择率 = 基准 m × 覆盖比例。最优计划与 regret 的基准。"""
        out: dict[int, float] = {}
        for pid in q.pids:
            left = max(q.lo, pid * SPLIT)
            right = min(q.hi, (pid + 1) * SPLIT)
            coverage = max(0.0, (right - left) / SPLIT)
            out[pid] = self.base_m[(q.tenant, pid)] * coverage
        return out

    def true_selectivities(self, q: Query) -> dict[int, float]:
        """真实（含噪）选择率 = 期望 × 共享对数正态噪声因子。

        噪声代表单次执行的行计数波动；策略学到的是含噪样本，
        而最优计划/regret 基准用无噪期望值（见 expected_selectivities）。
        """
        noise = math.exp(self.rng.gauss(0.0, SIGMA))
        return {p: min(1.0, s * noise)
                for p, s in self.expected_selectivities(q).items()}

    def plan_cost(self, q: Query, sels: dict[int, float], plan: str) -> float:
        """三种计划的真实/估计代价（同一公式，估计时传入估计选择率）。

        分区大小 SPLIT 行；sels[p] 为该分区的选择率（命中行占全分区比例）。
        与 policies._estimated_costs 保持同构 —— 扫描代价结构已知，
        学习只影响 PROBE 的命中行数估计。
        """
        if plan == FULL:
            # 全扫：所有在线分区顺序整扫，与查询范围无关，外加固定调度开销。
            n_online = sum(1 for p in self.parts if p.online)
            return FULL_FIXED + FULL_SCAN_UNIT * SPLIT * n_online
        if plan == PRUNE:
            # 分区裁剪：重叠分区整扫 + 每分区元数据裁剪开销。
            return META_PER_PARTITION * len(q.pids) + SCAN_UNIT * SPLIT * len(q.pids)
        # PROBE：只对命中行做索引探测；命中行数 = SPLIT * 选择率。
        return PROBE_UNIT * SPLIT * sum(sels.get(p, 0.0) for p in q.pids)

    def true_m(self, tenant: str, pid: int) -> float:
        return self.base_m[(tenant, pid)]
