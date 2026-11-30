"""两种代价估计策略。

优化器对扫描类计划（FULL/PRUNE）的代价可由结构信息精确算出，
唯一的不确定性来自索引探测的命中行数 —— 因此学习问题等价于
*估计每个重叠分区的选择率*，再与固定扫描代价比较。

GlobalRegressionPolicy（全局回归）
    每租户一个在线岭回归：s ≈ w_tenant × 覆盖率，分区身份被池化掉。
    局部热突变被全局样本稀释 → 适应慢；但新分区上线即可用，冷启动好。

PartitionFeedbackPolicy（分区反馈）
    按 (租户, 分区) 维护 EWMA 局部基准，向租户级先验收缩；
    样本不足时用 UCB 抬高探测估计代价（不确定性下偏保守扫描）；
    Page-Hinkley 残差检验识别局部分布漂移，报警后快速重置重学。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .model import (
    FULL, PRUNE, PROBE, PLANS, Query, ExecResult, World,
    SCAN_UNIT, PROBE_UNIT, FULL_FIXED, FULL_SCAN_UNIT, META_PER_PARTITION, SPLIT,
)


def _estimated_costs(world: World, q: Query, s_hat: dict[int, float]) -> dict[str, float]:
    """与 World.plan_cost 同构，但扫描代价是结构已知量，探测用估计选择率。"""
    n_online = sum(1 for p in world.parts if p.online)
    return {
        FULL: FULL_FIXED + FULL_SCAN_UNIT * SPLIT * n_online,
        PRUNE: META_PER_PARTITION * len(q.pids) + SCAN_UNIT * SPLIT * len(q.pids),
        PROBE: PROBE_UNIT * SPLIT * sum(s_hat.get(p, 0.0) for p in q.pids),
    }


def _coverage(q: Query, pid: int) -> float:
    left = max(q.lo, pid * SPLIT)
    right = min(q.hi, (pid + 1) * SPLIT)
    return max(0.0, (right - left) / SPLIT)


class Policy:
    name = "base"

    def select(self, world: World, q: Query) -> str:
        raise NotImplementedError

    def observe(self, world: World, result: ExecResult) -> None:
        raise NotImplementedError


class GlobalRegressionPolicy(Policy):
    """租户级在线岭回归（EWMA 二阶矩），无分区身份、无漂移检测。"""

    name = "GLOBAL_REGRESSION"

    def __init__(self, alpha: float = 0.06, ridge: float = 1e-3):
        self.alpha = alpha                      # EWMA 步长（小 → 平滑但反应慢）
        self.ridge = ridge
        self.A: dict[str, float] = {}           # EWMA(c^2)
        self.b: dict[str, float] = {}           # EWMA(c*s)

    def _w(self, tenant: str) -> float:
        a = self.A.get(tenant, 0.0)
        if a < 1e-12:
            return 0.05                          # 无信息时的朴素先验
        return self.b.get(tenant, 0.0) / (a + self.ridge)

    def select(self, world: World, q: Query) -> str:
        w = self._w(q.tenant)
        s_hat = {p: w * _coverage(q, p) for p in q.pids}
        costs = _estimated_costs(world, q, s_hat)
        return min(PLANS, key=costs.get)

    def observe(self, world: World, result: ExecResult) -> None:
        if not result.observed:
            return
        q = result.query
        for p, s in result.selectivities.items():
            c = _coverage(q, p)
            self.A[q.tenant] = (1 - self.alpha) * self.A.get(q.tenant, 0.0) + self.alpha * c * c
            self.b[q.tenant] = (1 - self.alpha) * self.b.get(q.tenant, 0.0) + self.alpha * c * s


@dataclass
class _LocalStat:
    ewma_m: float = 0.0        # 局部有效基准 m 的 EWMA
    n_eff: float = 0.0         # 等效样本数（EWMA 计数）
    ph_cum: float = 0.0        # Page-Hinkley 累计量
    ph_min: float = 0.0
    cooldown: int = 0          # 报警后冷却轮数，期内不再重复报警


class PartitionFeedbackPolicy(Policy):
    """分区级 EWMA + 先验收缩 + UCB 不确定性 + Page-Hinkley 漂移检测。"""

    name = "PARTITION_FEEDBACK"

    def __init__(self, alpha: float = 0.25, k0: float = 3.0,
                 ucb_z: float = 1.5, ph_lambda: float = 0.01,
                 ph_threshold: float = 0.1, noise_sigma: float = 0.25,
                 m_cold: float = 0.10, k_cold: float = 2.0,
                 ph_cooldown: int = 8):
        self.alpha = alpha
        self.k0 = k0                            # 常规先验等效样本数
        self.ucb_z = ucb_z
        self.ph_lambda = ph_lambda
        self.ph_threshold = ph_threshold
        self.noise_sigma = noise_sigma
        # 冷启动悲观先验：对从未见过的 (租户,分区) 先假设偏热，
        # 宁可安全裁剪也不盲目探测；k_cold 个样本后即让位给局部数据。
        self.m_cold = m_cold
        self.k_cold = k_cold
        self.ph_cooldown = ph_cooldown
        self.local: dict[tuple[str, int], _LocalStat] = {}
        # 租户级先验（EWMA），新分区 / 冷启动时收缩目标。
        self.prior_m: dict[str, float] = {}
        self.prior_n: dict[str, float] = {}
        # 对外暴露的漂移报警记录：(轮次, 租户, 分区)。
        self.alarms: list[tuple[int, str, int]] = []

    # ------------------------------------------------------------------ #
    def _stat(self, key: tuple[str, int]) -> _LocalStat:
        if key not in self.local:
            self.local[key] = _LocalStat()
        return self.local[key]

    def _shrink_estimate(self, tenant: str, pid: int) -> tuple[float, float]:
        """返回 (收缩后的 m 估计, 不确定性标准差)。"""
        st = self._stat((tenant, pid))
        n = st.n_eff
        if n <= 0.0:
            # 冷启动：悲观先验，高估热度 → 倾向安全的扫描类计划。
            return self.m_cold, self.noise_sigma * self.m_cold / math.sqrt(self.k_cold)
        prior = self.prior_m.get(tenant, 0.05)
        m_hat = (self.k0 * prior + n * st.ewma_m) / (self.k0 + n)
        # 观测噪声随有效样本数下降；先验本身带 k0 个等效样本的不确定度。
        sd = self.noise_sigma * max(m_hat, 1e-4) / math.sqrt(self.k0 + n)
        return m_hat, sd

    # ------------------------------------------------------------------ #
    def select(self, world: World, q: Query) -> str:
        s_hat: dict[int, float] = {}
        for p in q.pids:
            c = _coverage(q, p)
            m_hat, sd = self._shrink_estimate(q.tenant, p)
            # UCB：不确定性下高估命中行数 → 抬高 PROBE 代价 → 倾向安全扫描。
            s_hat[p] = max(0.0, (m_hat + self.ucb_z * sd)) * c
        costs = _estimated_costs(world, q, s_hat)
        return min(PLANS, key=costs.get)

    def observe(self, world: World, result: ExecResult) -> None:
        if not result.observed:
            return
        q = result.query
        round_no = world.round_no
        for p, s in result.selectivities.items():
            c = _coverage(q, p)
            if c <= 0.0:
                continue
            eff_m = s / c  # 本次观测隐含的局部基准
            key = (q.tenant, p)
            st = self._stat(key)

            # 1) Page-Hinkley 漂移检测（更新前的预测残差），冷却期内跳过。
            m_pred, _ = self._shrink_estimate(q.tenant, p)
            if st.cooldown > 0:
                st.cooldown -= 1
                st.ph_cum, st.ph_min = 0.0, 0.0
            else:
                st.ph_cum += (eff_m - m_pred) - self.ph_lambda
                st.ph_min = min(st.ph_min, st.ph_cum)
                if st.ph_cum - st.ph_min > self.ph_threshold:
                    self.alarms.append((round_no, q.tenant, p))
                    # 报警：丢弃陈旧局部统计，快速重学（保留先验收缩）。
                    st.ewma_m = eff_m
                    st.n_eff = 1.0
                    st.ph_cum = 0.0
                    st.ph_min = 0.0
                    st.cooldown = self.ph_cooldown
                else:
                    # 2) 局部 EWMA 更新。
                    if st.n_eff <= 0.0:
                        st.ewma_m = eff_m
                    else:
                        st.ewma_m = (1 - self.alpha) * st.ewma_m + self.alpha * eff_m
                    st.n_eff += 1.0

            # 3) 租户级先验更新（慢、池化）。
            old = self.prior_m.get(q.tenant, eff_m)
            self.prior_m[q.tenant] = (1 - 0.05) * old + 0.05 * eff_m
            self.prior_n[q.tenant] = self.prior_n.get(q.tenant, 0.0) + 1.0
