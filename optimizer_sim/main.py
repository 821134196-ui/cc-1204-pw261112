"""主入口：运行多 seed 试验，输出指标表、CSV 与图表。

用法：
    python -m optimizer_sim.main [--seeds 20] [--outdir outputs]
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .simulate import run_all
from .metrics import aggregate, Agg, PHASES, LEARNED
from .plotting import plot_all
from .scenario import HOTSPOT_1_ROUND

POLICIES = (*LEARNED, "ORACLE")
# 控制台/CSV 用中文标签（图表因运行环境无 CJK 字体而用英文，见 plotting.py）。
LABELS = {
    "GLOBAL_REGRESSION": "全局回归",
    "PARTITION_FEEDBACK": "分区反馈",
    "ORACLE": "Oracle上界",
}


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def print_report(rows, pols, agg, outdir: Path) -> None:
    line = "=" * 78
    print(line)
    print("查询优化器代价选择：全局回归 vs 分区反馈（80 轮 × 12 查询，多 seed 平均）")
    print(line)

    print("\n[1] 总体指标")
    print(f"{'策略':<12}{'误选率':>10}{'相对regret':>12}{'平均探测代价':>14}"
          f"{'探测占比':>10}{'总代价':>12}")
    for p in POLICIES:
        a = agg[p]["overall"]
        print(f"{LABELS[p]:<12}{_pct(a.mispick_rate):>10}"
              f"{_pct(a.regret_pct):>12}{a.avg_probe_cost:>14.1f}"
              f"{_pct(a.probe_calls / a.n):>10}{a.cost:>12.0f}")

    print("\n[2] 分阶段误选率")
    header = f"{'阶段':<22}" + "".join(f"{LABELS[p]:>14}" for p in LEARNED)
    print(header)
    for k, (_, _, name) in enumerate(PHASES):
        cells = "".join(f"{_pct(agg[p][f'phase:{k}'].mispick_rate):>14}"
                        for p in LEARNED)
        print(f"{name:<22}{cells}")

    print("\n[3] 分租户误选率（T1 窄范围 / T2 宽范围）")
    for t in ("T1", "T2"):
        cells = "  ".join(
            f"{LABELS[p]}={_pct(agg[p][f'tenant:{t}'].mispick_rate)}"
            for p in LEARNED)
        print(f"  {t}: {cells}")

    print("\n[4] 冷启动：P7 上线后 10 轮内触及该分区的查询")
    for p in POLICIES:
        a = agg[p].get("cold")
        if a and a.n:
            print(f"  {LABELS[p]:<10} n={a.n:<4} 误选率={_pct(a.mispick_rate):<7}"
                  f"regret={_pct(a.regret_pct):<7} 计划构成={dict(a.plan_counts)}")

    # 冷启动按租户拆分（区分悲观先验在窄/宽查询上的不同后果）。
    print("\n    └ 按租户拆分冷启动误选率：")
    cold_rows = [r for r in rows if r.touches_new_part]
    for t in ("T1", "T2"):
        cells = []
        for p in LEARNED:
            sub = [r for r in cold_rows if r.policy == p and r.tenant == t]
            rate = sum(r.mispick for r in sub) / len(sub) if sub else float("nan")
            cells.append(f"{LABELS[p]}={_pct(rate)}(n={len(sub)})")
        print(f"      {t}: " + "  ".join(cells))

    print("\n[5] Page-Hinkley 漂移报警（分区反馈策略，首个 seed 的时间线）")
    alarms = pols[0].alarms
    print("  " + (", ".join(f"r{r}:{t}-P{p}" for r, t, p in alarms) or "无"))
    timely = [a for a in alarms if a[0] in
              range(HOTSPOT_1_ROUND, HOTSPOT_1_ROUND + 4)]
    print(f"  突变#1 后 3 轮内报警数: {len(timely)}（期望捕捉 T1-P3 骤热）")

    print("\n[6] 探测开销对比（索引探测是最贵的计划）")
    g = agg["GLOBAL_REGRESSION"]["overall"]
    pf = agg["PARTITION_FEEDBACK"]["overall"]
    print(f"  全局回归: 探测 {g.probe_calls} 次, 累计探测代价 {g.probe_cost:.0f}")
    print(f"  分区反馈: 探测 {pf.probe_calls} 次, 累计探测代价 {pf.probe_cost:.0f}")
    delta = (pf.probe_cost - g.probe_cost) / max(g.probe_cost, 1e-9)
    print(f"  分区反馈相对全局回归的探测开销变化: {delta:+.1%}（负=更省）")
    print("\n图表与 CSV 已写入:", outdir)


def write_csv(rows, agg, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "scope", "n", "mispick_rate", "regret_pct",
                    "total_cost", "probe_calls", "probe_cost",
                    "plan_PROBE", "plan_PRUNE", "plan_FULL"])
        for p in POLICIES:
            scopes = [("overall", "overall"),
                      *[(f"phase:{k}", name) for k, (_, _, name) in enumerate(PHASES)],
                      ("tenant:T1", "T1"), ("tenant:T2", "T2"),
                      ("cold", "cold_start_P7")]
            for key, label in scopes:
                a: Agg = agg[p].get(key)
                if not a or a.n == 0:
                    continue
                w.writerow([LABELS[p], label, a.n,
                            round(a.mispick_rate, 4), round(a.regret_pct, 4),
                            round(a.cost, 2), a.probe_calls,
                            round(a.probe_cost, 2),
                            a.plan_counts.get("PROBE", 0),
                            a.plan_counts.get("PRUNE", 0),
                            a.plan_counts.get("FULL", 0)])

    # 逐轮明细（供自行绘图/复核）。
    with (outdir / "per_round.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed_scope", "round", "policy", "tenant", "chosen", "best",
                    "cost", "best_cost", "observed"])
        # rows 跨 seed；写策略×轮的汇总即可，避免文件过大。
        acc = defaultdict(list)
        for r in rows:
            acc[(r.round, r.policy)].append(r)
        for (rd, p), grp in sorted(acc.items()):
            w.writerow(["all_seeds", rd, p, "-",
                        dict(Counter(x.chosen for x in grp)),
                        dict(Counter(x.best for x in grp)),
                        round(sum(x.cost for x in grp), 2),
                        round(sum(x.best_cost for x in grp), 2),
                        sum(x.observed for x in grp)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    rows, pols = run_all(range(args.seeds))
    agg = aggregate(rows, POLICIES)
    print_report(rows, pols, agg, args.outdir)
    write_csv(rows, agg, args.outdir)
    figs = plot_all(rows, agg, args.outdir)
    print("\n生成图表:")
    for p in figs:
        print("  -", p)


if __name__ == "__main__":
    main()
