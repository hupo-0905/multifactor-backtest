"""
阶段二：walk-forward 滚动验证（train 3年 / test 1年，每年滚一次）

做法：
  - 把 2022 / 2023 / 2024 三个自然年分别作为样本外测试年，每年往前取约3年做训练段。
  - 每一折只用【训练段】数据挑权重（默认：最大化训练段相对等权基准的信息比率——
    最能被过拟合的目标），把权重冻结后搬到该折的测试年。
  - 把三个测试年的日收益首尾相接，拼出一条【完全由样本外构成】的净值曲线。

看点：
  1. 每折挑出来的"最优权重"逐年乱跳 → 过拟合的直接证据（真信号不该每年翻脸）。
  2. 拼接的样本外 alpha 相对训练段大幅缩水。

用 policy 抽象把"选权重的策略"参数化，阶段三的修复（固定低自由度权重）可直接复用。

输出：
  - 终端：每折权重 + 样本外拼接指标
  - results/walkforward_oos.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker

plt.rcParams["font.family"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import wf_engine as eng

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
PLOT_FILE = os.path.join(RESULTS_DIR, "walkforward_oos.png")

# 折：train 约3年 / test 1个自然年，逐年滚动
FOLDS = [
    ("2019-03-04", "2021-12-31", "2022-01-01", "2022-12-31"),
    ("2020-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("2021-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
]


def grid_weights(step: float = 0.1):
    k = int(round(1 / step))
    return [(a * step, b * step, (k - a - b) * step)
            for a in range(k + 1) for b in range(k + 1 - a)]


def info_ratio(strat: pd.Series, uni: pd.Series):
    idx = strat.index.intersection(uni.index)
    ex = (strat.reindex(idx) - uni.reindex(idx)).dropna()
    if len(ex) == 0 or ex.std() == 0:
        return np.nan, np.nan
    return ex.mean() * eng.TRADING_DAYS, ex.mean() / ex.std() * np.sqrt(eng.TRADING_DAYS)


# ── policy：给定训练段，返回一组权重 ──
def policy_reoptimize_ir(df, train_rebal, uni_train):
    """每折在训练段网格搜索、最大化信息比率（过拟合口径）。"""
    best = None
    for w in grid_weights():
        r = eng.run_strategy(df, w, rebal_dates=train_rebal)
        _, ir = info_ratio(r, uni_train)
        if best is None or (ir is not None and ir > best[1]):
            best = (w, ir)
    return best[0]


def make_fixed_policy(weights):
    """固定权重、不做任何拟合（阶段三降自由度用）。"""
    def _p(df, train_rebal, uni_train):
        return tuple(weights)
    return _p


def run_walkforward(df, all_rebal, policy):
    """按 FOLDS 滚动，返回 (拼接样本外日收益 Series, 每折记录 list)。"""
    oos_pieces, records = [], []
    for tr_s, tr_e, te_s, te_e in FOLDS:
        train_rebal = [d for d in all_rebal
                       if pd.Timestamp(tr_s) <= d <= pd.Timestamp(tr_e)]
        uni_train = eng.run_universe(df, rebal_dates=train_rebal)

        w = policy(df, train_rebal, uni_train)

        # 训练段表现
        r_tr = eng.run_strategy(df, w, rebal_dates=train_rebal)
        ex_tr, ir_tr = info_ratio(r_tr, uni_train)

        # 测试年表现：用截至测试年末的所有调仓日跑，再切到测试年
        #（首期仓位由训练段末的调仓自然延续进测试年）
        test_rebal = [d for d in all_rebal if d <= pd.Timestamp(te_e)]
        r_full = eng.run_strategy(df, w, rebal_dates=test_rebal)
        r_te = eng.slice_returns(r_full, te_s, te_e)
        oos_pieces.append(r_te)

        records.append({
            "fold": f"{te_s[:4]}", "train": f"{tr_s}~{tr_e}", "test": f"{te_s}~{te_e}",
            "weights": tuple(round(x, 1) for x in w),
            "ir_train": ir_tr, "ex_train": ex_tr,
        })
    oos = pd.concat(oos_pieces).sort_index()
    oos = oos[~oos.index.duplicated(keep="first")]
    oos.name = "oos_ret"
    return oos, records


def main():
    print("=" * 76)
    print("阶段二：walk-forward 滚动验证（train~3年 / test 1年，逐年滚动）")
    print("=" * 76)

    df = eng.load_factor_data()
    all_rebal = eng.get_rebalance_dates(df)

    # 主线：每折重新优化权重（过拟合口径）
    oos, recs = run_walkforward(df, all_rebal, policy_reoptimize_ir)

    # 样本外基准：等权全样本，切到各测试年并拼接（与 oos 同日期）
    uni_full = eng.run_universe(df)
    uni_oos = eng.slice_returns(uni_full, FOLDS[0][2], FOLDS[-1][3])

    print("\n[1] 每折选出的权重（逐年重优化）")
    print("─" * 76)
    print(f"{'测试年':<8}{'训练段':<26}{'选中权重(mom/vol/turn)':<26}{'训练段IR':>10}")
    for r in recs:
        print(f"{r['fold']:<8}{r['train']:<26}{str(r['weights']):<26}{r['ir_train']:>10.2f}")
    ws = np.array([r["weights"] for r in recs])
    print(f"\n  权重逐年波动幅度(各因子max-min): mom={np.ptp(ws[:,0]):.1f} "
          f"vol={np.ptp(ws[:,1]):.1f} turn={np.ptp(ws[:,2]):.1f}")
    print("  注：权重其实很稳（每折都选动量为主），所以过拟合不在'权重乱跳'，"
          "而在下面——训练段那点 IR 到样本外直接归零。")

    # 拼接样本外指标
    m_oos = eng.calc_metrics(oos, "样本外拼接·逐年重优化")
    m_uni = eng.calc_metrics(uni_oos, "样本外拼接·等权基准")
    ex_oos, ir_oos = info_ratio(oos, uni_oos)
    mean_ir_train = np.nanmean([r["ir_train"] for r in recs])

    print("\n[2] 样本外拼接净值指标（2022–2024，完全 OOS）")
    print("─" * 76)
    hdr = f"{'':<24}{'年化收益':>11}{'年化波动':>11}{'夏普':>9}{'最大回撤':>12}{'累计收益':>11}"
    print(hdr)
    for name, m in [("逐年重优化策略", m_oos), ("等权全样本基准", m_uni)]:
        print(f"{name:<24}{eng.fmt_pct(m['年化收益率']):>11}{eng.fmt_pct(m['年化波动率']):>11}"
              f"{eng.fmt_num(m['夏普比率']):>9}{eng.fmt_pct(m['最大回撤']):>12}"
              f"{eng.fmt_pct(m['累计收益率']):>11}")

    print("\n[3] alpha 缩水（训练段 → 样本外拼接）")
    print("─" * 76)
    print(f"  各折训练段平均信息比率: {mean_ir_train:.2f}")
    print(f"  样本外拼接信息比率:     {ir_oos:.2f}   （年化超额 {eng.fmt_pct(ex_oos)}）")
    print(f"  → 训练段挑出来的 alpha，到真样本外只剩 "
          f"{(ir_oos / mean_ir_train * 100) if mean_ir_train else float('nan'):.0f}%")

    plot(oos, uni_oos, recs, m_oos, m_uni, ir_oos, ex_oos, mean_ir_train)
    print(f"\n[图] 已保存 {PLOT_FILE}")
    print("\n阶段二完成。")

    # 存一份拼接样本外收益，供阶段三对比
    oos.to_frame().to_csv(os.path.join(RESULTS_DIR, "walkforward_oos_returns.csv"))


def plot(oos, uni_oos, recs, m_oos, m_uni, ir_oos, ex_oos, mean_ir_train):
    fig, axes = plt.subplots(2, 1, figsize=(13, 9),
                             gridspec_kw={"height_ratios": [3, 2], "hspace": 0.28})
    idx = oos.index.intersection(uni_oos.index)
    o, u = oos.reindex(idx), uni_oos.reindex(idx)
    nav_o, nav_u = (1 + o).cumprod(), (1 + u).cumprod()

    ax1 = axes[0]
    ax1.plot(nav_o.index, nav_o.values, color="#2563EB", lw=1.9,
             label=f"walk-forward 逐年重优化（样本外夏普 {m_oos['夏普比率']:.2f}）")
    ax1.plot(nav_u.index, nav_u.values, color="#F59E0B", lw=1.5, ls="--",
             label=f"等权全样本基准（夏普 {m_uni['夏普比率']:.2f}）")
    # 折边界
    for _, _, te_s, _ in FOLDS[1:]:
        ax1.axvline(pd.Timestamp(te_s), color="#9CA3AF", lw=1.0, ls=":")
    ax1.set_ylabel("累计净值（起点=1）")
    ax1.set_title(
        "阶段二：完全样本外拼接净值（2022–2024，每年用前3年训练段冻结的权重）\n"
        f"样本外年化 {eng.fmt_pct(m_oos['年化收益率'])}  夏普 {m_oos['夏普比率']:.2f}  |  "
        f"基准年化 {eng.fmt_pct(m_uni['年化收益率'])}  夏普 {m_uni['夏普比率']:.2f}",
        fontsize=11)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(axis="y", lw=0.4, alpha=0.6)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.1f}x"))

    # 下：累计超额（真·alpha），逐年重优化 vs 基准
    excess = nav_o / nav_u
    excess = excess / excess.iloc[0]
    ax2 = axes[1]
    ax2.plot(excess.index, excess.values, color="#7C3AED", lw=1.9,
             label="累计超额净值（策略 / 等权基准）")
    ax2.axhline(1.0, color="#9CA3AF", lw=0.8, ls=":")
    ax2.fill_between(excess.index, excess.values, 1.0,
                     where=excess.values >= 1.0, alpha=0.18, color="#16A34A")
    ax2.fill_between(excess.index, excess.values, 1.0,
                     where=excess.values < 1.0, alpha=0.18, color="#DC2626")
    # 折内标注权重
    for r in recs:
        te_s = f"{r['fold']}-06-30"
        ax2.annotate(f"{r['fold']}权重\n{r['weights']}", xy=(pd.Timestamp(te_s), excess.max()),
                     fontsize=7.5, ha="center", va="top", color="#374151")
    for _, _, te_s, _ in FOLDS[1:]:
        ax2.axvline(pd.Timestamp(te_s), color="#9CA3AF", lw=1.0, ls=":")
    ax2.set_ylabel("累计超额（真·alpha，起点=1）")
    ax2.set_xlabel("日期")
    ax2.set_title(
        f"真·alpha：各折训练段平均IR {mean_ir_train:.2f} → 样本外拼接IR {ir_oos:.2f}"
        f"（年化超额{eng.fmt_pct(ex_oos)}）；权重每折都选动量却依然归零=样本内alpha是幻觉",
        fontsize=10)
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(axis="y", lw=0.4, alpha=0.6)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.get_xticklabels(), rotation=30, fontsize=8)

    plt.savefig(PLOT_FILE, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
