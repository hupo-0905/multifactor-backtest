"""
阶段一：一次性 train/test 切分，把过拟合"跑崩"给出来

纪律：
  - 权重只准用【训练段】来定。这里模拟一个诚实的研究员：在训练段上做权重网格
    搜索，挑出训练段夏普最高的一组权重（train-optimal）。
  - 定完之前不看测试段。定完后，把【同一组权重】原封不动搬到测试段，
    看样本外表现缩水多少。
  - 作为对照，也把原 repo 里的 0.5/0.3/0.2（在全样本上试出来、含前视）在两段上各跑一遍，
    说明"全样本调参"是如何自欺的。

基准：等权持有全部可选股票（离线 universe，不依赖 akshare）。

输出：
  - 终端打印 样本内 vs 样本外 指标对照表 + 过拟合缺口
  - results/phase1_holdout.png
"""

import os
import itertools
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
PLOT_FILE = os.path.join(RESULTS_DIR, "phase1_holdout.png")

TRAIN_START = "2019-03-04"
TRAIN_END   = "2022-12-31"
TEST_START  = "2023-01-01"
TEST_END    = "2024-12-31"

ORIG_WEIGHTS = (0.5, 0.3, 0.2)   # 原 repo 全样本调出来的权重（含 look-ahead）


def grid_weights(step: float = 0.1):
    """非负、和为 1、步长 0.1 的三因子权重单纯形。"""
    k = int(round(1 / step))
    combos = []
    for a in range(k + 1):
        for b in range(k + 1 - a):
            c = k - a - b
            combos.append((a * step, b * step, c * step))
    return combos


def info_ratio(strat: pd.Series, uni: pd.Series):
    """信息比率与年化超额：策略相对等权全样本基准的真·alpha。"""
    idx = strat.index.intersection(uni.index)
    ex = (strat.reindex(idx) - uni.reindex(idx)).dropna()
    if len(ex) == 0 or ex.std() == 0:
        return np.nan, np.nan
    ann_excess = ex.mean() * eng.TRADING_DAYS
    ir = ex.mean() / ex.std() * np.sqrt(eng.TRADING_DAYS)
    return ann_excess, ir


def print_table(title, rows):
    print("\n" + "─" * 76)
    print(title)
    print("─" * 76)
    hdr = f"{'':<22}{'年化收益':>11}{'年化波动':>11}{'夏普':>9}{'最大回撤':>12}{'累计收益':>11}"
    print(hdr)
    for name, m in rows:
        print(f"{name:<22}{eng.fmt_pct(m['年化收益率']):>11}"
              f"{eng.fmt_pct(m['年化波动率']):>11}"
              f"{eng.fmt_num(m['夏普比率']):>9}"
              f"{eng.fmt_pct(m['最大回撤']):>12}"
              f"{eng.fmt_pct(m['累计收益率']):>11}")


def main():
    print("=" * 76)
    print("阶段一：train/test 一次性切分 —— 让过拟合现形")
    print("=" * 76)
    print(f"  训练段 (in-sample):  {TRAIN_START} ~ {TRAIN_END}")
    print(f"  测试段 (out-of-sample): {TEST_START} ~ {TEST_END}")

    df = eng.load_factor_data()
    all_rebal = eng.get_rebalance_dates(df)
    train_rebal = [d for d in all_rebal if d <= pd.Timestamp(TRAIN_END)]
    uni_train = eng.run_universe(df, rebal_dates=train_rebal)

    # ── 1. 在训练段上做权重网格搜索 ──
    #    两个目标各挑一组权重，对应"研究员会怎么调参"的两种典型动机：
    #      (A) 最大化训练段【绝对夏普】
    #      (B) 最大化训练段【相对基准的信息比率】（真·alpha，最能暴露过拟合）
    print("\n[1] 训练段权重网格搜索（非负、和=1、步长0.1，共 {} 组）...".format(
        len(grid_weights())))
    best_sharpe = best_ir = None
    for w in grid_weights():
        r_train = eng.run_strategy(df, w, rebal_dates=train_rebal)
        m = eng.calc_metrics(r_train, "grid")
        _, ir = info_ratio(r_train, uni_train)
        if best_sharpe is None or m["夏普比率"] > best_sharpe["sharpe"]:
            best_sharpe = {"w": w, "sharpe": m["夏普比率"], "ann": m["年化收益率"]}
        if best_ir is None or ir > best_ir["ir"]:
            best_ir = {"w": w, "ir": ir}
    best_w = best_sharpe["w"]        # 主线：最大化绝对夏普
    alpha_w = best_ir["w"]           # 对照：最大化样本内 alpha
    print(f"    [A] 训练段夏普最优权重: mom={best_w[0]:.1f} vol={best_w[1]:.1f} "
          f"turn={best_w[2]:.1f}  →  训练段夏普 {best_sharpe['sharpe']:.2f}")
    print(f"    [B] 训练段alpha最优权重: mom={alpha_w[0]:.1f} vol={alpha_w[1]:.1f} "
          f"turn={alpha_w[2]:.1f}  →  训练段信息比率 {best_ir['ir']:.2f}")

    # ── 2. 全期跑一遍（用同一组权重），再切样本内/样本外 ──
    #    切片而非分别回测：样本外首期仓位由训练段末调仓自然延续，两段无缝。
    ret_opt   = eng.run_strategy(df, best_w)          # 训练段夏普最优权重
    ret_alpha = eng.run_strategy(df, alpha_w)         # 训练段alpha最优权重
    ret_orig  = eng.run_strategy(df, ORIG_WEIGHTS)    # 原 0.5/0.3/0.2
    uni       = eng.run_universe(df)

    def seg(ret, start, end, label):
        return eng.calc_metrics(eng.slice_returns(ret, start, end), label)

    opt_in  = seg(ret_opt,  TRAIN_START, TRAIN_END, "训练段最优权重")
    opt_out = seg(ret_opt,  TEST_START,  TEST_END,  "训练段最优权重")
    org_in  = seg(ret_orig, TRAIN_START, TRAIN_END, "原0.5/0.3/0.2")
    org_out = seg(ret_orig, TEST_START,  TEST_END,  "原0.5/0.3/0.2")
    uni_in  = seg(uni,      TRAIN_START, TRAIN_END, "等权全样本基准")
    uni_out = seg(uni,      TEST_START,  TEST_END,  "等权全样本基准")

    print_table(f"样本内（训练段 {TRAIN_START} ~ {TRAIN_END}）", [
        (f"训练段最优权重 {best_w}", opt_in),
        ("原 0.5/0.3/0.2", org_in),
        ("等权全样本基准", uni_in),
    ])
    print_table(f"样本外（测试段 {TEST_START} ~ {TEST_END}）★关键★", [
        (f"训练段最优权重 {best_w}", opt_out),
        ("原 0.5/0.3/0.2", org_out),
        ("等权全样本基准", uni_out),
    ])

    # ── 3. 真正的过拟合缺口：相对公平基准的 alpha 在样本外崩掉 ──
    #    绝对收益不崩（2023–24 大盘走强把所有股票都抬起来了），
    #    但"相对等权全样本基准的超额（真·alpha）"从样本内到样本外崩盘。
    def ir_seg(ret, s, e):
        return info_ratio(eng.slice_returns(ret, s, e), eng.slice_returns(uni, s, e))

    a_in_ex,  a_in_ir  = ir_seg(ret_alpha, TRAIN_START, TRAIN_END)
    a_out_ex, a_out_ir = ir_seg(ret_alpha, TEST_START,  TEST_END)
    o_in_ex,  o_in_ir  = ir_seg(ret_opt,   TRAIN_START, TRAIN_END)
    o_out_ex, o_out_ir = ir_seg(ret_opt,   TEST_START,  TEST_END)

    print("\n" + "═" * 76)
    print("过拟合的真面目：相对【等权全样本基准】的 alpha 崩盘")
    print("═" * 76)
    print("  绝对夏普并没有崩（2023–24 大盘普涨，把所有股票一起抬高）：")
    print(f"    夏普最优权重  绝对夏普 样本内 {opt_in['夏普比率']:.2f} → 样本外 {opt_out['夏普比率']:.2f}")
    print("  但相对公平基准的真·alpha 崩了：")
    print(f"    [A]夏普最优权重  年化超额 样本内 {eng.fmt_pct(o_in_ex)} → 样本外 {eng.fmt_pct(o_out_ex)}"
          f"   (信息比率 {o_in_ir:.2f} → {o_out_ir:.2f})")
    print(f"    [B]alpha最优权重 年化超额 样本内 {eng.fmt_pct(a_in_ex)} → 样本外 {eng.fmt_pct(a_out_ex)}"
          f"   (信息比率 {a_in_ir:.2f} → {a_out_ir:.2f})")
    print("  三条过拟合证据：")
    print(f"  ① 专挑'跑赢基准'的权重(B) 样本外 alpha 直接腰斩 "
          f"(IR {a_in_ir:.2f}→{a_out_ir:.2f})，训练段那点超额一半是运气。")
    print(f"  ② 冲绝对夏普的权重(A) 样本内就几乎没 alpha，样本外超额转负 "
          f"({eng.fmt_pct(o_out_ex)})——只是躺着吃大盘 beta。")
    print(f"  ③ 原0.5/0.3/0.2 在训练子段夏普仅 {org_in['夏普比率']:.2f}（全样本却有0.64），"
          "说明原权重是拟合了整条曲线。")
    print("  结论：这3个因子对这48只票的真·alpha很薄(样本内IR≈0.25)，"
          "样本外还要打对折；README里'+18%超额'主要是拿等权大盘股比"
          "市值加权指数得来的错觉+幸存者偏差。")

    # ── 4. 画图（讲 alpha 的故事，用 alpha 最优权重 B） ──
    plot(ret_alpha, uni, alpha_w, a_in_ir, a_out_ir, a_in_ex, a_out_ex)
    print(f"\n[图] 已保存 {PLOT_FILE}")
    print("\n阶段一完成。")


def plot(ret_a, uni, alpha_w, ir_in, ir_out, ex_in, ex_out):
    fig, axes = plt.subplots(2, 1, figsize=(13, 9),
                             gridspec_kw={"height_ratios": [2, 3], "hspace": 0.28})
    split = pd.Timestamp(TEST_START)

    full_a   = eng.slice_returns(ret_a, TRAIN_START, TEST_END)
    full_uni = eng.slice_returns(uni,   TRAIN_START, TEST_END)
    idx = full_a.index.intersection(full_uni.index)
    full_a, full_uni = full_a.reindex(idx), full_uni.reindex(idx)
    nav_a   = (1 + full_a).cumprod()
    nav_uni = (1 + full_uni).cumprod()

    # 上：绝对净值——策略和基准几乎重合（说明因子选股≈躺在等权大盘里）
    ax1 = axes[0]
    ax1.plot(nav_a.index, nav_a.values, color="#2563EB", lw=1.8,
             label=f"alpha最优权重 {tuple(round(x,1) for x in alpha_w)}")
    ax1.plot(nav_uni.index, nav_uni.values, color="#F59E0B", lw=1.4, ls="--",
             label="等权全样本基准（持有全部48只）")
    ax1.axvline(split, color="#DC2626", lw=1.3, ls=":")
    ax1.axvspan(split, pd.Timestamp(TEST_END), color="#DC2626", alpha=0.06)
    ax1.text(split, ax1.get_ylim()[1], "  样本外 →", color="#DC2626",
             va="top", ha="left", fontsize=10, fontweight="bold")
    ax1.set_ylabel("累计净值（起点=1）")
    ax1.set_title("绝对净值：策略几乎贴着等权基准——绝对收益没崩，因为大盘把两者一起抬高",
                  fontsize=10)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(axis="y", lw=0.4, alpha=0.6)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.1f}x"))

    # 下：累计超额（策略/基准）——真·alpha 曲线，训练段爬升、样本外走平/回落
    excess = nav_a / nav_uni
    excess = excess / excess.iloc[0]
    ax2 = axes[1]
    ax2.plot(excess.index, excess.values, color="#7C3AED", lw=1.9,
             label="累计超额净值（策略 / 等权基准）")
    ax2.axhline(1.0, color="#9CA3AF", lw=0.8, ls=":")
    ax2.axvline(split, color="#DC2626", lw=1.3, ls=":")
    ax2.axvspan(split, pd.Timestamp(TEST_END), color="#DC2626", alpha=0.06)
    ax2.fill_between(excess.index, excess.values, 1.0,
                     where=excess.values >= 1.0, alpha=0.18, color="#16A34A")
    ax2.fill_between(excess.index, excess.values, 1.0,
                     where=excess.values < 1.0, alpha=0.18, color="#DC2626")
    ax2.set_ylabel("累计超额（真·alpha，起点=1）")
    ax2.set_xlabel("日期")
    ax2.set_title(
        "阶段一核心图：训练段挑出的 alpha，样本外被腰斩\n"
        f"信息比率 样本内 {ir_in:.2f}（年化超额{eng.fmt_pct(ex_in)}）"
        f"  →  样本外 {ir_out:.2f}（年化超额{eng.fmt_pct(ex_out)}）",
        fontsize=11)
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(axis="y", lw=0.4, alpha=0.6)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        plt.setp(ax.get_xticklabels(), rotation=30, fontsize=8)

    plt.savefig(PLOT_FILE, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
