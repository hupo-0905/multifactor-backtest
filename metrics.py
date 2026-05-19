"""
Step 4: 策略绩效评估 + 基准对比 + 净值曲线图
基准：沪深300指数（000300）
指标：年化收益率、年化波动率、夏普比率、最大回撤
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import akshare as ak

# ── 字体：使用 macOS 自带 Arial Unicode MS，支持中文 ──
plt.rcParams["font.family"]      = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False   # 负号正常显示

DATA_DIR    = "data"
RESULTS_DIR = "results"
STRAT_FILE  = os.path.join(DATA_DIR, "strategy_returns.csv")
PLOT_FILE   = os.path.join(RESULTS_DIR, "strategy_vs_benchmark.png")
os.makedirs(RESULTS_DIR, exist_ok=True)

RISK_FREE_RATE = 0.025   # 无风险利率 2.5%（年化）
TRADING_DAYS   = 252     # 年化基数

# ══════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════

def calc_metrics(daily_ret: pd.Series, label: str = "") -> dict:
    """
    输入日收益率序列，返回 5 个绩效指标字典。
    daily_ret: 小数形式（0.01 表示 1%），索引为日期
    """
    ret = daily_ret.dropna()
    n   = len(ret)

    # 累计净值（从 1 开始）
    nav = (1 + ret).cumprod()

    # 1. 年化收益率 = (终值/始值)^(252/N) - 1
    total_return     = nav.iloc[-1] - 1
    annualized_ret   = (1 + total_return) ** (TRADING_DAYS / n) - 1

    # 2. 年化波动率 = 日收益标准差 × sqrt(252)
    annualized_vol   = ret.std() * np.sqrt(TRADING_DAYS)

    # 3. 夏普比率 = (年化收益 - 无风险利率) / 年化波动率
    sharpe           = (annualized_ret - RISK_FREE_RATE) / annualized_vol

    # 4. 最大回撤 = max((历史最高净值 - 当日净值) / 历史最高净值)
    rolling_max      = nav.cummax()
    drawdown         = (nav - rolling_max) / rolling_max
    max_drawdown     = drawdown.min()   # 负值，回撤越深越小

    return {
        "标的":        label,
        "年化收益率":  annualized_ret,
        "年化波动率":  annualized_vol,
        "夏普比率":    sharpe,
        "最大回撤":    max_drawdown,
        "累计收益率":  total_return,
        "交易日数":    n,
    }


def fmt(v: float, pct: bool = True) -> str:
    """格式化输出：百分比或小数。"""
    return f"{v * 100:.2f}%" if pct else f"{v:.4f}"


# ══════════════════════════════════════════════
# 1. 读取策略日收益
# ══════════════════════════════════════════════
print("=" * 58)
print("Step 4: 绩效评估 & 基准对比")
print("=" * 58)

print("\n[1] 读取策略日收益...")
strat_df = pd.read_csv(STRAT_FILE)
strat_df["日期"] = pd.to_datetime(strat_df["日期"])
strat_df = strat_df.sort_values("日期").set_index("日期")
strat_ret = strat_df["strategy_ret"]

start_date = strat_ret.index.min()
end_date   = strat_ret.index.max()
print(f"    策略期间: {start_date.date()} ~ {end_date.date()}  ({len(strat_ret)} 个交易日)")

# ══════════════════════════════════════════════
# 2. 下载沪深300基准数据
# ══════════════════════════════════════════════
print("\n[2] 下载沪深300指数（000300）作为基准...")
try:
    # stock_zh_index_daily 返回全历史，列名为英文（date/close）
    bm_raw = ak.stock_zh_index_daily(symbol="sh000300")
    bm_raw["date"] = pd.to_datetime(bm_raw["date"])
    bm_raw = (
        bm_raw.set_index("date")
              .sort_index()
              .loc[start_date : end_date]   # 截取策略区间
    )
    bm_ret = bm_raw["close"].pct_change().dropna()
    bm_ret.name = "benchmark_ret"
    print(f"    基准数据: {bm_ret.index.min().date()} ~ {bm_ret.index.max().date()}  ({len(bm_ret)} 个交易日)")
except Exception as e:
    print(f"    [警告] 基准下载失败: {e}")
    print("    使用零收益序列作为占位基准")
    bm_ret = pd.Series(0.0, index=strat_ret.index, name="benchmark_ret")

# ══════════════════════════════════════════════
# 3. 对齐日期（取策略与基准的交集）
# ══════════════════════════════════════════════
print("\n[3] 对齐日期...")
common_idx = strat_ret.index.intersection(bm_ret.index)
strat_ret  = strat_ret.reindex(common_idx)
bm_ret     = bm_ret.reindex(common_idx)
print(f"    对齐后交易日数: {len(common_idx)}")

# ══════════════════════════════════════════════
# 4. 计算绩效指标
# ══════════════════════════════════════════════
print("\n[4] 计算绩效指标...")
strat_metrics = calc_metrics(strat_ret, label="多因子策略")
bm_metrics    = calc_metrics(bm_ret,    label="沪深300基准")

# ── 打印对比表 ──
print("\n" + "─" * 52)
print(f"{'指标':<14} {'多因子策略':>16} {'沪深300基准':>16}")
print("─" * 52)
metrics_keys = [
    ("累计收益率",  "累计收益率",  True),
    ("年化收益率",  "年化收益率",  True),
    ("年化波动率",  "年化波动率",  True),
    ("夏普比率",    "夏普比率",    False),
    ("最大回撤",    "最大回撤",    True),
]
for label, key, is_pct in metrics_keys:
    sv = strat_metrics[key]
    bv = bm_metrics[key]
    print(f"{label:<14} {fmt(sv, is_pct):>16} {fmt(bv, is_pct):>16}")
print("─" * 52)
print(f"{'交易日数':<14} {strat_metrics['交易日数']:>16} {bm_metrics['交易日数']:>16}")

# ══════════════════════════════════════════════
# 5. 绘制累计净值曲线
# ══════════════════════════════════════════════
print(f"\n[5] 绘制净值曲线，保存至 {PLOT_FILE} ...")

strat_nav = (1 + strat_ret).cumprod()
bm_nav    = (1 + bm_ret).cumprod()

fig, axes = plt.subplots(
    2, 1, figsize=(13, 8), sharex=True,
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08}
)

# ── 上图：累计净值 ──
ax1 = axes[0]
ax1.plot(strat_nav.index, strat_nav.values,
         color="#2563EB", linewidth=1.8, label="多因子策略")
ax1.plot(bm_nav.index,   bm_nav.values,
         color="#F59E0B", linewidth=1.5, linestyle="--", label="沪深300基准")
ax1.axhline(1.0, color="#9CA3AF", linewidth=0.8, linestyle=":")
ax1.set_ylabel("累计净值", fontsize=11)
ax1.set_title(
    "多因子选股策略 vs 沪深300  |  2019–2024  |  月度调仓 · 等权持仓\n"
    f"策略年化: {fmt(strat_metrics['年化收益率'])}  "
    f"夏普: {strat_metrics['夏普比率']:.2f}  "
    f"最大回撤: {fmt(strat_metrics['最大回撤'])}  |  "
    f"基准年化: {fmt(bm_metrics['年化收益率'])}  "
    f"夏普: {bm_metrics['夏普比率']:.2f}  "
    f"最大回撤: {fmt(bm_metrics['最大回撤'])}",
    fontsize=10, pad=10
)
ax1.legend(loc="upper left", fontsize=10)
ax1.grid(axis="y", linewidth=0.4, alpha=0.6)
ax1.yaxis.set_major_formatter(
    matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.1f}x")
)

# ── 下图：策略相对基准的超额净值（策略净值 / 基准净值） ──
ax2 = axes[1]
excess_nav = strat_nav / bm_nav
ax2.plot(excess_nav.index, excess_nav.values,
         color="#7C3AED", linewidth=1.3, label="超额净值（策略/基准）")
ax2.axhline(1.0, color="#9CA3AF", linewidth=0.8, linestyle=":")
ax2.fill_between(excess_nav.index, excess_nav.values, 1.0,
                  where=excess_nav.values >= 1.0,
                  alpha=0.2, color="#16A34A")
ax2.fill_between(excess_nav.index, excess_nav.values, 1.0,
                  where=excess_nav.values < 1.0,
                  alpha=0.2, color="#DC2626")
ax2.set_ylabel("超额净值", fontsize=10)
ax2.set_xlabel("日期", fontsize=10)
ax2.legend(loc="upper left", fontsize=9)
ax2.grid(axis="y", linewidth=0.4, alpha=0.6)

# ── X 轴格式 ──
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, fontsize=9)

import matplotlib.ticker
plt.savefig(PLOT_FILE, dpi=150, bbox_inches="tight")
plt.close()
print(f"    图表已保存")

# ══════════════════════════════════════════════
# 6. 超额收益摘要（方便写简历）
# ══════════════════════════════════════════════
excess_ann = strat_metrics["年化收益率"] - bm_metrics["年化收益率"]
excess_sharpe = strat_metrics["夏普比率"] - bm_metrics["夏普比率"]

print("\n" + "═" * 58)
print("简历数据摘要")
print("═" * 58)
print(f"  回测区间:      {common_idx.min().date()} ~ {common_idx.max().date()}")
print(f"  策略累计收益:  {fmt(strat_metrics['累计收益率'])}")
print(f"  基准累计收益:  {fmt(bm_metrics['累计收益率'])}")
print(f"  策略年化收益:  {fmt(strat_metrics['年化收益率'])}")
print(f"  基准年化收益:  {fmt(bm_metrics['年化收益率'])}")
print(f"  年化超额收益:  {fmt(excess_ann)}")
print(f"  策略夏普比率:  {strat_metrics['夏普比率']:.2f}")
print(f"  基准夏普比率:  {bm_metrics['夏普比率']:.2f}")
print(f"  超额夏普:      {excess_sharpe:.2f}")
print(f"  策略最大回撤:  {fmt(strat_metrics['最大回撤'])}")
print(f"  基准最大回撤:  {fmt(bm_metrics['最大回撤'])}")
print("═" * 58)
print("\nStep 4 完成！")
