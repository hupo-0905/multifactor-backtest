"""
Step 2: 计算多因子并合成综合因子
因子列表：
  - momentum_20  ：过去20日累计收益率（动量因子）
  - low_vol_60   ：过去60日日收益率标准差的负值（低波动因子，越大越好）
  - turnover_20  ：过去20日平均换手率的负值（低流动性因子，越大越好）
合成：composite = 0.5 * momentum_20 + 0.3 * low_vol_60 + 0.2 * turnover_20
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # 非交互模式，避免弹窗
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ──────────────────────────────────────────────
# 0. 路径配置
# ──────────────────────────────────────────────
INPUT_FILE  = "data/hs300_price.csv"
OUTPUT_FILE = "data/hs300_with_factors.csv"
PLOT_FILE   = "results/factor_example.png"
os.makedirs("results", exist_ok=True)

# ──────────────────────────────────────────────
# 1. 读取并整理原始数据
# ──────────────────────────────────────────────
print("=" * 55)
print("Step 2: 计算多因子")
print("=" * 55)

print("\n[1] 读取数据...")
df = pd.read_csv(INPUT_FILE, dtype={"stock_code": str})

# akshare 返回的 stock_code 会丢失前导零（如 000630 → 630）
# 统一补齐为 6 位字符串
df["stock_code"] = df["stock_code"].str.zfill(6)

# 日期转 datetime
df["日期"] = pd.to_datetime(df["日期"])

# 按 股票代码 + 日期 升序排列（时序计算的基础）
df = df.sort_values(["stock_code", "日期"]).reset_index(drop=True)

print(f"    股票数: {df['stock_code'].nunique()}")
print(f"    日期范围: {df['日期'].min().date()} ~ {df['日期'].max().date()}")
print(f"    总行数: {len(df):,}")

# ──────────────────────────────────────────────
# 2. 计算原始因子（在每只股票的时间序列内滚动计算）
# ──────────────────────────────────────────────
print("\n[2] 计算原始因子（按股票分组滚动）...")

def calc_raw_factors(grp: pd.DataFrame) -> pd.DataFrame:
    """对单只股票的时间序列计算三个原始因子。"""
    # 日收益率（简单收益率）
    daily_ret = grp["收盘"].pct_change()

    # 动量因子：过去20日（不含当日）的累计收益率
    # shift(1) 是为了避免未来信息泄露——当日收盘价已知，但因子应基于昨日及更早数据
    grp["momentum_20"] = (
        grp["收盘"].pct_change(periods=20)   # (P_t / P_{t-20}) - 1
    )

    # 低波动因子：过去60日日收益率标准差的 负值
    # 取负值后，"波动越低 → 值越大 → 因子越好"，与动量方向统一
    grp["low_vol_60"] = -(
        daily_ret.rolling(window=60, min_periods=30).std()
    )

    # 低流动性因子：过去20日平均换手率的 负值
    # 取负值后，"换手率越低 → 值越大 → 因子越好"
    grp["turnover_20"] = -(
        grp["换手率"].rolling(window=20, min_periods=10).mean()
    )

    return grp

# groupby + apply 按股票分组计算
df = (
    df.groupby("stock_code", group_keys=False)
      .apply(calc_raw_factors)
)
print("    原始因子计算完成")

# ──────────────────────────────────────────────
# 3. 横截面 Z-Score 标准化
#    每个交易日内，对所有股票做 z-score：(x - mean) / std
#    目的：消除不同因子量纲差异，使均值=0、标准差=1
# ──────────────────────────────────────────────
print("\n[3] 横截面 Z-Score 标准化...")

FACTORS = ["momentum_20", "low_vol_60", "turnover_20"]

def cross_section_zscore(series: pd.Series) -> pd.Series:
    """对单个日期截面内的因子值做 z-score。"""
    mu  = series.mean()
    std = series.std()
    if std == 0 or pd.isna(std):
        return pd.Series(np.nan, index=series.index)
    return (series - mu) / std

for factor in FACTORS:
    z_col = f"{factor}_z"
    df[z_col] = (
        df.groupby("日期")[factor]
          .transform(cross_section_zscore)
    )
    print(f"    {factor} → {z_col} ✓")

# ──────────────────────────────────────────────
# 4. 合成综合因子
#    composite = 0.5 * momentum_z + 0.3 * low_vol_z + 0.2 * turnover_z
# ──────────────────────────────────────────────
print("\n[4] 合成综合因子（权重 0.5 / 0.3 / 0.2）...")

W_MOMENTUM  = 0.5
W_LOW_VOL   = 0.3
W_TURNOVER  = 0.2

df["composite"] = (
    W_MOMENTUM * df["momentum_20_z"]
    + W_LOW_VOL  * df["low_vol_60_z"]
    + W_TURNOVER * df["turnover_20_z"]
)
print("    composite 因子合成完成")

# ──────────────────────────────────────────────
# 5. 统计信息输出
# ──────────────────────────────────────────────
print("\n[5] 因子统计信息（含 composite）")
print("-" * 55)

all_factor_cols = FACTORS + ["composite"]
stats_rows = []
for col in all_factor_cols:
    series = df[col].dropna()
    missing_pct = df[col].isna().mean() * 100
    stats_rows.append({
        "因子":     col,
        "缺失率%":  round(missing_pct, 2),
        "均值":     round(series.mean(), 5),
        "标准差":   round(series.std(),  5),
        "最小值":   round(series.min(),  5),
        "最大值":   round(series.max(),  5),
    })

stats_df = pd.DataFrame(stats_rows).set_index("因子")
print(stats_df.to_string())

# ──────────────────────────────────────────────
# 6. 保存结果
# ──────────────────────────────────────────────
print(f"\n[6] 保存结果到 {OUTPUT_FILE} ...")
df.to_csv(OUTPUT_FILE, index=False)
print(f"    已保存  行数={len(df):,}  列数={len(df.columns)}")
print(f"    列名: {df.columns.tolist()}")

# ──────────────────────────────────────────────
# 7. 绘图：某只股票的 composite 因子时序曲线
#    优先使用数据量最多的股票，若数据集包含 600519 则优先选它
# ──────────────────────────────────────────────
print(f"\n[7] 绘制 composite 因子时序图...")

# 选择示例股票
PREFER_CODE = "600519"
all_codes = df["stock_code"].unique().tolist()
if PREFER_CODE in all_codes:
    plot_code = PREFER_CODE
    plot_name = "贵州茅台"
else:
    # 选数据行数最多的股票
    plot_code = (
        df.groupby("stock_code")["composite"]
          .count()
          .idxmax()
    )
    plot_name = plot_code   # 无额外名称信息时用代码代替

print(f"    示例股票: {plot_code}（{plot_name}）")

plot_df = (
    df[df["stock_code"] == plot_code]
      .dropna(subset=["composite"])
      .sort_values("日期")
)

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                          gridspec_kw={"height_ratios": [2, 1]})
fig.suptitle(
    f"综合因子（composite）时序  |  股票 {plot_code}（{plot_name}）\n"
    f"权重：动量×0.5 + 低波动×0.3 + 低流动性×0.2",
    fontsize=13
)

# 上图：composite 因子走势
ax1 = axes[0]
ax1.plot(plot_df["日期"], plot_df["composite"],
         color="#2563EB", linewidth=1.2, label="composite")
ax1.axhline(0, color="gray", linewidth=0.8, linestyle="--")
ax1.fill_between(plot_df["日期"], plot_df["composite"], 0,
                  where=plot_df["composite"] >= 0,
                  alpha=0.25, color="#16A34A", label="正值（相对强势）")
ax1.fill_between(plot_df["日期"], plot_df["composite"], 0,
                  where=plot_df["composite"] < 0,
                  alpha=0.25, color="#DC2626", label="负值（相对弱势）")
ax1.set_ylabel("composite 因子（z-score）")
ax1.legend(loc="upper left", fontsize=9)
ax1.grid(axis="y", linewidth=0.4, alpha=0.6)

# 下图：收盘价走势（对比参照）
ax2 = axes[1]
ax2.plot(plot_df["日期"], plot_df["收盘"],
         color="#7C3AED", linewidth=1.2, label="收盘价（前复权）")
ax2.set_ylabel("收盘价（元）")
ax2.set_xlabel("日期")
ax2.legend(loc="upper left", fontsize=9)
ax2.grid(axis="y", linewidth=0.4, alpha=0.6)

# X 轴日期格式
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig(PLOT_FILE, dpi=150, bbox_inches="tight")
plt.close()
print(f"    图表已保存至 {PLOT_FILE}")

print("\n" + "=" * 55)
print("Step 2 完成！")
print("=" * 55)
