"""
Step 3: 月度调仓回测
逻辑：每月最后一个交易日按 composite 因子选前 20% 股票，等权持有，
      下个月最后交易日再换仓。
输出：data/strategy_returns.csv（每日策略收益率）
"""

import os
import numpy as np
import pandas as pd

DATA_DIR    = "data"
FACTOR_FILE = os.path.join(DATA_DIR, "hs300_with_factors.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "strategy_returns.csv")

# ──────────────────────────────────────────────
# 1. 读取因子数据
# ──────────────────────────────────────────────
print("=" * 55)
print("Step 3: 月度调仓回测")
print("=" * 55)

print("\n[1] 读取因子数据...")
df = pd.read_csv(FACTOR_FILE, dtype={"stock_code": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values(["stock_code", "日期"]).reset_index(drop=True)

print(f"    股票数: {df['stock_code'].nunique()}")
print(f"    日期范围: {df['日期'].min().date()} ~ {df['日期'].max().date()}")

# ──────────────────────────────────────────────
# 2. 计算每只股票的日收益率（基于收盘价 pct_change）
#    shift(0) 即当日收益 = (close_t - close_{t-1}) / close_{t-1}
# ──────────────────────────────────────────────
print("\n[2] 计算日收益率...")
df["daily_ret"] = df.groupby("stock_code")["收盘"].pct_change()

# ──────────────────────────────────────────────
# 3. 确定调仓日：每月最后一个交易日
# ──────────────────────────────────────────────
print("\n[3] 确定月度调仓日...")
all_dates = pd.Series(sorted(df["日期"].unique()), name="日期")
date_df   = all_dates.to_frame()
date_df["ym"] = date_df["日期"].dt.to_period("M")

# 每个自然月内最大日期即为最后一个交易日
rebal_dates = date_df.groupby("ym")["日期"].max().sort_values().tolist()
print(f"    调仓日共 {len(rebal_dates)} 个: {rebal_dates[0].date()} ~ {rebal_dates[-1].date()}")

# ──────────────────────────────────────────────
# 4. 回测主循环
# ──────────────────────────────────────────────
print("\n[4] 开始逐月回测...")

TOP_PCT      = 0.20    # 选前 20% 的股票
MIN_STOCKS   = 5       # 可选股票太少则跳过该调仓日

all_period_returns: list[pd.DataFrame] = []
rebal_log: list[dict] = []

# 逐个调仓日遍历（最后一个调仓日没有下一期，故 [:-1]）
for i, rebal_date in enumerate(rebal_dates[:-1]):
    next_rebal = rebal_dates[i + 1]

    # ── 4a. 在调仓日筛选有 composite 值的股票 ──
    day_snapshot = df[df["日期"] == rebal_date][["stock_code", "composite"]].dropna()

    if len(day_snapshot) < MIN_STOCKS:
        print(f"    [{rebal_date.date()}] 可用股票仅 {len(day_snapshot)} 只，跳过")
        continue

    # ── 4b. 按 composite 降序，取前 20%（向上取整） ──
    n_select = max(1, int(np.ceil(len(day_snapshot) * TOP_PCT)))
    selected_codes = (
        day_snapshot.nlargest(n_select, "composite")["stock_code"].tolist()
    )

    # ── 4c. 持有期：(rebal_date, next_rebal]（不含调仓当日，含下一调仓日） ──
    #    经济含义：调仓日收盘后建仓，次日起享有收益，到下月末收盘卖出
    hold_mask = (df["日期"] > rebal_date) & (df["日期"] <= next_rebal)
    hold_df   = df[hold_mask & df["stock_code"].isin(selected_codes)]

    # ── 4d. 每日等权组合收益 = 所有持仓股当日收益率的均值 ──
    daily_port = (
        hold_df.groupby("日期")["daily_ret"]
               .mean()
               .reset_index()
               .rename(columns={"daily_ret": "strategy_ret"})
    )
    all_period_returns.append(daily_port)

    # 记录调仓日志
    rebal_log.append({
        "调仓日":     rebal_date.date(),
        "下期末":     next_rebal.date(),
        "可选股数":   len(day_snapshot),
        "选中股数":   n_select,
        "选中代码":   ",".join(selected_codes),
    })

# ──────────────────────────────────────────────
# 5. 合并结果并保存
# ──────────────────────────────────────────────
print("\n[5] 合并并保存...")

result = (
    pd.concat(all_period_returns, ignore_index=True)
      .sort_values("日期")
      .reset_index(drop=True)
)
result.to_csv(OUTPUT_FILE, index=False)

# 打印调仓日志（前5行）
log_df = pd.DataFrame(rebal_log)
print("\n调仓记录（前 5 期）：")
print(log_df[["调仓日", "可选股数", "选中股数"]].head(5).to_string(index=False))

print(f"\n策略日收益已保存至: {OUTPUT_FILE}")
print(f"总交易日: {len(result)}")
print(f"日期跨度: {result['日期'].min().date()} ~ {result['日期'].max().date()}")
print(f"日均收益: {result['strategy_ret'].mean():.4%}")
print(f"日收益标准差: {result['strategy_ret'].std():.4%}")
print("\nStep 3 完成！")
