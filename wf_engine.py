"""
wf_engine.py —— 可复用的离线回测引擎（供样本外/walk-forward 验证使用）

设计要点：
  1. 因子 z-score 已在 hs300_with_factors.csv 中按【每日截面】算好
     （momentum_20_z / low_vol_60_z / turnover_20_z），因此可以对任意权重
     重新合成 composite，而无需重算因子——过拟合只来自"权重的选择"，
     引擎本身不引入前视信息。
  2. 因子在调仓日（月末收盘）已知，建仓在收盘后、次日起享有收益，故无 look-ahead。
  3. 不依赖 akshare：基准用"等权持有全部可选股票"（investable universe）作为
     离线市场基准，完全由本地数据构成。

核心函数：
  load_factor_data()                  读入含 z 列的因子表
  get_rebalance_dates(df)             月末调仓日列表
  run_strategy(df, weights)           给定权重 → 全期每日策略收益率 Series
  run_universe(df)                    等权全样本基准 → 全期每日收益率 Series
  slice_returns(ret, start, end)      按日期切片（用于分样本内/样本外）
  calc_metrics(daily_ret, label)      年化/波动/夏普/回撤等指标
"""

import os
import numpy as np
import pandas as pd

DATA_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FACTOR_FILE = os.path.join(DATA_DIR, "hs300_with_factors.csv")

Z_COLS = ["momentum_20_z", "low_vol_60_z", "turnover_20_z"]

RISK_FREE_RATE = 0.025
TRADING_DAYS   = 252
TOP_PCT        = 0.20
MIN_STOCKS     = 5


# ──────────────────────────────────────────────
# 数据加载
# ──────────────────────────────────────────────
def load_factor_data() -> pd.DataFrame:
    df = pd.read_csv(FACTOR_FILE, dtype={"stock_code": str})
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values(["stock_code", "日期"]).reset_index(drop=True)
    df["daily_ret"] = df.groupby("stock_code")["收盘"].pct_change()
    return df


def get_rebalance_dates(df: pd.DataFrame) -> list:
    dates = pd.Series(sorted(df["日期"].unique()), name="日期").to_frame()
    dates["ym"] = dates["日期"].dt.to_period("M")
    return dates.groupby("ym")["日期"].max().sort_values().tolist()


# ──────────────────────────────────────────────
# 回测：给定权重，跑整段，返回每日策略收益率
#   注意：整段跑完后再按日期切片得到样本内/样本外，
#   这样样本外首期仓位由训练段末的调仓自然延续，两段无缝衔接、不留空档。
# ──────────────────────────────────────────────
def run_strategy(df: pd.DataFrame, weights, top_pct: float = TOP_PCT,
                 rebal_dates: list | None = None) -> pd.Series:
    w = np.asarray(weights, dtype=float)
    composite = (
        w[0] * df["momentum_20_z"]
        + w[1] * df["low_vol_60_z"]
        + w[2] * df["turnover_20_z"]
    )
    work = df[["stock_code", "日期", "daily_ret"]].copy()
    work["composite"] = composite

    if rebal_dates is None:
        rebal_dates = get_rebalance_dates(df)

    pieces = []
    for i, rd in enumerate(rebal_dates[:-1]):
        nxt = rebal_dates[i + 1]
        snap = work[work["日期"] == rd][["stock_code", "composite"]].dropna()
        if len(snap) < MIN_STOCKS:
            continue
        n_sel = max(1, int(np.ceil(len(snap) * top_pct)))
        picks = snap.nlargest(n_sel, "composite")["stock_code"].tolist()

        hold = work[(work["日期"] > rd) & (work["日期"] <= nxt)
                    & work["stock_code"].isin(picks)]
        daily = hold.groupby("日期")["daily_ret"].mean()
        pieces.append(daily)

    ret = pd.concat(pieces).sort_index()
    ret.name = "strategy_ret"
    return ret


def run_universe(df: pd.DataFrame, rebal_dates: list | None = None) -> pd.Series:
    """等权持有全部可选股票的离线基准（不依赖外部指数数据）。"""
    if rebal_dates is None:
        rebal_dates = get_rebalance_dates(df)
    start = rebal_dates[0]
    end   = rebal_dates[-1]
    mask  = (df["日期"] > start) & (df["日期"] <= end)
    uni   = df[mask].groupby("日期")["daily_ret"].mean().sort_index()
    uni.name = "universe_ret"
    return uni


# ──────────────────────────────────────────────
# 切片 & 指标
# ──────────────────────────────────────────────
def slice_returns(ret: pd.Series, start=None, end=None) -> pd.Series:
    out = ret
    if start is not None:
        out = out[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out[out.index <= pd.Timestamp(end)]
    return out


def calc_metrics(daily_ret: pd.Series, label: str = "") -> dict:
    ret = daily_ret.dropna()
    n = len(ret)
    if n == 0:
        return {"标的": label, "年化收益率": np.nan, "年化波动率": np.nan,
                "夏普比率": np.nan, "最大回撤": np.nan, "累计收益率": np.nan,
                "交易日数": 0}
    nav = (1 + ret).cumprod()
    total = nav.iloc[-1] - 1
    ann   = (1 + total) ** (TRADING_DAYS / n) - 1
    vol   = ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ann - RISK_FREE_RATE) / vol if vol > 0 else np.nan
    dd    = (nav - nav.cummax()) / nav.cummax()
    return {
        "标的": label,
        "年化收益率": ann,
        "年化波动率": vol,
        "夏普比率": sharpe,
        "最大回撤": dd.min(),
        "累计收益率": total,
        "交易日数": n,
    }


def fmt_pct(v) -> str:
    return "n/a" if pd.isna(v) else f"{v * 100:.2f}%"


def fmt_num(v) -> str:
    return "n/a" if pd.isna(v) else f"{v:.2f}"
