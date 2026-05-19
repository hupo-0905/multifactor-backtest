"""
Step 1: Download HS300 constituent stock daily data (2019-2024, adjusted)
"""

import time
import os
import pandas as pd
import akshare as ak

DATA_DIR = "data"
OUTPUT_FILE = os.path.join(DATA_DIR, "hs300_price.csv")
START_DATE = "20190101"
END_DATE = "20241231"
TOP_N = 50
RETRY_LIMIT = 3
SLEEP_INTERVAL = 2  # seconds between stocks
CHECKPOINT_EVERY = 10  # save temp CSV every N stocks

os.makedirs(DATA_DIR, exist_ok=True)


def get_hs300_symbols(n: int) -> list[str]:
    """Fetch HS300 constituent list and return first n stock codes."""
    print("正在获取沪深300成分股列表...")
    df = ak.index_stock_cons(symbol="000300")
    symbols = df["品种代码"].tolist()[:n]
    print(f"获取到 {len(symbols)} 只股票: {symbols[:5]}...")
    return symbols


def download_single(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    """Download daily data for one stock with retry. Returns DataFrame or None."""
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start,
                end_date=end,
                adjust="qfq",  # 前复权
            )
            if df.empty:
                print(f"  [警告] {symbol} 返回空数据")
                return None
            df.insert(0, "stock_code", symbol)
            return df
        except Exception as e:
            print(f"  [重试 {attempt}/{RETRY_LIMIT}] {symbol} 失败: {e}")
            if attempt < RETRY_LIMIT:
                time.sleep(SLEEP_INTERVAL)
    return None


def save_checkpoint(frames: list[pd.DataFrame], batch_end: int) -> None:
    """Merge current frames and save to a checkpoint CSV."""
    path = os.path.join(DATA_DIR, f"checkpoint_{batch_end}.csv")
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    print(f"  [checkpoint] 已保存临时文件 {path}")


def main() -> None:
    symbols = get_hs300_symbols(TOP_N)
    total = len(symbols)

    all_frames: list[pd.DataFrame] = []
    success_count = 0
    fail_list: list[str] = []

    for i, symbol in enumerate(symbols, start=1):
        print(f"\n[{i:02d}/{total}] 下载 {symbol} ...", end=" ", flush=True)
        df = download_single(symbol, START_DATE, END_DATE)

        if df is not None:
            all_frames.append(df)
            success_count += 1
            print(f"成功 ({len(df)} 行)")
        else:
            fail_list.append(symbol)
            print(f"失败")

        # Save checkpoint every CHECKPOINT_EVERY stocks (and not on the last one)
        if i % CHECKPOINT_EVERY == 0 and i < total:
            save_checkpoint(all_frames, i)

        # Rate-limit sleep (skip after the last stock)
        if i < total:
            time.sleep(SLEEP_INTERVAL)

    # Final merge and save
    print(f"\n{'='*50}")
    print(f"下载完成: 成功 {success_count} / {total} 只")
    if fail_list:
        print(f"失败股票: {fail_list}")

    if all_frames:
        merged = pd.concat(all_frames, ignore_index=True)
        merged.to_csv(OUTPUT_FILE, index=False)
        print(f"最终数据已保存至 {OUTPUT_FILE}  (共 {len(merged):,} 行, {merged['stock_code'].nunique()} 只股票)")
    else:
        print("没有任何数据，未生成输出文件。")


if __name__ == "__main__":
    main()
