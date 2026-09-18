import numpy as np
import pandas as pd
import yfinance as yf
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin


def fetch_and_calculate_indicators(ticker_symbol: str, period: str = "1y") -> pd.DataFrame:
    """株価データを取得し、すべてのテクニカル指標とシグナルを計算して返す"""
    
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(period=period)

    if df.empty:
        raise ValueError(f"データが取得できませんでした: {ticker_symbol}")

    # 移動平均線 (SMA) と RSI の計算
    df["SMA5"] = df["Close"].rolling(window=5).mean()
    df["SMA25"] = df["Close"].rolling(window=25).mean()
    df["SMA75"] = df["Close"].rolling(window=75).mean()

    diff = df["Close"].diff()
    gain = diff.clip(lower=0)
    loss = -diff.clip(upper=0)
    rsi_period = 14
    avg_gain = gain.ewm(alpha=1 / rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["RSI14"] = 100 - (100 / (1 + rs))
    
    # 流動性とボラティリティ
    df["Vol_SMA5"] = df["Volume"].rolling(window=5).mean()
    df["Daily_Range_Pct"] = ((df["High"] - df["Low"]) / df["Close"]).rolling(window=5).mean()

    # --- 売買シグナル判定 ---
    sma25_yesterday = df["SMA25"].shift(1)
    close_yesterday = df["Close"].shift(1)

    # 【勝率特化ロジック】陽線フィルターの追加と下ヒゲの削除
    cond_yosen = df["Close"] > df["Open"]
    cond_base = (df["Close"] > df["SMA25"]) & (df["RSI14"] < 50) & cond_yosen
    
    cond_vol = df["Vol_SMA5"] > 100000
    cond_trend = df["SMA25"] > sma25_yesterday
    cond_no_crash = df["Open"] >= (close_yesterday * 0.97)
    cond_volatility = df["Daily_Range_Pct"] >= 0.01

    # すべての条件を満たした場合のみ True
    df["Buy_Signal"] = cond_base & cond_vol & cond_trend & cond_no_crash & cond_volatility

    return df

# JPX 上場銘柄一覧ページからのデータ取得
page_url = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
response = requests.get(page_url)
response.raise_for_status()
soup = BeautifulSoup(response.text, "html.parser")
excel_url = None

for link in soup.find_all("a", href=True):
    href = link["href"]
    if href.endswith(".xls") or href.endswith(".xlsx"):
        excel_url = urljoin(page_url, href)
        break

if excel_url is None:
    raise RuntimeError("上場銘柄一覧のExcelファイルが見つかりません。")

print("取得URL:", excel_url)
df_jpx = pd.read_excel(excel_url, sheet_name=0)

exclude_categories = [
    "ETF・ETN", "REIT・ベンチャーファンド・カントリーファンド・インフラファンド", "PRO Market", "プライム（外国株式）", "グロース（外国株式）", "スタンダード（外国株式）", "出資証券"
]
df_filtered = df_jpx[~df_jpx["市場・商品区分"].isin(exclude_categories)].copy()
df_filtered["コード"] = df_filtered["コード"].astype(str) + ".T"
tickers = df_filtered["コード"].tolist()
names = df_filtered["銘柄名"].tolist()

print(f"銘柄数: {len(tickers)}")

buy_candidates = []
index = 0

print("スクリーニングを開始します...")
for t, name in zip(tickers, names):
    try:
        index = index + 1
        df = fetch_and_calculate_indicators(t, period="1y")
        latest = df.iloc[-1]

        if latest["Buy_Signal"]:
            kairi = ((latest["Close"] - latest["SMA25"]) / latest["SMA25"]) * 100
            
            # 【勝率UP】高値掴みを防ぐため、本日の終値の0.5%下を狙う
            limit_price = latest["Close"] * 0.995
            
            buy_candidates.append(
                {
                    "name": name,
                    "close": latest["Close"],
                    "rsi": round(latest["RSI14"], 1),
                    "volume": int(latest["Vol_SMA5"]),
                    "kairi": round(kairi, 2),
                    "limit_price": limit_price
                }
            )
    except Exception as e:
        continue
    
    if index % 100 == 0:
        print(f"...{index}件 処理中...")

# === 出力部分のフォーマット ===
print("\n【✨ 厳選・押し目買い候補銘柄 ✨】")
if not buy_candidates:
    print("条件に一致する銘柄はありませんでした。")
else:
    for item in buy_candidates:
        print(f"{item['name']}： 現在値={item['close']:.1f}円 | 🎯目安指値={item['limit_price']:.1f}円 (25日線乖離: {item['kairi']:+.2f}%) | RSI={item['rsi']:.1f} | 出来高={item['volume']:,}株")

print("\n処理が完了しました！")