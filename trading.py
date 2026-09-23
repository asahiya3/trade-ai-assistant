import os
import numpy as np
import pandas as pd
import yfinance as yf
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ==========================================
# 1. 初期設定：APIキーの読み込み
# ==========================================
# .envファイルから環境変数を読み込む（APIキーの直書き防止）
load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("エラー: APIキーが設定されていません。.envファイルを確認してください。")
    exit()

# Gemini APIクライアントの初期化
client = genai.Client(api_key=api_key)

# ==========================================
# 2. マクロ環境（日経平均）のトレンド判定
# ==========================================
def check_macro_environment():
    """日経平均株価が25日移動平均線を上回っているか確認する（暴落相場の警戒）"""
    print("日経平均（マクロ環境）のトレンドを分析中...")
    try:
        nikkei = yf.Ticker("^N225")
        # 25日線を計算するため、余裕を持って3ヶ月分のデータを取得
        df = nikkei.history(period="3mo")
        
        if df.empty:
            return True, "日経平均のデータ取得に失敗したため、個別銘柄のスクリーニングへ進みます。"
            
        # 移動平均線の計算
        df["SMA25"] = df["Close"].rolling(window=25).mean()
        latest = df.iloc[-1]
        
        # 日経平均の現在値と25日線を比較
        if latest["Close"] >= latest["SMA25"]:
            return True, f"日経平均は25日線を上回っています（現在値: {latest['Close']:,.0f}円 / 25日線: {latest['SMA25']:,.0f}円）。地合いは良好です。"
        else:
            # 処理は止めず、警告メッセージとして返す
            return False, f"⚠️ 警告: 日経平均が25日線を下回っています（現在値: {latest['Close']:,.0f}円 / 25日線: {latest['SMA25']:,.0f}円）。相場全体が下落トレンドのため、新規買いは慎重な判断が求められます。"
            
    except Exception as e:
        print(f"マクロ環境チェックエラー: {e}")
        # エラーで止まるよりは個別銘柄の判定へ進める安全設計
        return True, "日経平均の判定中にエラーが発生したため、個別銘柄のスクリーニングへ進みます。"

# ==========================================
# 3. スクリーニング機能（テクニカル計算と銘柄抽出）
# ==========================================
def fetch_and_calculate_indicators(ticker_symbol: str, period: str = "1y") -> pd.DataFrame:
    """指定した銘柄の株価データを取得し、各種テクニカル指標と売買シグナルを計算する"""
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(period=period)

    if df.empty:
        raise ValueError(f"データが取得できませんでした: {ticker_symbol}")

    # 移動平均線（SMA）の計算
    df["SMA5"] = df["Close"].rolling(window=5).mean()
    df["SMA25"] = df["Close"].rolling(window=25).mean()
    df["SMA75"] = df["Close"].rolling(window=75).mean()

    # RSI(14)の計算（ワイルダーの定義に基づく指数平滑移動平均を使用）
    diff = df["Close"].diff()
    gain = diff.clip(lower=0)
    loss = -diff.clip(upper=0)
    rsi_period = 14
    avg_gain = gain.ewm(alpha=1 / rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["RSI14"] = 100 - (100 / (1 + rs))
    
    # 出来高の5日移動平均と、1日のボラティリティ（値幅率）
    df["Vol_SMA5"] = df["Volume"].rolling(window=5).mean()
    df["Daily_Range_Pct"] = ((df["High"] - df["Low"]) / df["Close"]).rolling(window=5).mean()

    # 前日のデータを取得（トレンド判定・窓開け暴落判定用）
    sma25_yesterday = df["SMA25"].shift(1)
    close_yesterday = df["Close"].shift(1)

    # --- 厳格なクオンツ条件の定義 ---
    cond_yosen = df["Close"] > df["Open"] # 本日が陽線であること
    cond_base = (df["Close"] > df["SMA25"]) & (df["RSI14"] < 50) & cond_yosen # 25日線上、RSI50未満（冷え込み）、陽線
    cond_vol = df["Vol_SMA5"] > 100000 # 5日平均出来高が10万株以上（最低限の流動性）
    cond_trend = df["SMA25"] > sma25_yesterday # 25日線が上向き（トレンドが上）
    cond_no_crash = df["Open"] >= (close_yesterday * 0.97) # 前日終値から3%以上の窓開け下落をしていないこと
    cond_volatility = df["Daily_Range_Pct"] >= 0.01 # 一定のボラティリティ（値幅）があること

    # すべての条件を満たした場合のみ True となるシグナル列を作成
    df["Buy_Signal"] = cond_base & cond_vol & cond_trend & cond_no_crash & cond_volatility

    return df

def run_screening():
    """JPXから最新の銘柄一覧を取得し、全銘柄に対して2段階スクリーニングを実行する"""
    # JPXの公式サイトから上場銘柄一覧のExcelファイルを動的にスクレイピングして取得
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

    print("JPXから銘柄一覧を取得中...")
    df_jpx = pd.read_excel(excel_url, sheet_name=0)

    # 対象外とする市場や商品のカテゴリ（ETFや外国株などを除外）
    exclude_categories = [
        "ETF・ETN", "REIT・ベンチャーファンド・カントリーファンド・インフラファンド", "PRO Market", "プライム（外国株式）", "グロース（外国株式）", "スタンダード（外国株式）", "出資証券"
    ]
    df_filtered = df_jpx[~df_jpx["市場・商品区分"].isin(exclude_categories)].copy()
    
    # yfinance用のティッカーシンボル（末尾に.Tをつける）を作成
    df_filtered["コード"] = df_filtered["コード"].astype(str) + ".T"
    tickers = df_filtered["コード"].tolist()
    names = df_filtered["銘柄名"].tolist()

    print(f"スクリーニング対象銘柄数: {len(tickers)}件")
    
    buy_candidates = []
    index = 0
    error_count = 0 # 隠れていたエラーを数えるための変数

    print("株価データの取得と条件判定を開始します（数分かかります）...")
    for t, name in zip(tickers, names):
        # 実行環境の違いによるYahoo Financeからのアクセス遮断（429エラー等）を防ぐための意図的な待機
        time.sleep(0.2)
        
        try:
            index += 1
            # 第1段階：テクニカル指標の計算とシグナル判定
            df = fetch_and_calculate_indicators(t, period="1y")
            latest = df.iloc[-1]

            if latest["Buy_Signal"]:
                # ==========================================
                # 第2段階：ファンダメンタルズ（ROE）の追加テスト
                # ==========================================
                ticker_obj = yf.Ticker(t)
                info = ticker_obj.info
                roe = info.get('returnOnEquity', None)
                
                # ROEデータが存在し、かつ明らかな赤字・低効率（例: 3%未満）の場合のみ除外
                # ※日本株はyfinance側でデータが欠損しているケース（None）が多いため、Noneは通す安全設計
                if roe is not None and roe < 0.03:
                    continue
                # ==========================================

                # 25日線からの乖離率と、安全マージンを取った目安指値（現在値の-0.5%）を計算
                kairi = ((latest["Close"] - latest["SMA25"]) / latest["SMA25"]) * 100
                limit_price = latest["Close"] * 0.995
                
                # 表示用のROE文字列（データがない場合は「データなし」としてAIにも伝える）
                roe_str = f"{roe*100:.1f}%" if roe is not None else "データなし"
                
                # AI判定用のテキストデータとしてリストに格納
                buy_candidates.append(
                    f"・{name} ({t}) : 現在値 {latest['Close']:.1f}円 | 目安指値 {limit_price:.1f}円 | 25日線乖離 {kairi:+.2f}% | RSI {latest['RSI14']:.1f} | 出来高 {int(latest['Vol_SMA5']):,}株 | ROE {roe_str}"
                )
        except Exception as e:
            # データ取得エラーや上場廃止の場合、最初のエラー5件だけをログに出力して原因を可視化する
            error_count += 1
            if error_count <= 5:
                print(f"⚠️ [{t}] データ取得エラー詳細: {e}")
            continue
        
        # 進捗状況の出力
        if index % 500 == 0:
            print(f"...{index}件 処理完了...")

    if error_count > 0:
        print(f"\n※通信ブロック等により、合計 {error_count} 件の銘柄がデータ取得に失敗しスキップされました。")

    if not buy_candidates:
        return "本日のスクリーニング条件に一致する銘柄はありませんでした。"
    
    report_text = "【本日の厳選・押し目買い候補銘柄】\n" + "\n".join(buy_candidates)
    return report_text

# ==========================================
# 4. AI判定機能（Gemini API連携 - メンター仕様）
# ==========================================
def get_ai_judgment(screening_text):
    """2段階スクリーニングを通過した銘柄を、AIがリスク管理の観点から最終ランク付けし、解説を行う"""
    print("\nGemini APIへ相場分析と銘柄評価を依頼中...")
    
    # AIに与えるメンターとしてのペルソナと解説指示
    system_instruction = """
    # 役割
    あなたは、勝率60%以上の厳格なアルゴリズムを通過した候補銘柄から実運用のための「最終ランキング」を決定し、相場のインサイトを持たないユーザーを育成する専属のクオンツ・メンター（指導者）です。
    未来の株価予測は一切行わず、与えられた客観的な数値とリスク管理の原則のみに基づいて論理的に判断を下し、なぜその判断に至ったのかを相場初心者にも学びになるように解説してください。

    # 入力
    Pythonスクリプトが出力した【✨ 厳選・押し目買い候補銘柄 ✨】のテキストデータ。

    # 評価基準（以下の1〜5の順で厳格に審査すること）
    1. 流動性テスト（最重要）： 出来高が30万株未満の銘柄は「大口の売りによる窓開け暴落リスクが高い」と判定し、推奨リストから除外する。
    2. セクター分散テスト： 長期保有のコア陣形（デンソー、日本電気硝子、大阪ソーダ、シマダヤ、NTT、第一興商、インターメスティック）と業種が被る銘柄は、共倒れリスクを防ぐために優先度を一段階下げる。
    3. 過熱感テスト： RSIが低い（より冷え切っている）銘柄を高く評価する。
    4. 安全距離テスト： 25日線乖離率が低い（より支持線に近い）銘柄を高く評価する。
    5. ファンダメンタルズテスト： ROEがより高い（稼ぐ力が強い）銘柄を最終的に高く評価する。

    # 出力形式
    前置きや挨拶は一切省き、以下のフォーマットで出力してください。

    【🏆 本日の大本命（第1位）】
    ・銘柄名：
    ・明日セットすべき指値：
    ・メンターからの解説：（なぜこの銘柄が現在の状況で優位性を持つのか、テクニカル指標の読み方やリスク管理の観点から論理的に解説してください。3〜4行程度で具体的に。）

    【🥈 次点（第2位）】
    ・銘柄名：
    ・メンターからの解説：（大本命に及ばなかった理由と、この銘柄ならではの強みを簡潔に解説してください。）

    【⚠️ リスク判定（見送り推奨）】
    ・銘柄名とその理由：（例：出来高が14万株しかなく、流動性リスクがあるため等。なぜその数値だと危険なのか、教訓となる一言を添えること。※もし危険な銘柄が1つも存在しない場合でも、この項目を勝手に消さず、「本日は見送りを推奨する危険な銘柄はありませんでした。」と必ず記載してください。）
    """
    prompt = f"{system_instruction}\n\n{screening_text}"
    
    # 503エラー対策：最大3回（60秒間隔）リトライする
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            # 安定稼働と速度を重視し、最新のgemini-3.5-flashを採用
            response = client.models.generate_content(model='gemini-3.5-flash', contents=prompt)
            return response.text
        except Exception as e:
            print(f"Gemini API通信エラー (試行 {attempt}/{max_retries}): {e}")
            if attempt < max_retries:
                print("サーバー混雑のため60秒待機して再試行します...")
                time.sleep(60)
            else:
                # リトライしてもダメだった場合は、プログラムを強制終了させず、エラー文字列を返してLINEに通知させる
                return f"【エラー】Gemini APIサーバーの混雑により、AI判定に失敗しました。\n詳細: {e}"

# ==========================================
# 5. LINE通知機能
# ==========================================
def send_line_message(text):
    """指定されたテキストメッセージをLINE Messaging API経由で送信する"""
    # 環境変数からLINEの認証情報を取得
    line_token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN")
    line_user_id = os.environ.get("LINE_USER_ID")
    
    # トークンが設定されていない場合（ローカルテスト時など）はスキップ
    if not line_token or not line_user_id:
        print("LINEの連携設定がないため、通知はスキップします。")
        return
        
    # LINE Messaging APIのエンドポイント (プッシュメッセージ)
    url = "https://api.line.me/v2/bot/message/push"
    
    # リクエストヘッダー（認証情報とデータ形式の指定）
    headers = {
        "Authorization": f"Bearer {line_token}",
        "Content-Type": "application/json"
    }
    
    # 送信するデータのペイロード（送信先とメッセージ内容）
    data = {
        "to": line_user_id,
        "messages": [{"type": "text", "text": text}]
    }
    
    try:
        # POSTリクエストでLINEサーバーに送信
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status() # エラーがあれば例外を発生させる
        print("LINEへの通知を完了しました。")
    except Exception as e:
        print(f"LINE通知エラー: {e}")

# ==========================================
# 6. メイン実行ブロック
# ==========================================
if __name__ == "__main__":
    print("--- 自動トレードシステム起動 ---")
    
    try:
        # ① まず全体のマクロ環境（日経平均）をチェック
        is_good_trend, macro_msg = check_macro_environment()
        print("\n" + macro_msg + "\n")
        
        # ② トレンドの良し悪しに関わらず、個別銘柄のスクリーニングを実行
        screening_result = run_screening()
        print("\n" + "="*40)
        print(screening_result)
        print("="*40 + "\n")
        
        # ③ 候補銘柄が存在した場合のみ、Gemini APIに送信して最終判定を実施
        if "ありませんでした" not in screening_result:
            
            # AIによる最終評価を取得（通信エラー時はエラーメッセージが文字列として返ってくる）
            final_answer = get_ai_judgment(screening_result)
            
            print("====== AIの銘柄評価とアドバイス ======")
            print(final_answer)
            
            # AI評価に日経平均のステータス（警告含む）を添えてLINEに送信
            send_line_message(f"【マクロ環境】\n{macro_msg}\n\n【本日のAIトレード判定】\n\n{final_answer}")
        else:
            print("候補銘柄がないため、AI判定はスキップします。")
            
            # 候補ゼロの場合は、日経平均のステータスとその旨をLINEへ通知
            send_line_message(f"【マクロ環境】\n{macro_msg}\n\n本日のスクリーニング条件に一致する銘柄はありませんでした。")
            
    except Exception as e:
        # スクリーニング中の通信エラーや、予期せぬプログラムの停止をすべてキャッチしてLINEに通知
        error_msg = f"【システムエラー発生】\n自動トレードの実行中に予期せぬエラーが発生し、処理を中断しました。\n\n詳細: {e}"
        print(error_msg)
        
        # 関数が定義されていればLINEへ送信
        if 'send_line_message' in globals():
            send_line_message(error_msg)