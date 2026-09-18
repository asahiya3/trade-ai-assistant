import os
from dotenv import load_dotenv
from google import genai

# .envファイルからAPIキーを安全に読み込む
load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    print("エラー: APIキーが見つかりません。.envファイルを確認してください。")
    exit()

# Geminiクライアントの準備
client = genai.Client(api_key=api_key)

print("Geminiにメッセージを送信中...")

# AIにテストメッセージを送信
response = client.models.generate_content(
    model='gemini-2.5-flash',
    contents='システムトレードのAPI接続テストです。短い挨拶と、意気込みを1文で返してください。'
)

print("\n--- Geminiからの返答 ---")
print(response.text)