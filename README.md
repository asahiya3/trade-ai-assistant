# trade-ai-assistant

Gemini APIと連携した日本株スイングトレード用の自動スクリーニング＆シグナル通知ボットです。

## 概要
指定した条件（例：25日移動平均線からの乖離、RSI、出来高など）で日本株をスクリーニングし、その結果をGemini APIに渡してAIによる最終判定を行います。

## 環境構築の手順

### 1. 前提条件
- Python 3.9以上がインストールされていること
- Gitがインストールされていること

### 2. リポジトリのクローンと移動
```bash
git clone git@github.com:あなたのユーザー名/trade-ai-assistant.git
cd trade-ai-assistant
```

### 3. 必要なライブラリのインストール
以下のコマンドを実行して、必要なPythonパッケージをインストールします。
（※Macの場合は `pip` の代わりに `pip3` を使用してください）
```bash
pip3 install -r requirements.txt
```

### 4. 環境変数（APIキー）の設定
プロジェクトのルートディレクトリに `.env` という名前のファイルを作成し、以下の内容を記述します。
（※ `.env` ファイルは `.gitignore` に登録されているため、GitHubには公開されません）

```text
GEMINI_API_KEY=あなたのGemini_APIキーをここに貼り付けます
```

### 5. API通信のテスト（推奨）
本番スクリプトを動かす前に、Gemini APIとの接続が正常に行えるかを確認します。
将来、システムが予期せぬエラーで停止した際の死活監視ツール（通信チェッカー）としても利用できます。
```bash
python3 test_gemini.py
```
Geminiからの応答が表示されれば準備完了です。

## 実行方法
ローカル環境でメインスクリプトを手動実行する場合は、以下のコマンドを入力します。
（※Macの場合は `python` の代わりに `python3` を使用してください）
```bash
python3 trading.py
```

## トラブルシューティング
**Mac環境で `cryptography` のビルドエラー（赤いエラー）が出る場合**
以下の手順で、コンパイル済みの安定版を直接インストールしてから再度お試しください。
```bash
pip3 install cryptography==41.0.7
pip3 install -r requirements.txt
```