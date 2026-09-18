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
```bash
pip install -r requirements.txt
```

### 4. 環境変数（APIキー）の設定
プロジェクトのルートディレクトリに `.env` という名前のファイルを作成し、以下の内容を記述します。
（※ `.env` ファイルは `.gitignore` に登録されているため、GitHubには公開されません）

```text
GEMINI_API_KEY=あなたのGemini_APIキーをここに貼り付けます
```

## 実行方法
ローカル環境でスクリプトを手動実行する場合は、以下のコマンドを入力します。
```bash
python trading.py
```