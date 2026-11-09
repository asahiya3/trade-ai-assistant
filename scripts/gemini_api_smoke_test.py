"""GitHub ActionsからGemini APIへ1回だけ接続する診断スクリプト。"""

from __future__ import annotations

import os
import sys

from google import genai


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY が Actions Secret から渡されていません", file=sys.stderr)
        return 1

    model = os.environ.get("GEMINI_SMOKE_MODEL", "gemini-3.5-flash")
    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=model,
            contents="API接続確認です。OK とだけ返してください。",
        )
        if not response.text:
            raise RuntimeError("Geminiからテキスト応答がありませんでした")
    except Exception as error:
        message = str(error).replace(api_key, "[REDACTED]")
        print(f"Gemini API smoke test failed: {message[:1000]}", file=sys.stderr)
        return 1

    print(f"Gemini API smoke test succeeded: model={model}")
    print(f"応答: {response.text.strip()[:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
