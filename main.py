import json
import os
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import feedparser
import requests
from google import genai

# --- 設定 ---
JST = timezone(timedelta(hours=9))
HISTORY_FILE = "history.json"
MODEL_NAME = "gemini-2.5-flash"  # 必要に応じて変更可

# 特定銘柄名を入れず、市況・セクター・マクロを広く拾うRSSクエリ
RSS_QUERIES = [
    ("日本株・市況", "日経平均 OR 東京株式市場 OR 東証 when:1d", "ja", "JP", "JP:ja"),
    ("半導体・ハイテク", "半導体 OR AIインフラ OR ハイテク株 when:1d", "ja", "JP", "JP:ja"),
    ("為替・金利・マクロ", "ドル円 OR 長期金利 OR 日銀 OR FRB when:1d", "ja", "JP", "JP:ja"),
    ("US Market", "US stock market OR S&P 500 OR Nasdaq OR Treasury yield when:1d", "en-US", "US", "US:en"),
    ("US Tech & Policy", "semiconductor OR AI stocks OR tariff OR export controls when:1d", "en-US", "US", "US:en"),
]


def fetch_news() -> str:
    """Google News RSSから直近24時間のヘッドラインを収集する"""
    lines = []
    seen = set()

    for category, query, hl, gl, ceid in RSS_QUERIES:
        url = f"https://news.google.com/rss/search?q={quote(query)}&hl={hl}&gl={gl}&ceid={ceid}"
        feed = feedparser.parse(url)
        count = 0
        for entry in feed.entries:
            title = entry.get("title", "").strip()
            if not title or title in seen:
                continue
            seen.add(title)
            pub = entry.get("published", "")
            lines.append(f"[{category}] {title} ({pub})")
            count += 1
            if count >= 12:  # 各カテゴリ最大12件
                break

    return "\n".join(lines)


def load_history() -> list:
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def save_history(history: list) -> None:
    # 直近14回分（約1週間分）だけ保持
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-14:], f, ensure_ascii=False, indent=2)


def send_discord(webhook_url: str, content: str) -> None:
    """Discordの2000文字制限に合わせて分割送信する"""
    max_len = 1900
    chunks = []
    current = ""
    for line in content.splitlines(keepends=True):
        if len(current) + len(line) > max_len:
            chunks.append(current)
            current = line
        else:
            current += line
    if current:
        chunks.append(current)

    for chunk in chunks:
        resp = requests.post(webhook_url, json={"content": chunk}, timeout=30)
        resp.raise_for_status()


def main() -> None:
    api_key = os.environ["GEMINI_API_KEY"]
    webhook_url = os.environ["DISCORD_WEBHOOK_URL"]
    client = genai.Client(api_key=api_key)

    now_jst = datetime.now(JST)
    now_str = now_jst.strftime("%Y-%m-%d %H:%M JST")
    news_text = fetch_news()

    if not news_text:
        send_discord(webhook_url, f"【{now_str}】ニュースを取得できませんでした。")
        return

    # ==========================================
    # 処理①：完全ゼロベース抽出（過去ログは見せない）
    # ==========================================
    prompt_step1 = f"""
あなたは客観的なマーケットアナリストです。
以下は直近24時間のニュースヘッドライン一覧です。過去の文脈や特定の銘柄への思い込みを一切排除し、**このリストにある事実だけ**をもとに相場への重要度が高い材料を整理してください。

【出力フォーマット】
### 1. 本日の重要材料トップ5（値動きの主因）
- （材料の事実と、どの市場・セクターに影響したかを簡潔に）

### 2. マクロ・金利・為替・地政学の要点
- （箇条書きで簡潔に。特段の材料がなければ「特段の新規材料なし」）

### 3. ハイテク・半導体セクターのトーン
- （強気／弱気／中立の別と、その根拠となる事実）

【厳守ルール】
・推測や一般論、煽り表現は禁止。事実と因果関係のみ書く。
・重複ニュースは統合する。
・全体で900文字以内に収める。

--- ヘッドライン一覧 ---
{news_text}
"""
    res1 = client.models.generate_content(model=MODEL_NAME, contents=prompt_step1)
    zero_base_summary = res1.text.strip()

    # ==========================================
    # 処理②：文脈・変化の判定（過去ログと突き合わせ）
    # ==========================================
    history = load_history()
    recent_logs = history[-5:]  # 直近5回分を参照

    if recent_logs:
        past_text = "\n\n".join(
            [f"--- {item['timestamp']} ---\n{item['summary']}" for item in recent_logs]
        )
        prompt_step2 = f"""
あなたは相場のリスク管理担当です。
「今回のゼロベース要約」と「過去数回分のログ」を比較し、**昨日までとの変化・続報・巻き戻し要因**だけを抽出してください。

【確認してほしい観点】
1. 昨日まで悪材料（または好材料）だった話に、トーンの変化・修正・続報はあるか？
2. 数日連続で出てきている支配的なテーマ（相場の軸）は何か？
3. 市場の織り込みが逆回転しそうな兆候はあるか？

【厳守ルール】
・変化がない項目は無理に書かず「大きな文脈変化なし」と明記する。
・全体で600文字以内で簡潔に箇条書きにする。

=== 過去のログ ===
{past_text}

=== 今回の要約（{now_str}） ===
{zero_base_summary}
"""
        res2 = client.models.generate_content(model=MODEL_NAME, contents=prompt_step2)
        context_diff = res2.text.strip()
    else:
        context_diff = "（初回実行のため過去ログなし。次回から文脈・変化の比較を開始します）"

    # ログ保存
    history.append({"timestamp": now_str, "summary": zero_base_summary})
    save_history(history)

    # Discord送信（2通に分けて見やすくする）
    msg1 = f"📊 **【市況ゼロベース抽出】{now_str}**\n\n{zero_base_summary}"
    msg2 = f"🔄 **【文脈・変化チェック】{now_str}**\n\n{context_diff}"

    send_discord(webhook_url, msg1)
    send_discord(webhook_url, msg2)


if __name__ == "__main__":
    main()
