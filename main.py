import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import feedparser
import requests
import yfinance as yf
from google import genai

# --- 設定 ---
JST = timezone(timedelta(hours=9))
HISTORY_FILE = "history.json"

# ① 市場の体温（主要指標）
MARKET_TICKERS = [
    ("日経平均", "^N225", ""),
    ("S&P500", "^GSPC", ""),
    ("NASDAQ", "^IXIC", ""),
    ("SOX指数", "^SOX", ""),
    ("VIX", "^VIX", ""),
    ("米10年債利回り", "^TNX", "%"),
    ("ドル円", "JPY=X", "円"),
]

# ② 米国セクター＆テーマETF（資金ローテーション・新テーマ検知用）
US_SECTOR_ETFS = [
    ("テック", "XLK"),
    ("半導体", "SMH"),
    ("SaaS・ソフト", "IGV"),
    ("金融", "XLF"),
    ("エネルギー", "XLE"),
    ("資本財", "XLI"),
    ("ヘルスケア", "XLV"),
    ("公益", "XLU"),
    ("防衛・宇宙", "ITA"),
    ("原子力・ウラン", "URA"),
    ("電力インフラ", "GRID"),
    ("バイオ", "XBI"),
    ("暗号資産関連", "BITQ"),
    ("中国株", "FXI"),
    ("小型株(ラッセル2000)", "IWM"),
]

# ③ キーワードなしの網羅枠（新テーマ取りこぼし防止）
TOPIC_RSS_FEEDS = [
    (
        "ビジネス総合(網羅)",
        "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=ja&gl=JP&ceid=JP:ja",
        15,
    ),
]

# ④ ゼロベース検索RSSクエリ（市況＋新聞・国策アクション語＋米国）
RSS_QUERIES = [
    ("日本株・市況", "日経平均 OR 東京株式市場 OR 東証 when:1d", "ja", "JP", "JP:ja", 10),
    (
        "新聞・国策スクープ",
        "(site:nikkei.com OR site:yomiuri.co.jp OR site:jp.reuters.com) (政府 OR 経産省 OR 投資 OR 規制 OR 増産 OR 倍増 OR 提携 OR 上方修正) when:1d",
        "ja",
        "JP",
        "JP:ja",
        12,
    ),
    ("半導体・ハイテク", "半導体 OR AIインフラ OR データセンター OR 電力インフラ when:1d", "ja", "JP", "JP:ja", 10),
    ("為替・金利・マクロ", "ドル円 OR 長期金利 OR 日銀 OR FRB when:1d", "ja", "JP", "JP:ja", 10),
    ("US Market", "US stock market OR S&P 500 OR Nasdaq OR sector rotation when:1d", "en-US", "US", "US:en", 10),
    ("US Tech & Theme", "semiconductor OR AI stocks OR nuclear OR defense stocks OR tariff when:1d", "en-US", "US", "US:en", 10),
]


def get_available_models(client: genai.Client) -> list[str]:
    """APIから現在利用可能なGeminiテキストモデル一覧を自動取得する"""
    candidates = ["gemini-3.8-flash"]
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            actions = m.supported_actions or []
            if "generateContent" not in actions:
                continue
            if not name.startswith("gemini-"):
                continue
            # 画像・音声・埋め込み専用モデルを除外
            if any(x in name for x in ("image", "tts", "audio", "embedding", "robotics", "computer-use")):
                continue
            if name not in candidates:
                candidates.append(name)
    except Exception as e:
        print(f"Model list fetch failed: {e}")

    # flash/lite系を優先しつつ最大6モデルまで試す
    def sort_key(n: str) -> tuple:
        if n == "gemini-3.8-flash":
            return (0, n)
        if "flash-lite" in n or "lite" in n:
            return (1, n)
        if "flash" in n:
            return (2, n)
        return (3, n)

    sorted_models = sorted(candidates, key=sort_key)
    print(f"Available model candidates: {sorted_models[:6]}")
    return sorted_models[:6]


def generate_with_retry(
    client: genai.Client, prompt: str, model_candidates: list[str], max_retries: int = 2
) -> str:
    """利用可能なモデルを順に試しつつ503混雑エラー時に自動リトライする"""
    last_err = None
    for model_name in model_candidates:
        for attempt in range(1, max_retries + 1):
            try:
                res = client.models.generate_content(model=model_name, contents=prompt)
                print(f"Success with model: {model_name}")
                return res.text.strip()
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    print(f"[{model_name}] Not found, trying next model...")
                    break
                wait_sec = 10 * attempt
                print(
                    f"[{model_name} Attempt {attempt}/{max_retries}] Error: {e}. Retrying in {wait_sec}s..."
                )
                time.sleep(wait_sec)
    raise last_err


def fetch_market_data() -> str:
    """主要指数・VIX・金利・為替の直近値と前日比を取得する"""
    lines = []
    for name, symbol, unit in MARKET_TICKERS:
        try:
            hist = yf.Ticker(symbol).history(period="5d").dropna(subset=["Close"])
            if len(hist) >= 2:
                latest = float(hist["Close"].iloc[-1])
                prev = float(hist["Close"].iloc[-2])
                diff = latest - prev
                pct = (diff / prev) * 100
                sign = "+" if diff >= 0 else ""
                lines.append(
                    f"- {name}: {latest:,.2f}{unit}（前日比 {sign}{diff:,.2f} / {sign}{pct:.2f}%）"
                )
            elif len(hist) == 1:
                latest = float(hist["Close"].iloc[-1])
                lines.append(f"- {name}: {latest:,.2f}{unit}")
            else:
                lines.append(f"- {name}: データなし")
        except Exception:
            lines.append(f"- {name}: 取得エラー")
    return "\n".join(lines)


def fetch_us_sector_flow() -> str:
    """米国セクター・テーマETFの騰落率と出来高倍率（20日平均比）を取得しランキング化する"""
    rows = []
    for name, symbol in US_SECTOR_ETFS:
        try:
            hist = yf.Ticker(symbol).history(period="1mo").dropna(subset=["Close"])
            if len(hist) < 2:
                continue
            latest_close = float(hist["Close"].iloc[-1])
            prev_close = float(hist["Close"].iloc[-2])
            if prev_close == 0 or math.isnan(latest_close) or math.isnan(prev_close):
                continue
            pct = ((latest_close - prev_close) / prev_close) * 100

            vol_series = hist["Volume"].dropna()
            if len(vol_series) >= 2:
                latest_vol = float(vol_series.iloc[-1])
                avg_vol = float(vol_series.iloc[:-1].tail(20).mean())
                vol_ratio = (latest_vol / avg_vol) if avg_vol > 0 else 1.0
            else:
                vol_ratio = 1.0

            rows.append((pct, vol_ratio, name, symbol))
        except Exception:
            continue

    if not rows:
        return "米国セクターデータ取得エラー"

    rows.sort(key=lambda x: x[0], reverse=True)
    top5 = rows[:5]
    bottom3 = rows[-3:]

    lines = ["【強かったセクター・テーマ Top5】"]
    for pct, vr, name, sym in top5:
        sign = "+" if pct >= 0 else ""
        hot = " 🔥出来高急増" if vr >= 1.4 else ""
        lines.append(f"- {name}({sym}): {sign}{pct:.2f}% / 出来高 {vr:.2f}倍{hot}")

    lines.append("\n【弱かったセクター・テーマ Bottom3】")
    for pct, vr, name, sym in bottom3:
        sign = "+" if pct >= 0 else ""
        hot = " ⚠️出来高急増" if vr >= 1.4 else ""
        lines.append(f"- {name}({sym}): {sign}{pct:.2f}% / 出来高 {vr:.2f}倍{hot}")

    return "\n".join(lines)


def fetch_news() -> str:
    """キーワードなし総合枠＋検索RSSから直近ヘッドラインを収集する"""
    lines = []
    seen = set()

    # 1. キーワードなしの網羅枠
    for category, url, limit in TOPIC_RSS_FEEDS:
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
            if count >= limit:
                break

    # 2. 検索クエリ枠（市況・国策スクープ・米国）
    for category, query, hl, gl, ceid, limit in RSS_QUERIES:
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
            if count >= limit:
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

    market_data_text = fetch_market_data()
    sector_flow_text = fetch_us_sector_flow()
    news_text = fetch_news()

    if not news_text:
        send_discord(webhook_url, f"【{now_str}】ニュースを取得できませんでした。")
        return

    model_candidates = get_available_models(client)

    try:
        # ==========================================
        # 処理①：完全ゼロベース抽出（指標＋米国セクター＋ニュース）
        # ==========================================
        prompt_step1 = f"""
あなたは客観的なマーケットアナリストです。
以下は直近の「主要マーケット指標」「米国セクター・テーマETFの強弱（出来高倍率つき）」「直近24時間のニュース一覧（ビジネス総合・新聞国策スクープ・米国市況）」です。
過去の文脈や特定の銘柄への思い込みを一切排除し、**このデータとリストにある事実だけ**をもとに、相場や個別株が動く重要材料を厳選して整理してください。

【出力フォーマット】
**■ 1. 本日の重要材料トップ5（値動きの主因・国策スクープ含む）**
- （材料の事実と、どの市場・セクター・関連業界に影響するかを簡潔に）

**■ 2. マクロ・金利・為替・ボラティリティの要点**
- （米10年債・ドル円・VIXの実際の数値とニュースを結びつけて簡潔に）

**■ 3. 米国セクター物色・新テーマ判定**
- 強かった／弱かったセクターの主因・思惑
- 出来高倍率も踏まえ「一時的な反発・調整」か「次のテーマ（資金ローテーション初動）」かの見立て
- 今日の日本株セクターへの波及ポイント

【厳守ルール】
・株価に関係ない一般ニュースや雑音は無視する。
・推測や一般論、煽り表現は禁止。データと事実の因果関係のみ書く。
・重複ニュースは統合する。
・全体で1100文字以内に収める。

--- 主要マーケット指標 ---
{market_data_text}

--- 米国セクター・テーマETF（騰落率・20日平均比出来高） ---
{sector_flow_text}

--- ヘッドライン一覧 ---
{news_text}
"""
        zero_base_summary = generate_with_retry(client, prompt_step1, model_candidates)

        # ==========================================
        # 処理②：文脈・変化の判定（過去ログと突き合わせ）
        # ==========================================
        history = load_history()
        recent_logs = history[-5:]

        if recent_logs:
            past_text = "\n\n".join(
                [f"--- {item['timestamp']} ---\n{item['summary']}" for item in recent_logs]
            )
            prompt_step2 = f"""
あなたは相場のリスク管理担当です。
「今回のゼロベース要約＋主要指標＋米国セクター強弱」と「過去数回分のログ」を比較し、**昨日までとの変化・続報・巻き戻し要因**だけを抽出してください。

【確認してほしい観点】
1. 昨日まで悪材料（または好材料）だった話に、トーンの変化・修正・続報はあるか？
2. VIX・金利・為替など市場の体温に転換点となる変化はあるか？
3. 米国や日本の国策で連日資金が入っている（または抜けている）セクター・テーマの継続性はどうか？

【厳守ルール】
・変化がない項目は無理に書かず「大きな文脈変化なし」と明記する。
・全体で600文字以内で簡潔に箇条書きにする。

=== 過去のログ ===
{past_text}

=== 今回の主要指標 ===
{market_data_text}

=== 今回の米国セクター強弱 ===
{sector_flow_text}

=== 今回の要約（{now_str}） ===
{zero_base_summary}
"""
            context_diff = generate_with_retry(client, prompt_step2, model_candidates)
        else:
            context_diff = (
                "（初回実行のため過去ログなし。"
                "次回から文脈・変化の比較を開始します）"
            )

        # ログ保存
        history.append(
            {
                "timestamp": now_str,
                "market_data": market_data_text,
                "sector_flow": sector_flow_text,
                "summary": zero_base_summary,
            }
        )
        save_history(history)

        # Discord送信
        msg1 = (
            f"📊 **【市況ゼロベース抽出】{now_str}**\n\n"
            f"**■ 主要指標スナップショット**\n{market_data_text}\n\n"
            f"**■ 米国セクター・テーマ強弱**\n{sector_flow_text}\n\n"
            f"{zero_base_summary}"
        )
        msg2 = f"🔄 **【文脈・変化チェック】{now_str}**\n\n{context_diff}"

        send_discord(webhook_url, msg1)
        send_discord(webhook_url, msg2)

    except Exception as e:
        send_discord(
            webhook_url,
            f"⚠️ **【AI要約のみ失敗・数値速報】{now_str}**\n"
            f"Google側混雑のためAI要約をスキップしました。\n\n"
            f"**■ 主要指標スナップショット**\n{market_data_text}\n\n"
            f"**■ 米国セクター・テーマ強弱**\n{sector_flow_text}\n\n"
            f"エラー詳細: `{str(e)[:200]}`",
        )
        raise


if __name__ == "__main__":
    main()
