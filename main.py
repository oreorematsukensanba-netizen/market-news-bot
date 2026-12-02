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
HYPOTHESES_FILE = "hypotheses.json"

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

# ④ 検索RSSクエリ（朝・共通）
COMMON_RSS_QUERIES = [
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

# ⑤ 夕方専用追加クエリ（場中の値動き理由・引け後材料の深掘り）
EVENING_EXTRA_QUERIES = [
    ("場中・大引け解説", "日経平均 (前場 OR 後場 OR 大引け OR 失速 OR 切り返し OR 利益確定) when:1d", "ja", "JP", "JP:ja", 12),
    ("個別物色・需給", "東証 (急伸 OR 急落 OR ストップ高 OR 逆行高 OR 売買代金) when:1d", "ja", "JP", "JP:ja", 10),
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
            if any(x in name for x in ("image", "tts", "audio", "embedding", "robotics", "computer-use")):
                continue
            if name not in candidates:
                candidates.append(name)
    except Exception as e:
        print(f"Model list fetch failed: {e}")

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
                    f"• **{name}**: `{latest:,.2f}{unit}`（{sign}{diff:,.2f} / **{sign}{pct:.2f}%**）"
                )
            elif len(hist) == 1:
                latest = float(hist["Close"].iloc[-1])
                lines.append(f"• **{name}**: `{latest:,.2f}{unit}`")
            else:
                lines.append(f"• **{name}**: データなし")
        except Exception:
            lines.append(f"• **{name}**: 取得エラー")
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

    lines = ["**▲ 強かったセクター・テーマ Top5**"]
    for pct, vr, name, sym in top5:
        sign = "+" if pct >= 0 else ""
        hot = " 🔥出来高急増" if vr >= 1.4 else ""
        lines.append(f"• {name} (`{sym}`): **{sign}{pct:.2f}%** / 出来高 {vr:.2f}倍{hot}")

    lines.append("\n**▼ 弱かったセクター・テーマ Bottom3**")
    for pct, vr, name, sym in bottom3:
        sign = "+" if pct >= 0 else ""
        hot = " ⚠️出来高急増" if vr >= 1.4 else ""
        lines.append(f"• {name} (`{sym}`): **{sign}{pct:.2f}%** / 出来高 {vr:.2f}倍{hot}")

    return "\n".join(lines)


def fetch_news(is_evening: bool) -> str:
    """時間帯に応じたRSSから直近ヘッドラインを収集する"""
    lines = []
    seen = set()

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

    queries = list(COMMON_RSS_QUERIES)
    if is_evening:
        queries = EVENING_EXTRA_QUERIES + queries

    for category, query, hl, gl, ceid, limit in queries:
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


def load_json_list(filepath: str) -> list:
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def save_json_list(filepath: str, data: list, keep: int) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data[-keep:], f, ensure_ascii=False, indent=2)


def send_discord_embed(webhook_url: str, title: str, description: str, color: int) -> None:
    """Discord Embed（色付きカード形式）で4096文字制限に収まるよう分割送信する"""
    max_len = 3800
    chunks = []
    current = ""
    for line in description.splitlines(keepends=True):
        if len(current) + len(line) > max_len:
            chunks.append(current)
            current = line
        else:
            current += line
    if current:
        chunks.append(current)

    for idx, chunk in enumerate(chunks):
        card_title = title if idx == 0 else f"{title}（続き {idx + 1}）"
        payload = {
            "embeds": [
                {
                    "title": card_title[:250],
                    "description": chunk,
                    "color": color,
                }
            ]
        }
        resp = requests.post(webhook_url, json=payload, timeout=30)
        resp.raise_for_status()
        time.sleep(0.5)


def run_morning_flow(
    client: genai.Client,
    model_candidates: list[str],
    now_str: str,
    market_data_text: str,
    sector_flow_text: str,
    news_text: str,
    history: list,
    webhook_url: str,
) -> None:
    """朝（寄り前）モード：米国市場・セクター強弱・国策スクープの抽出と変化判定"""
    color_blue = 0x3498DB

    prompt_step1 = f"""
あなたは客観的なマーケットアナリストです。
以下は寄り前の「主要マーケット指標」「米国セクター・テーマETFの強弱（出来高倍率つき）」「直近24時間のニュース一覧」です。
過去の文脈や思い込みを排除し、**このデータとリストにある事実だけ**をもとに整理してください。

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
・推測や一般論、煽り表現は禁止。データと事実の因果関係のみ書く。
・重複ニュースは統合する。
・全体で1100文字以内に収める。

--- 主要マーケット指標 ---
{market_data_text}

--- 米国セクター・テーマETF ---
{sector_flow_text}

--- ヘッドライン一覧 ---
{news_text}
"""
    zero_base_summary = generate_with_retry(client, prompt_step1, model_candidates)

    recent_logs = history[-5:]
    if recent_logs:
        past_text = "\n\n".join(
            [f"--- {item['timestamp']} ({item.get('session', '')}) ---\n{item['summary']}" for item in recent_logs]
        )
        prompt_step2 = f"""
あなたは相場のリスク管理担当です。
「今回の寄り前要約＋指標＋米国セクター」と「過去数回分のログ」を比較し、**昨日までとの変化・続報・巻き戻し要因**だけを抽出してください。

【確認観点】
1. 昨日まで悪材料（または好材料）だった話に、トーンの変化・修正・続報はあるか？
2. VIX・金利・為替など市場の体温に転換点となる変化はあるか？
3. 連日資金が入っている（または抜けている）セクター・テーマの継続性はどうか？

【厳守ルール】
・変化がない項目は「大きな文脈変化なし」と明記する。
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
        context_diff = "（初回実行のため過去ログなし。次回から変化比較を開始します）"

    history.append(
        {
            "timestamp": now_str,
            "session": "morning",
            "market_data": market_data_text,
            "sector_flow": sector_flow_text,
            "summary": zero_base_summary,
        }
    )
    save_json_list(HISTORY_FILE, history, keep=20)

    # カード1：数値スナップショット
    send_discord_embed(
        webhook_url,
        f"🌅 朝の市場スナップショット｜{now_str}",
        f"**【主要指標】**\n{market_data_text}\n\n**【米国セクター・テーマ強弱】**\n{sector_flow_text}",
        color_blue,
    )
    # カード2：AI分析＋変化チェック
    send_discord_embed(
        webhook_url,
        f"🧠 寄り前AI分析＆変化チェック｜{now_str}",
        f"{zero_base_summary}\n\n━━━━━━━━━━━━━━━━━━\n**🔄 前回からの文脈・変化チェック**\n{context_diff}",
        color_blue,
    )


def run_evening_flow(
    client: genai.Client,
    model_candidates: list[str],
    now_str: str,
    market_data_text: str,
    sector_flow_text: str,
    news_text: str,
    history: list,
    webhook_url: str,
) -> None:
    """夕方（引け後）モード：本日の値動き理由・朝との差異分析・AIオリジナル指標仮説提案"""
    color_orange = 0xE67E22

    # 当日朝ログがあれば取得
    morning_logs = [h for h in history if h.get("session") == "morning"]
    latest_morning = morning_logs[-1] if morning_logs else None
    morning_context = (
        f"--- 本日朝の記録 ({latest_morning['timestamp']}) ---\n"
        f"{latest_morning['market_data']}\n\n{latest_morning['summary']}"
        if latest_morning
        else "（本日朝のログなし）"
    )

    # 処理①：本日の大引け振り返り＆値動き理由の推論
    prompt_review = f"""
あなたは日本株のマーケットアナリスト兼トレードコーチです。
以下は本日の「大引け後の主要指標」「場中・大引け解説を含む最新ニュース」「今朝の市場データとAI分析」です。
事実ベースで本日の相場を振り返り、**なぜ今日そのような値動き（前場と後場の変化、失速・切り返し、物色の偏り）になったのか**を推論してください。

【出力フォーマット】
**■ 1. 本日の日本株値動きの主因（前場・後場の変化の理由）**
- （日経平均や主力株が動いた背景、後場に売られた／買われた理由、場中に出た材料や需給要因を具体的に）

**■ 2. 朝の想定とのギャップ（答え合わせ）**
- （今朝の米国市場・事前材料からの想定通りだった点と、想定とズレた点・織り込み済みで出尽くしになった点）

**■ 3. 引け後〜明日に向けた注目材料・リスク**
- （大引け後に出たニュースや、今夜の米国市場・イベントに向けた警戒ポイント）

【厳守ルール】
・ニュースにない根拠のない作り話は禁止。ニュースと数値の因果関係から論理的に推論する。
・全体で1100文字以内に収める。

--- 大引け後の主要指標 ---
{market_data_text}

--- 米国セクター・テーマETF（参考・前夜データ） ---
{sector_flow_text}

--- 本日朝のログ ---
{morning_context}

--- 直近ニュース一覧（場中解説含む） ---
{news_text}
"""
    evening_review = generate_with_retry(client, prompt_review, model_candidates)

    # 処理②：本日の値動き・ギャップからの「オリジナル指標＆トレード仮説」提案
    past_hypotheses = load_json_list(HYPOTHESES_FILE)
    past_hyp_titles = "\n".join(
        [f"- {h['timestamp']}: {h['hypotheses'][:120]}..." for h in past_hypotheses[-5:]]
    )

    prompt_hypothesis = f"""
あなたはクオンツリサーチャーです。
今日の「大引け振り返り」と「指標・セクターの数値」を踏まえ、個人投資家がPythonで定量化・検証できる**「オリジナル指標（先行サイン）」または「地合いレジーム別のトレード仮説」を2つ**提案してください。

【狙うべきエッジの方向性】
・VIXが20を切って安全が確認されてから入るような「遅行サイン」ではなく、**初動・転換点の1歩手前**を捉える指標。
・あるいは「業績やテーマは強いのに、全体地合いや需給の一時的な歪みだけで売られた（または出遅れている）ギャップ」を数値化する指標。
・後場失速などの「騙し・天井サイン」を事前に察知するフィルター指標。

【出力フォーマット（各仮説150〜250文字程度で簡潔に）】
**💡 仮説1：【指標・ルールの名前】**
- **着眼点（今日の相場からの学び）**：
- **Pythonでの計算式・条件イメージ**：
- **狙うエントリーと撤退条件**：

**💡 仮説2：【指標・ルールの名前】**
- **着眼点（今日の相場からの学び）**：
- **Pythonでの計算式・条件イメージ**：
- **狙うエントリーと撤退条件**：

【過去の提案履歴（重複を避ける参考）】
{past_hyp_titles if past_hyp_titles else "なし"}

=== 本日の主要指標 ===
{market_data_text}

=== 本日の振り返り分析 ===
{evening_review}
"""
    new_hypotheses = generate_with_retry(client, prompt_hypothesis, model_candidates)

    # 履歴＆仮説ログを保存（経験値蓄積）
    history.append(
        {
            "timestamp": now_str,
            "session": "evening",
            "market_data": market_data_text,
            "sector_flow": sector_flow_text,
            "summary": evening_review,
        }
    )
    save_json_list(HISTORY_FILE, history, keep=20)

    past_hypotheses.append(
        {
            "timestamp": now_str,
            "market_data": market_data_text,
            "hypotheses": new_hypotheses,
        }
    )
    save_json_list(HYPOTHESES_FILE, past_hypotheses, keep=50)

    # カード1：引け後スナップショット＋振り返り・朝との差異
    send_discord_embed(
        webhook_url,
        f"🌆 引け後振り返り＆朝との差異｜{now_str}",
        f"**【大引け後スナップショット】**\n{market_data_text}\n\n━━━━━━━━━━━━━━━━━━\n{evening_review}",
        color_orange,
    )
    # カード2：AIオリジナル指標・仮説提案（蓄積用）
    send_discord_embed(
        webhook_url,
        f"🧪 本日の相場から導くオリジナル指標仮説｜{now_str}",
        f"{new_hypotheses}\n\n*※この仮説は `hypotheses.json` に自動保存されました*",
        color_orange,
    )


def main() -> None:
    api_key = os.environ["GEMINI_API_KEY"]
    webhook_url = os.environ["DISCORD_WEBHOOK_URL"]
    client = genai.Client(api_key=api_key)

    now_jst = datetime.now(JST)
    now_str = now_jst.strftime("%Y-%m-%d %H:%M JST")
    is_evening = now_jst.hour >= 14

    market_data_text = fetch_market_data()
    sector_flow_text = fetch_us_sector_flow()
    news_text = fetch_news(is_evening=is_evening)

    if not news_text:
        send_discord_embed(webhook_url, f"⚠️ 取得エラー｜{now_str}", "ニュースを取得できませんでした。", 0xE74C3C)
        return

    model_candidates = get_available_models(client)
    history = load_json_list(HISTORY_FILE)

    try:
        if is_evening:
            run_evening_flow(
                client,
                model_candidates,
                now_str,
                market_data_text,
                sector_flow_text,
                news_text,
                history,
                webhook_url,
            )
        else:
            run_morning_flow(
                client,
                model_candidates,
                now_str,
                market_data_text,
                sector_flow_text,
                news_text,
                history,
                webhook_url,
            )
    except Exception as e:
        send_discord_embed(
            webhook_url,
            f"⚠️ AI要約スキップ・数値速報｜{now_str}",
            f"Google側混雑のためAI分析をスキップしました。\n\n"
            f"**【主要指標】**\n{market_data_text}\n\n"
            f"**【米国セクター強弱】**\n{sector_flow_text}\n\n"
            f"エラー詳細: `{str(e)[:200]}`",
            0xE74C3C,
        )
        raise


if __name__ == "__main__":
    main()
