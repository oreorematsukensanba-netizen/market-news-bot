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
MACRO_FILE = "macro_scenario.json"
PLAYBOOKS_FILE = "playbooks.json"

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


def load_json_data(filepath: str, default):
    if not os.path.exists(filepath):
        return default
    with open(filepath, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return default


def save_json_list(filepath: str, data: list, keep: int) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data[-keep:], f, ensure_ascii=False, indent=2)


def save_json_dict(filepath: str, data: dict) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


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


def update_macro_scenario(
    client: genai.Client,
    model_candidates: list[str],
    now_str: str,
    session_label: str,
    market_data_text: str,
    sector_flow_text: str,
    daily_summary: str,
) -> tuple[dict, str]:
    """大局シナリオ（macro_scenario.json）を読み込み、本日の動きから更新する"""
    current_macro = load_json_data(MACRO_FILE, {})
    prev_version = current_macro.get("version", 0)
    prev_text = current_macro.get("scenario_text", "")
    prev_updated = current_macro.get("updated_at", "なし")

    if not prev_text:
        prompt_init = f"""
あなたはグローバルマクロ＆日本株のチーフストラテジストです。
以下の最新マーケットデータ・米国セクター動向・本日の市況分析をもとに、個人投資家が日々のトレードの軸とする**「大局シナリオ（ベースケース Ver.1）」**を構築してください。

【出力フォーマット】
**■ 現在の地合いレジーム＆推奨トレードスタイル**
- レジーム名：（例：金利・為替警戒のボックス圏／業績相場への移行期 など）
- 推奨スタイル・建玉方針：（例：ギャップアップの高値追い厳禁、好業績株の需給悪化押し目拾い、建玉サイズ上限70%など）

**■ メインシナリオ（想定確率：〇〇%｜期間：1〜3ヶ月）**
- （日米の金利・為替・金融政策・業績トレンドを踏まえた本命の相場展開と主役セクター）

**■ サブシナリオ／リスクケース（想定確率：〇〇%）**
- （メインシナリオが崩れる場合に想定すべき別ルート）

**■ シナリオ転換トリガー（監視すべき数値・イベント）**
- （例：VIXが〇〇超え定着、ドル円が〇〇円突破/割れ、米10年債〇〇%突破など、シナリオを書き換える基準）

【厳守ルール】
・根拠のない極端なニュースや未確認の噂は採用しない。
・全体で950文字以内に収める。

=== 最新指標 ===
{market_data_text}

=== 米国セクター強弱 ===
{sector_flow_text}

=== 本日の市況分析 ===
{daily_summary}
"""
        new_scenario_text = generate_with_retry(client, prompt_init, model_candidates)
        diff_note = "🆕 **初回の大局シナリオ（Ver.1）を構築しました。** 以降、毎日の値動きと材料を受けて自動修正・確率更新を行います。"
        new_macro = {
            "version": 1,
            "updated_at": now_str,
            "scenario_text": new_scenario_text,
        }
        save_json_dict(MACRO_FILE, new_macro)
        return new_macro, diff_note

    prompt_update = f"""
あなたはグローバルマクロ＆日本株のチーフストラテジストです。
現在保持している「大局シナリオ（Ver.{prev_version} / 最終更新: {prev_updated}）」に対し、今回の「{session_label}の指標・米国セクター・市況分析」を突き合わせて、**大局シナリオを最新状態へアップデート（微修正または確率変更）**してください。

【出力フォーマット（必ず以下の区切り文字 `===DIFF===` で2つに分けること）】
（前半：アップデート後の最新大局シナリオ全文）
**■ 現在の地合いレジーム＆推奨トレードスタイル**
- レジーム名：
- 推奨スタイル・建玉方針：

**■ メインシナリオ（想定確率：〇〇%｜期間：1〜3ヶ月）**
- （最新状況を反映した本命見立て）

**■ サブシナリオ／リスクケース（想定確率：〇〇%）**
- （最新状況を反映したリスクケース）

**■ シナリオ転換トリガー（監視ライン）**
- （継続または修正した監視ライン）

===DIFF===
（後半：前回 Ver.{prev_version} からの変更点・確率修正の理由を300文字以内で簡潔に。大きな変化がなければ「大局の前提は維持（微調整のみ）」と理由を書く）

【厳守ルール】
・1日の小さな値動きだけで大局シナリオをコロコロ変えすぎないこと（ノイズと構造変化を区別する）。
・ただし確率の増減（例：65%→60%）や転換トリガーへの接近度合いは毎回点検して反映する。
・全体で1250文字以内に収める。

=== 前回の大局シナリオ（Ver.{prev_version}） ===
{prev_text}

=== 今回の主要指標 ===
{market_data_text}

=== 今回の米国セクター強弱 ===
{sector_flow_text}

=== 今回の市況分析（{session_label}） ===
{daily_summary}
"""
    raw_res = generate_with_retry(client, prompt_update, model_candidates)
    if "===DIFF===" in raw_res:
        parts = raw_res.split("===DIFF===", 1)
        new_scenario_text = parts[0].strip()
        diff_note = parts[1].strip()
    else:
        new_scenario_text = raw_res.strip()
        diff_note = "（最新の市場データを反映してシナリオを更新しました）"

    new_version = prev_version + 1
    new_macro = {
        "version": new_version,
        "updated_at": now_str,
        "scenario_text": new_scenario_text,
    }
    save_json_dict(MACRO_FILE, new_macro)
    return new_macro, diff_note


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
    """朝（寄り前）モード：指標・材料整理＋過去プレイブック照合＋大局シナリオ点検"""
    color_blue = 0x3498DB
    color_purple = 0x9B59B6

    playbooks = load_json_data(PLAYBOOKS_FILE, [])
    recent_rules = "\n".join(
        [f"- [{p['timestamp']}] {p['rule']}" for p in playbooks[-10:]]
    )

    prompt_step1 = f"""
あなたは客観的なマーケットアナリスト兼トレード戦略参謀です。
以下は寄り前の「主要マーケット指標」「米国セクター・テーマETFの強弱」「直近24時間のニュース一覧」および「過去に蓄積された行動プレイブック（教訓ルール集）」です。
**データと事実だけ**をもとに整理し、さらに過去のプレイブックに照らして**今日特に警戒すべき立ち回り（例：前場利確優先、ギャップアップ追い厳禁など）**があれば明記してください。

【出力フォーマット】
**■ 1. 本日の重要材料トップ5（値動きの主因・国策スクープ含む）**
- （材料の事実と、どの市場・セクター・関連業界に影響するかを簡潔に）

**■ 2. マクロ・金利・為替・ボラティリティの要点**
- （米10年債・ドル円・VIXの実際の数値とニュースを結びつけて簡潔に）

**■ 3. 米国セクター物色・新テーマ判定**
- 強かった／弱かったセクターの主因・思惑
- 出来高倍率も踏まえ「一時的な反発・調整」か「次のテーマ（資金ローテーション初動）」かの見立て
- 今日の日本株セクターへの波及ポイント

**■ 4. 過去プレイブック照合（本日の事前アラート）**
- （蓄積された過去ルールの中で、今日の指標・地合い条件と一致するものがあれば事前行動指示として記載。なければ「特段の警戒パターン合致なし」）

【厳守ルール】
・推測や煽り表現、未確認の極端な噂は採用しない。データと事実の因果関係のみ書く。
・重複ニュースは統合する。
・全体で1250文字以内に収める。

--- 過去の行動プレイブック（蓄積ルール集） ---
{recent_rules if recent_rules else "（まだ蓄積ルールなし）"}

--- 主要マーケット指標 ---
{market_data_text}

--- 米国セクター・テーマETF ---
{sector_flow_text}

--- ヘッドライン一覧 ---
{news_text}
"""
    zero_base_summary = generate_with_retry(client, prompt_step1, model_candidates)

    macro_data, macro_diff = update_macro_scenario(
        client=client,
        model_candidates=model_candidates,
        now_str=now_str,
        session_label="朝・寄り前",
        market_data_text=market_data_text,
        sector_flow_text=sector_flow_text,
        daily_summary=zero_base_summary,
    )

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

    send_discord_embed(
        webhook_url,
        f"🌅 朝の市場スナップショット｜{now_str}",
        f"**【主要指標】**\n{market_data_text}\n\n**【米国セクター・テーマ強弱】**\n{sector_flow_text}",
        color_blue,
    )
    send_discord_embed(
        webhook_url,
        f"🧠 寄り前AI市況分析＆事前アラート｜{now_str}",
        zero_base_summary,
        color_blue,
    )
    send_discord_embed(
        webhook_url,
        f"🧭 大局シナリオ＆レジーム判定（Ver.{macro_data['version']}）｜{now_str}",
        f"**【今回のシナリオ点検・修正ポイント】**\n{macro_diff}\n\n━━━━━━━━━━━━━━━━━━\n{macro_data['scenario_text']}",
        color_purple,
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
    """夕方（引け後）モード：5軸事後検証（Post-Mortem）＋プレイブック学習＋シナリオ修正＋指標仮説"""
    color_orange = 0xE67E22
    color_purple = 0x9B59B6

    morning_logs = [h for h in history if h.get("session") == "morning"]
    latest_morning = morning_logs[-1] if morning_logs else None
    morning_context = (
        f"--- 本日朝の記録 ({latest_morning['timestamp']}) ---\n"
        f"{latest_morning['market_data']}\n\n{latest_morning['summary']}"
        if latest_morning
        else "（本日朝のログなし）"
    )

    # 処理①：5軸の厳格な事後検証（Post-Mortem）＆プレイブック抽出
    prompt_review = f"""
あなたはプロップファームのリスク管理官兼トレードコーチです。
本日の「大引け後の指標」「場中ニュース」「今朝の市場データとAI分析」を突き合わせ、結果論（後知恵バイアス）を排した厳格な**5軸の事後検証（Post-Mortem）**を行ってください。

【出力フォーマット（必ず末尾に `===RULE===` をつけて抽出ルールを1行書くこと）】
**■ 1. 本日の値動きの主因と事前予想とのギャップ**
- （前場・後場の変化の理由と、朝の想定通りだった点／相反した点）

**■ 2. 最適だった立ち回り（エントリー・ホールド・エグジット・見送り）**
- （事前のリスク管理を前提とした上で、最も期待値が高かった行動と時間軸）

**■ 3. 事前予測可能性の判定：【高 ／ 中 ／ 低（突発イベント）】**
- （朝の時点、あるいは前場前半の板・指標の動きから事前に察知できたサインは何だったか）

**■ 4. シナリオ崩壊の分水嶺（ザラ場撤退スイッチ）＆資金の逃げ先**
- （予想と逆行した際、どの時間・価格・指標の崩れで撤退すべきだったか／逆に逆行高した資金の逃げ先はどこだったか）

**■ 5. パターンの再現性評価：【高 ／ 中 ／ 低】**
- （今後も同じ条件が揃えば機能する構造的な歪みか、今回限りの特殊事情か）

===RULE===
（再現性が「高」または「中」の場合のみ、翌朝以降の事前アラートとして使える行動ルールを「【条件】〜のときは、【行動】〜せよ」の形式で120文字以内に1行で書く。再現性「低」なら「NONE」とだけ書く）

【厳守ルール】
・未確認の極端な噂や釣り見出しは採用しない。
・本文は1250文字以内に収める。

--- 大引け後の主要指標 ---
{market_data_text}

--- 米国セクター・テーマETF（参考・前夜データ） ---
{sector_flow_text}

--- 本日朝のログ ---
{morning_context}

--- 直近ニュース一覧（場中解説含む） ---
{news_text}
"""
    raw_review = generate_with_retry(client, prompt_review, model_candidates)
    if "===RULE===" in raw_review:
        parts = raw_review.split("===RULE===", 1)
        evening_review = parts[0].strip()
        extracted_rule = parts[1].strip()
    else:
        evening_review = raw_review.strip()
        extracted_rule = "NONE"

    # 再現性のあるルールをプレイブックに自動保存
    playbooks = load_json_data(PLAYBOOKS_FILE, [])
    rule_saved_msg = "（今回は再現性「低」のため新規ルール追加なし）"
    if extracted_rule and extracted_rule != "NONE" and len(extracted_rule) > 10:
        playbooks.append(
            {
                "timestamp": now_str,
                "rule": extracted_rule,
            }
        )
        save_json_list(PLAYBOOKS_FILE, playbooks, keep=40)
        rule_saved_msg = f"📌 **新規プレイブック登録（明朝以降に自動照合）**:\n> {extracted_rule}"

    # 処理②：大局シナリオのアップデート
    macro_data, macro_diff = update_macro_scenario(
        client=client,
        model_candidates=model_candidates,
        now_str=now_str,
        session_label="夕方・大引け後",
        market_data_text=market_data_text,
        sector_flow_text=sector_flow_text,
        daily_summary=evening_review,
    )

    # 処理③：最新の大局レジーム＆本日の事後検証に合致した「オリジナル指標仮説」提案
    past_hypotheses = load_json_data(HYPOTHESES_FILE, [])
    past_hyp_titles = "\n".join(
        [f"- {h['timestamp']}: {h['hypotheses'][:120]}..." for h in past_hypotheses[-5:]]
    )

    prompt_hypothesis = f"""
あなたはクオンツリサーチャーです。
現在の大局シナリオ（地合いレジーム）と本日の5軸事後検証を踏まえ、**「今の地合いレジームに合致し、Pythonで定量化・検証できるオリジナル指標（先行サイン）とトレード仮説」を2つ**提案してください。

【狙うべきエッジの方向性】
・現在の大局レジームに適合し、かつ本日の事後検証で見つかった「事前察知サイン」や「撤退スイッチ」を数値化したもの。
・VIXが20を切って安全が確認されてから入るような「遅行サイン」ではなく、**初動・転換点の1歩手前**を捉える指標。
・あるいは「業績やテーマは強いのに、全体地合いや需給の一時的な歪みだけで売られた（または出遅れている）ギャップ」を数値化する指標。

【出力フォーマット（各仮説150〜250文字程度で簡潔に）】
**💡 仮説1：【指標・ルールの名前】**
- **適合するレジームと着眼点**：
- **Pythonでの計算式・条件イメージ**：
- **狙うエントリーと撤退条件**：

**💡 仮説2：【指標・ルールの名前】**
- **適合するレジームと着眼点**：
- **Pythonでの計算式・条件イメージ**：
- **狙うエントリーと撤退条件**：

【過去の提案履歴（重複を避ける参考）】
{past_hyp_titles if past_hyp_titles else "なし"}

=== 現在の大局シナリオ（Ver.{macro_data['version']}） ===
{macro_data['scenario_text']}

=== 本日の主要指標 ===
{market_data_text}

=== 本日の事後検証分析 ===
{evening_review}
"""
    new_hypotheses = generate_with_retry(client, prompt_hypothesis, model_candidates)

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
            "macro_version": macro_data["version"],
            "market_data": market_data_text,
            "hypotheses": new_hypotheses,
        }
    )
    save_json_list(HYPOTHESES_FILE, past_hypotheses, keep=50)

    # カード1：引け後スナップショット＋5軸事後検証＋プレイブック学習結果
    send_discord_embed(
        webhook_url,
        f"🌆 引け後5軸事後検証（Post-Mortem）｜{now_str}",
        f"**【大引け後スナップショット】**\n{market_data_text}\n\n━━━━━━━━━━━━━━━━━━\n{evening_review}\n\n━━━━━━━━━━━━━━━━━━\n{rule_saved_msg}",
        color_orange,
    )
    # カード2：アップデートされた大局シナリオ（紫カード）
    send_discord_embed(
        webhook_url,
        f"🧭 大局シナリオ更新（Ver.{macro_data['version']}）｜{now_str}",
        f"**【本日の動きを受けた修正ポイント】**\n{macro_diff}\n\n━━━━━━━━━━━━━━━━━━\n{macro_data['scenario_text']}",
        color_purple,
    )
    # カード3：現レジーム適合のオリジナル指標・仮説提案
    send_discord_embed(
        webhook_url,
        f"🧪 現レジーム適合のオリジナル指標仮説｜{now_str}",
        f"{new_hypotheses}\n\n*※仮説(`hypotheses.json`)・シナリオ(`macro_scenario.json`)・ルール(`playbooks.json`)を自動更新しました*",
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
    history = load_json_data(HISTORY_FILE, [])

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
