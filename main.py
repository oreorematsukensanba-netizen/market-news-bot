import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import feedparser
import pandas as pd
import requests
import yfinance as yf
from google import genai

# --- 設定 ---
JST = timezone(timedelta(hours=9))
HISTORY_FILE = "history.json"
HYPOTHESES_FILE = "hypotheses.json"
MACRO_FILE = "macro_scenario.json"
PLAYBOOKS_FILE = "playbooks.json"

# ① 主要マーケット指標（短期＋過去1年の中期位置）
MARKET_TICKERS = [
    ("日経平均", "^N225", ""),
    ("S&P500", "^GSPC", ""),
    ("NASDAQ", "^IXIC", ""),
    ("SOX指数", "^SOX", ""),
    ("VIX", "^VIX", ""),
    ("米10年債利回り", "^TNX", "%"),
    ("ドル円", "JPY=X", "円"),
]

# ② 米国セクター＆テーマETF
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

# ③ 東証TOPIX-17 全17業種ETF（日本株の市場の幅・独自セクター循環用）
JP_SECTOR_ETFS = [
    ("食品", "1617.T"),
    ("エネルギー資源", "1618.T"),
    ("建設・資材", "1619.T"),
    ("素材・化学", "1620.T"),
    ("医薬品", "1621.T"),
    ("自動車・輸送機", "1622.T"),
    ("鉄鋼・非鉄", "1623.T"),
    ("機械", "1624.T"),
    ("電機・精密", "1625.T"),
    ("情報通信・サービス", "1626.T"),
    ("電力・ガス", "1627.T"),
    ("運輸・物流", "1628.T"),
    ("商社・卸売", "1629.T"),
    ("小売", "1630.T"),
    ("銀行", "1631.T"),
    ("金融(除く銀行)", "1632.T"),
    ("不動産", "1633.T"),
]

# 日本株テーマ・新興追加監視枠（モメンタムランキング用）
JP_EXTRA_ETFS = [
    ("日経半導体", "200A.T"),
    ("東証グロース250", "2516.T"),
]

# ④ キーワードなしの網羅枠
TOPIC_RSS_FEEDS = [
    (
        "ビジネス総合(網羅)",
        "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=ja&gl=JP&ceid=JP:ja",
        15,
    ),
]

# ⑤ 検索RSSクエリ（朝・共通）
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

# ⑥ 夕方専用追加クエリ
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


def _pct_change(series: pd.Series, lookback: int) -> float | None:
    if series is None or len(series) <= lookback:
        return None
    latest = float(series.iloc[-1])
    base = float(series.iloc[-(lookback + 1)])
    if base == 0 or math.isnan(latest) or math.isnan(base):
        return None
    return ((latest - base) / base) * 100


def _normalize_series(series: pd.Series) -> pd.Series:
    s = series.dropna().copy()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")]


def _calc_overheat_signal(hist: pd.DataFrame, label: str) -> str | None:
    """25日線乖離・出来高倍率・上ヒゲ比率から高値圏売りぶつけ/過熱/投げ売りを検知する"""
    if hist is None or len(hist) < 26:
        return None
    closes = hist["Close"].dropna()
    if len(closes) < 26:
        return None
    latest_close = float(closes.iloc[-1])
    ma25 = float(closes.tail(25).mean())
    if ma25 <= 0:
        return None
    dev25 = ((latest_close - ma25) / ma25) * 100

    vol_series = hist["Volume"].dropna()
    if len(vol_series) >= 2:
        latest_vol = float(vol_series.iloc[-1])
        avg_vol = float(vol_series.iloc[:-1].tail(20).mean())
        vol_ratio = (latest_vol / avg_vol) if avg_vol > 0 else 1.0
    else:
        vol_ratio = 1.0

    last_row = hist.iloc[-1]
    o_val = float(last_row.get("Open", latest_close))
    h_val = float(last_row.get("High", latest_close))
    l_val = float(last_row.get("Low", latest_close))
    bar_range = h_val - l_val
    upper_wick = ((h_val - max(o_val, latest_close)) / bar_range) if bar_range > 0 else 0.0

    flag = "平常"
    if dev25 >= 3.0 and vol_ratio >= 1.3 and upper_wick >= 0.40:
        flag = "🔥高値圏・売りぶつけ痕跡（FOMO警戒）"
    elif dev25 >= 5.0:
        flag = "⚠️短期過熱（25日線乖離大）"
    elif dev25 <= -5.0 and vol_ratio >= 1.4:
        flag = "💧投げ売り・底打ち警戒圏"
    elif dev25 <= -5.0:
        flag = "❄️売られすぎ圏"

    return (
        f"• **{label}**: 25MA乖離 `{dev25:+.1f}%` / 出来高 `{vol_ratio:.2f}倍` / 上ヒゲ `{upper_wick*100:.0f}%` → {flag}"
    )


def fetch_market_data() -> tuple[str, str, pd.Series | None, pd.Series | None]:
    """主要指標（短期＋過去1年の中期位置）と米国側センチメント定量指標を取得する"""
    lines = []
    vix_hist = None
    n225_hist = None
    usdjpy_hist = None

    for name, symbol, unit in MARKET_TICKERS:
        try:
            hist = yf.Ticker(symbol).history(period="1y").dropna(subset=["Close"])
            closes = hist["Close"]
            if symbol == "^VIX":
                vix_hist = closes
            elif symbol == "^N225":
                n225_hist = closes
            elif symbol == "JPY=X":
                usdjpy_hist = closes

            if len(closes) >= 2:
                latest = float(closes.iloc[-1])
                prev = float(closes.iloc[-2])
                diff = latest - prev
                pct_1d = (diff / prev) * 100
                sign = "+" if diff >= 0 else ""

                meta_parts = []
                p1m = _pct_change(closes, 20)
                p3m = _pct_change(closes, 60)
                if p1m is not None:
                    meta_parts.append(f"1M {p1m:+.1f}%")
                if p3m is not None:
                    meta_parts.append(f"3M {p3m:+.1f}%")
                if len(closes) >= 200:
                    ma200 = float(closes.tail(200).mean())
                    if ma200 > 0:
                        dev200 = ((latest - ma200) / ma200) * 100
                        meta_parts.append(f"200MA比 {dev200:+.1f}%")
                high_52w = float(closes.max())
                if high_52w > 0 and symbol not in ("^VIX", "^TNX"):
                    from_high = ((latest - high_52w) / high_52w) * 100
                    meta_parts.append(f"52W高値比 {from_high:+.1f}%")

                meta_str = f"\n  └ {' ｜ '.join(meta_parts)}" if meta_parts else ""
                lines.append(
                    f"• **{name}**: `{latest:,.2f}{unit}`（{sign}{diff:,.2f} / **{sign}{pct_1d:.2f}%**）{meta_str}"
                )
            elif len(closes) == 1:
                latest = float(closes.iloc[-1])
                lines.append(f"• **{name}**: `{latest:,.2f}{unit}`")
            else:
                lines.append(f"• **{name}**: データなし")
        except Exception:
            lines.append(f"• **{name}**: 取得エラー")

    # 米国センチメント定量指標
    sent_lines = []
    try:
        if vix_hist is not None and len(vix_hist) >= 20:
            vix_now = float(vix_hist.iloc[-1])
            vix_20h = float(vix_hist.tail(20).max())
            drop_from_peak = ((vix_now - vix_20h) / vix_20h) * 100 if vix_20h > 0 else 0.0
            vix_5d = _pct_change(vix_hist, 5)
            vix_5d_str = f"{vix_5d:+.1f}%" if vix_5d is not None else "N/A"
            peak_flag = "（恐怖ピークアウト初動）" if drop_from_peak <= -10.0 and vix_now >= 18.0 else ""
            sent_lines.append(
                f"• **VIXピークアウト度**: 現在 `{vix_now:.2f}`（20日高値 `{vix_20h:.2f}` から **{drop_from_peak:+.1f}%** / 5日比 {vix_5d_str}）{peak_flag}"
            )
    except Exception:
        pass

    try:
        iwm = yf.Ticker("IWM").history(period="3mo").dropna(subset=["Close"])["Close"]
        spy = yf.Ticker("SPY").history(period="3mo").dropna(subset=["Close"])["Close"]
        iwm_5d, spy_5d = _pct_change(iwm, 5), _pct_change(spy, 5)
        iwm_20d, spy_20d = _pct_change(iwm, 20), _pct_change(spy, 20)
        if None not in (iwm_5d, spy_5d, iwm_20d, spy_20d):
            rs_5d = iwm_5d - spy_5d
            rs_20d = iwm_20d - spy_20d
            mood = "リスク選好（小型優位）" if rs_5d > 0.5 else ("防御寄り（大型退避）" if rs_5d < -0.5 else "中立")
            sent_lines.append(
                f"• **米・小型/大型選好（IWM vs SPY）**: 5日差 `{rs_5d:+.2f}%` / 20日差 `{rs_20d:+.2f}%` → **{mood}**"
            )
    except Exception:
        pass

    sentiment_quant_text = "\n".join(sent_lines) if sent_lines else "• 米国センチメント定量指標：取得エラー"
    return "\n".join(lines), sentiment_quant_text, n225_hist, usdjpy_hist


def fetch_jp_internal_xray(
    n225_hist: pd.Series | None, usdjpy_hist: pd.Series | None
) -> tuple[str, str]:
    """日本株内部レントゲン（ドル建て225・NT倍率・市場の幅・FOMO過熱・健全度スコア）と日本株セクターランキングを算出する"""
    xray_lines = []
    usd_n225_20d = 0.0

    # 1. ドル建て日経225（海外勢目線の本気度）
    try:
        if n225_hist is not None and usdjpy_hist is not None and len(n225_hist) >= 20:
            s_n225 = _normalize_series(n225_hist)
            s_fx = _normalize_series(usdjpy_hist)
            df_usd = pd.concat([s_n225.rename("n225"), s_fx.rename("fx")], axis=1).ffill().dropna()
            usd_n225 = df_usd["n225"] / df_usd["fx"]
            if len(usd_n225) >= 21:
                latest_usd = float(usd_n225.iloc[-1])
                u1d = _pct_change(usd_n225, 1) or 0.0
                u5d = _pct_change(usd_n225, 5) or 0.0
                usd_n225_20d = _pct_change(usd_n225, 20) or 0.0
                extra = []
                if len(usd_n225) >= 200:
                    ma200 = float(usd_n225.tail(200).mean())
                    if ma200 > 0:
                        extra.append(f"200MA比 {((latest_usd - ma200) / ma200) * 100:+.1f}%")
                high52 = float(usd_n225.max())
                if high52 > 0:
                    extra.append(f"52W高値比 {((latest_usd - high52) / high52) * 100:+.1f}%")
                extra_str = f"（{' / '.join(extra)}）" if extra else ""
                xray_lines.append(
                    f"• **ドル建て日経225（海外勢目線）**: `${latest_usd:,.2f}`（1D `{u1d:+.2f}%` / 5D `{u5d:+.1f}%` / 20D `{usd_n225_20d:+.1f}%`）{extra_str}"
                )
    except Exception:
        pass

    # 2. NT倍率トレンド & グロース250 vs TOPIX（個人マネー循環） & 過熱検知
    topix_hist = None
    n225_etf_hist = None
    growth_hist = None
    topix_20d = 0.0
    n225_5d = 0.0

    try:
        topix_hist = yf.Ticker("1306.T").history(period="3mo").dropna(subset=["Close"])
        n225_etf_hist = yf.Ticker("1321.T").history(period="3mo").dropna(subset=["Close"])
        growth_hist = yf.Ticker("2516.T").history(period="3mo").dropna(subset=["Close"])

        t_close = topix_hist["Close"]
        n_close = n225_etf_hist["Close"]
        g_close = growth_hist["Close"]

        topix_20d = _pct_change(t_close, 20) or 0.0
        n225_5d = _pct_change(n_close, 5) or 0.0

        nt_5d = (n225_5d - (_pct_change(t_close, 5) or 0.0))
        nt_20d = ((_pct_change(n_close, 20) or 0.0) - topix_20d)
        nt_label = "値がさ・日経偏重" if nt_5d > 0.6 else ("TOPIX・幅広い買い" if nt_5d < -0.6 else "均衡")
        xray_lines.append(
            f"• **NT倍率トレンド（日経 vs TOPIX）**: 5日差 `{nt_5d:+.2f}%` / 20日差 `{nt_20d:+.2f}%` → **{nt_label}**"
        )

        g_5d = _pct_change(g_close, 5) or 0.0
        t_5d = _pct_change(t_close, 5) or 0.0
        g_20d = _pct_change(g_close, 20) or 0.0
        gt_5d = g_5d - t_5d
        gt_20d = g_20d - topix_20d
        g_label = (
            "個人マネー活発（出遅れ循環/FOMO注意）"
            if gt_5d > 1.2
            else ("大型偏重・新興離散" if gt_5d < -1.2 else "中立")
        )
        xray_lines.append(
            f"• **個人マネー温度（グロース250 vs TOPIX）**: 5日差 `{gt_5d:+.2f}%` / 20日差 `{gt_20d:+.2f}%` → **{g_label}**"
        )
    except Exception:
        pass

    # 3. 東証17業種ETFブレッドス（市場の幅）＆ 日本株セクターモメンタムランキング
    above_5ma = 0
    above_25ma = 0
    valid_sectors = 0
    jp_rows = []

    for name, symbol in JP_SECTOR_ETFS + JP_EXTRA_ETFS:
        is_topix17 = any(symbol == s for _, s in JP_SECTOR_ETFS)
        try:
            hist = yf.Ticker(symbol).history(period="3mo").dropna(subset=["Close"])
            closes = hist["Close"]
            if len(closes) < 26:
                continue
            latest = float(closes.iloc[-1])
            ma5 = float(closes.tail(5).mean())
            ma25 = float(closes.tail(25).mean())
            if is_topix17:
                valid_sectors += 1
                if latest > ma5:
                    above_5ma += 1
                if latest > ma25:
                    above_25ma += 1

            p1 = _pct_change(closes, 1)
            p5 = _pct_change(closes, 5)
            p20 = _pct_change(closes, 20)
            if p1 is None or p5 is None:
                continue
            rs20 = (p20 - topix_20d) if p20 is not None else 0.0

            vol_series = hist["Volume"].dropna()
            if len(vol_series) >= 2:
                latest_vol = float(vol_series.iloc[-1])
                avg_vol = float(vol_series.iloc[:-1].tail(20).mean())
                vol_ratio = (latest_vol / avg_vol) if avg_vol > 0 else 1.0
            else:
                vol_ratio = 1.0

            vol_weight = min(max(vol_ratio, 0.5), 2.5)
            score = (p1 * 0.4 + p5 * 0.35 + rs20 * 0.25) * vol_weight
            jp_rows.append((score, p1, p5, rs20, vol_ratio, name, symbol))
        except Exception:
            continue

    # 市場の幅＆日本株モメンタム健全度スコア（0〜100）
    if valid_sectors > 0:
        b5_pct = (above_5ma / valid_sectors) * 100
        b25_pct = (above_25ma / valid_sectors) * 100
        div_warn = ""
        if n225_5d > 1.0 and b5_pct < 50:
            div_warn = " ⚠️**指数上昇×市場の幅縮小（ハリボテ警戒）**"
        elif n225_5d < -1.0 and b5_pct >= 60:
            div_warn = " 💡**指数下落×業種底堅い（押し目好機）**"

        xray_lines.append(
            f"• **東証17業種ブレッドス（市場の幅）**: 5日線上 `{above_5ma}/{valid_sectors}業種 ({b5_pct:.0f}%)` / 25日線上 `{above_25ma}/{valid_sectors}業種 ({b25_pct:.0f}%)`{div_warn}"
        )

        # 健全度スコア算出（幅5日35点＋幅25日35点＋ドル建て日経20日勢い30点）
        usd_pts = max(0.0, min(30.0, ((usd_n225_20d + 5.0) / 10.0) * 30.0))
        health_score = round((b5_pct / 100.0) * 35.0 + (b25_pct / 100.0) * 35.0 + usd_pts)
        health_label = (
            "強固な本物の上昇"
            if health_score >= 75
            else ("健全・循環物色" if health_score >= 55 else ("選別・警戒ゾーン" if health_score >= 35 else "内部悪化・防御優先"))
        )
        xray_lines.insert(
            0,
            f"• **日本株モメンタム健全度スコア**: **`{health_score} / 100`**（{health_label}）",
        )

    # 4. 高値圏過熱・売りぶつけ（FOMO）サイン
    overheat_lines = []
    for h_df, lbl in [
        (n225_etf_hist, "日経225(1321)"),
        (topix_hist, "TOPIX(1306)"),
        (growth_hist, "グロース250(2516)"),
    ]:
        sig = _calc_overheat_signal(h_df, lbl)
        if sig:
            overheat_lines.append(sig)
    if overheat_lines:
        xray_lines.append("\n**【過熱・FOMO売りぶつけ検知】**\n" + "\n".join(overheat_lines))

    # 日本株セクターランキング整形
    if jp_rows:
        jp_rows.sort(key=lambda x: x[0], reverse=True)
        top5 = jp_rows[:5]
        bottom3 = jp_rows[-3:]
        s_lines = ["**▲ 日本株モメンタム上位 Top5（対TOPIX RS×出来高）**"]
        for score, p1, p5, rs20, vr, name, sym in top5:
            hot = " 🔥出来高急増" if vr >= 1.4 else ""
            s_lines.append(
                f"• {name} (`{sym}`): スコア `{score:+.2f}` ｜ 1D **{p1:+.2f}%** / 5D {p5:+.1f}% / 20日RS {rs20:+.1f}% / 出来高 {vr:.2f}倍{hot}"
            )
        s_lines.append("\n**▼ 日本株モメンタム下位 Bottom3**")
        for score, p1, p5, rs20, vr, name, sym in bottom3:
            hot = " ⚠️出来高急増" if vr >= 1.4 else ""
            s_lines.append(
                f"• {name} (`{sym}`): スコア `{score:+.2f}` ｜ 1D **{p1:+.2f}%** / 5D {p5:+.1f}% / 20日RS {rs20:+.1f}% / 出来高 {vr:.2f}倍{hot}"
            )
        jp_sector_text = "\n".join(s_lines)
    else:
        jp_sector_text = "日本株セクターデータ取得エラー"

    xray_text = "\n".join(xray_lines) if xray_lines else "日本株内部データ取得エラー"
    return xray_text, jp_sector_text


def fetch_us_sector_flow() -> str:
    """米国セクターETFの騰落率・5日モメンタム・対S&P500相対強度(20日RS)・出来高加重スコアを算出する"""
    try:
        spy_closes = yf.Ticker("SPY").history(period="3mo").dropna(subset=["Close"])["Close"]
        spy_20d = _pct_change(spy_closes, 20) or 0.0
    except Exception:
        spy_20d = 0.0

    rows = []
    for name, symbol in US_SECTOR_ETFS:
        try:
            hist = yf.Ticker(symbol).history(period="3mo").dropna(subset=["Close"])
            closes = hist["Close"]
            if len(closes) < 6:
                continue
            pct_1d = _pct_change(closes, 1)
            pct_5d = _pct_change(closes, 5)
            pct_20d = _pct_change(closes, 20)
            if pct_1d is None or pct_5d is None:
                continue
            rs_20d = (pct_20d - spy_20d) if pct_20d is not None else 0.0

            vol_series = hist["Volume"].dropna()
            if len(vol_series) >= 2:
                latest_vol = float(vol_series.iloc[-1])
                avg_vol = float(vol_series.iloc[:-1].tail(20).mean())
                vol_ratio = (latest_vol / avg_vol) if avg_vol > 0 else 1.0
            else:
                vol_ratio = 1.0

            vol_weight = min(max(vol_ratio, 0.5), 2.5)
            mom_score = (pct_1d * 0.4 + pct_5d * 0.35 + rs_20d * 0.25) * vol_weight
            rows.append((mom_score, pct_1d, pct_5d, rs_20d, vol_ratio, name, symbol))
        except Exception:
            continue

    if not rows:
        return "米国セクターデータ取得エラー"

    rows.sort(key=lambda x: x[0], reverse=True)
    top5 = rows[:5]
    bottom3 = rows[-3:]

    lines = ["**▲ 米国モメンタム上位 Top5（スコア順）**"]
    for score, p1, p5, rs20, vr, name, sym in top5:
        hot = " 🔥出来高急増" if vr >= 1.4 else ""
        lines.append(
            f"• {name} (`{sym}`): スコア `{score:+.2f}` ｜ 1D **{p1:+.2f}%** / 5D {p5:+.1f}% / 20日RS {rs20:+.1f}% / 出来高 {vr:.2f}倍{hot}"
        )

    lines.append("\n**▼ 米国モメンタム下位 Bottom3**")
    for score, p1, p5, rs20, vr, name, sym in bottom3:
        hot = " ⚠️出来高急増" if vr >= 1.4 else ""
        lines.append(
            f"• {name} (`{sym}`): スコア `{score:+.2f}` ｜ 1D **{p1:+.2f}%** / 5D {p5:+.1f}% / 20日RS {rs20:+.1f}% / 出来高 {vr:.2f}倍{hot}"
        )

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


def extract_sentiment(raw_text: str) -> tuple[str, int | None]:
    """末尾の ===SENTIMENT=== タグから -100〜+100 の心理スコアを抽出して本文を返す"""
    if "===SENTIMENT===" not in raw_text:
        return raw_text.strip(), None
    body, sent_part = raw_text.rsplit("===SENTIMENT===", 1)
    m = re.search(r"[+-]?\d+", sent_part)
    if not m:
        return body.strip(), None
    score = max(-100, min(100, int(m.group(0))))
    return body.strip(), score


def format_sentiment_summary(current_score: int | None, history: list) -> str:
    """AIニュースセンチメントスコアと過去5回平均との差分を整形する"""
    if current_score is None:
        return "• **AIニュース心理スコア**: 算出なし"
    past_scores = [
        h["sentiment_score"]
        for h in history
        if isinstance(h.get("sentiment_score"), (int, float))
    ]
    label = (
        "強気・FOMO過熱警戒"
        if current_score >= 50
        else ("やや強気" if current_score >= 15 else ("総悲観・逆張り圏" if current_score <= -50 else ("やや弱気" if current_score <= -15 else "中立")))
    )
    if past_scores:
        ma5 = sum(past_scores[-5:]) / len(past_scores[-5:])
        diff = current_score - ma5
        return f"• **AIニュース心理スコア**: `{current_score:+d}`（{label} ｜ 直近平均 `{ma5:+.1f}` / 乖離 `{diff:+.1f}`）"
    return f"• **AIニュース心理スコア**: `{current_score:+d}`（{label} ｜ 初回計測）"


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
    jp_xray_text: str,
    sentiment_block: str,
    jp_sector_text: str,
    us_sector_text: str,
    daily_summary: str,
) -> tuple[dict, str]:
    """大局シナリオを日米の内部構造・市場の幅・中期位置を踏まえて更新する"""
    current_macro = load_json_data(MACRO_FILE, {})
    prev_version = current_macro.get("version", 0)
    prev_text = current_macro.get("scenario_text", "")
    prev_updated = current_macro.get("updated_at", "なし")

    if not prev_text:
        prompt_init = f"""
あなたはグローバルマクロ＆日本株のチーフストラテジストです。
以下の「主要指標（中期位置つき）」「日本株内部レントゲン（健全度・ドル建て225・NT倍率・17業種ブレッドス・過熱サイン）」「日米セクターモメンタム」「定量センチメント」「本日の市況分析」をもとに、**「大局シナリオ（ベースケース Ver.1）」**を構築してください。

【出力フォーマット】
**■ 現在の地合いレジーム＆推奨トレードスタイル**
- レジーム名：（日本株の内部構造・健全度も踏まえて定義）
- 推奨スタイル・建玉方針：（外需/内需の軸、FOMO警戒か押し目買いか、建玉上限など）

**■ メインシナリオ（想定確率：〇〇%｜期間：1〜3ヶ月）**
- （中期トレンド・海外勢目線（ドル建て225）・日米セクター循環を踏まえた本命見立て）

**■ サブシナリオ／リスクケース（想定確率：〇〇%）**
- （メインが崩れる場合に想定すべき別ルート）

**■ シナリオ転換トリガー（監視ライン）**
- （VIX・ドル円・米10年債・日本株健全度スコア・ブレッドスなどの書き換え基準）

【厳守ルール】
・根拠のない極端なニュースや未確認の噂は採用しない。
・全体で950文字以内に収める。

=== 最新指標 ===
{market_data_text}

=== 日本株内部レントゲン ===
{jp_xray_text}

=== 定量センチメント ===
{sentiment_block}

=== 日本株セクターモメンタム ===
{jp_sector_text}

=== 米国セクターモメンタム ===
{us_sector_text}

=== 本日の市況分析 ===
{daily_summary}
"""
        new_scenario_text = generate_with_retry(client, prompt_init, model_candidates)
        diff_note = "🆕 **日本株内部レントゲン・中期データを統合した大局シナリオ（Ver.1）を構築しました。**"
        new_macro = {
            "version": 1,
            "updated_at": now_str,
            "scenario_text": new_scenario_text,
        }
        save_json_dict(MACRO_FILE, new_macro)
        return new_macro, diff_note

    prompt_update = f"""
あなたはグローバルマクロ＆日本株のチーフストラテジストです。
現在保持している「大局シナリオ（Ver.{prev_version} / 最終更新: {prev_updated}）」に対し、今回の「{session_label}」の全定量データ（日本株内部レントゲン・17業種ブレッドス・ドル建て日経・日米セクター・定量センチメント）と市況分析を突き合わせて、**大局シナリオを最新状態へアップデート**してください。

【出力フォーマット（必ず区切り文字 `===DIFF===` で2つに分けること）】
（前半：アップデート後の最新大局シナリオ全文）
**■ 現在の地合いレジーム＆推奨トレードスタイル**
- レジーム名：
- 推奨スタイル・建玉方針：

**■ メインシナリオ（想定確率：〇〇%｜期間：1〜3ヶ月）**
- （日本株の内部健全度・中期トレンド位置・最新状況を反映した本命見立て）

**■ サブシナリオ／リスクケース（想定確率：〇〇%）**
- （最新状況を反映したリスクケース）

**■ シナリオ転換トリガー（監視ライン）**
- （継続または修正した監視ライン）

===DIFF===
（後半：前回 Ver.{prev_version} からの変更点・確率修正の理由、および日本株の内部健全度・市場の幅から見た現在地の評価を300文字以内で簡潔に）

【厳守ルール】
・1日の小さなノイズで大局をコロコロ変えすぎないこと（中期位置と日本株内部の構造変化を重視する）。
・全体で1250文字以内に収める。

=== 前回の大局シナリオ（Ver.{prev_version}） ===
{prev_text}

=== 今回の主要指標 ===
{market_data_text}

=== 日本株内部レントゲン ===
{jp_xray_text}

=== 定量センチメント ===
{sentiment_block}

=== 日本株セクターモメンタム ===
{jp_sector_text}

=== 米国セクターモメンタム ===
{us_sector_text}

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
        diff_note = "（最新の市場・日本株内部データを反映してシナリオを更新しました）"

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
    jp_xray_text: str,
    jp_sector_text: str,
    sentiment_quant_text: str,
    us_sector_text: str,
    news_text: str,
    history: list,
    webhook_url: str,
) -> None:
    """朝（寄り前）モード"""
    color_blue = 0x3498DB
    color_purple = 0x9B59B6

    playbooks = load_json_data(PLAYBOOKS_FILE, [])
    recent_rules = "\n".join(
        [f"- [{p['timestamp']}] {p['rule']}" for p in playbooks[-10:]]
    )

    prompt_step1 = f"""
あなたは客観的なマーケットアナリスト兼トレード戦略参謀です。
以下の「主要指標（中期位置つき）」「日本株内部レントゲン（健全度・ドル建て225・NT倍率・17業種ブレッドス・FOMO過熱検知）」「日米セクターモメンタム」「米国センチメント」「最新ニュース」「過去プレイブック」をもとに、米国株だけに依存せず**日本独自の資金循環も含めて**戦略を整理し、末尾に市場心理スコアを採点してください。

【出力フォーマット（必ず末尾に `===SENTIMENT===` をつけて整数1つを書くこと）】
**■ 1. 本日の重要材料トップ5（値動きの主因・国策スクープ含む）**
- （材料の事実と、影響するセクター・業界を簡潔に）

**■ 2. 相場の内部構造＆センチメント診断（恐怖とFOMOの両面）**
- （ドル建て225、NT倍率、17業種ブレッドス、過熱/売りぶつけサイン、VIXピークアウト度から「本物の上昇か・ハリボテか・過熱か」を診断）

**■ 3. 日米セクター資金循環・今日の狙い目軸**
- 米国からの波及テーマ vs 日本独自で強い内需・国策セクター（東証17業種・グロース250）の対比
- 本日注目すべきセクターと避けるべきセクター

**■ 4. 過去プレイブック照合（本日の事前アラート）**
- （蓄積ルールと一致する条件があれば事前行動指示として記載。なければ本日の立ち回り要点）

===SENTIMENT===
（本日のニュースと日米データ全体から見た市場心理を -100（総悲観）〜 0（中立）〜 +100（総楽観・FOMO過熱）の整数1つだけで出力。例: -15）

【厳守ルール】
・推測や煽り表現、未確認の極端な噂は採用しない。
・本文は1300文字以内に収める。

--- 過去の行動プレイブック ---
{recent_rules if recent_rules else "（まだ蓄積ルールなし）"}

--- 主要マーケット指標 ---
{market_data_text}

--- 日本株内部レントゲン ---
{jp_xray_text}

--- 米国センチメント定量指標 ---
{sentiment_quant_text}

--- 日本株セクターモメンタム ---
{jp_sector_text}

--- 米国セクターモメンタム ---
{us_sector_text}

--- ヘッドライン一覧 ---
{news_text}
"""
    raw_step1 = generate_with_retry(client, prompt_step1, model_candidates)
    zero_base_summary, sentiment_score = extract_sentiment(raw_step1)
    news_sent_line = format_sentiment_summary(sentiment_score, history)
    sentiment_block = f"{sentiment_quant_text}\n{news_sent_line}"

    macro_data, macro_diff = update_macro_scenario(
        client=client,
        model_candidates=model_candidates,
        now_str=now_str,
        session_label="朝・寄り前",
        market_data_text=market_data_text,
        jp_xray_text=jp_xray_text,
        sentiment_block=sentiment_block,
        jp_sector_text=jp_sector_text,
        us_sector_text=us_sector_text,
        daily_summary=zero_base_summary,
    )

    history.append(
        {
            "timestamp": now_str,
            "session": "morning",
            "sentiment_score": sentiment_score,
            "market_data": market_data_text,
            "jp_xray": jp_xray_text,
            "sector_flow": f"{jp_sector_text}\n\n{us_sector_text}",
            "summary": zero_base_summary,
        }
    )
    save_json_list(HISTORY_FILE, history, keep=20)

    # カード1：主要指標＋日本株内部レントゲン＋センチメント
    send_discord_embed(
        webhook_url,
        f"🌅 朝の市場スナップショット＆日本株レントゲン｜{now_str}",
        f"**【主要指標（中期位置つき）】**\n{market_data_text}\n\n**【日本株・内部構造レントゲン】**\n{jp_xray_text}\n\n**【センチメント定量スコア】**\n{sentiment_block}",
        color_blue,
    )
    # カード2：日米セクターモメンタム対比
    send_discord_embed(
        webhook_url,
        f"📊 日米セクター・モメンタム対比｜{now_str}",
        f"{jp_sector_text}\n\n━━━━━━━━━━━━━━━━━━\n{us_sector_text}",
        color_blue,
    )
    # カード3：寄り前AI市況分析＆事前アラート
    send_discord_embed(
        webhook_url,
        f"🧠 寄り前AI市況分析＆事前アラート｜{now_str}",
        zero_base_summary,
        color_blue,
    )
    # カード4：大局シナリオ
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
    jp_xray_text: str,
    jp_sector_text: str,
    sentiment_quant_text: str,
    us_sector_text: str,
    news_text: str,
    history: list,
    webhook_url: str,
) -> None:
    """夕方（引け後）モード：日本株内部確定値＋5軸事後検証＋シナリオ修正＋指標仮説"""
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

    prompt_review = f"""
あなたはプロップファームのリスク管理官兼トレードコーチです。
本日の大引け確定データ（「主要指標」「日本株内部レントゲン：健全度・ドル建て225・NT倍率・17業種ブレッドス・FOMO売りぶつけサイン」「日本株セクターモメンタム」「場中ニュース」「今朝の記録」）を突き合わせ、後知恵バイアスを排した**5軸の事後検証（Post-Mortem）**を行ってください。

【出力フォーマット（必ず末尾に `===RULE===` と `===SENTIMENT===` を順番通りにつけること）】
**■ 1. 本日の値動きの主因・内部構造の変化と事前予想とのギャップ**
- （前場・後場の変化の理由、市場の幅やNT倍率・グロース資金の動き、朝の想定との差異）

**■ 2. 最適だった立ち回り（エントリー・ホールド・エグジット・見送り）**
- （事前のリスク管理を前提とした上で、最も期待値が高かった行動と時間軸）

**■ 3. 事前予測可能性の判定：【高 ／ 中 ／ 低（突発イベント）】**
- （朝または前場前半の指標・ブレッドス・過熱サインから事前に察知できた兆候は何だったか）

**■ 4. シナリオ崩壊の分水嶺（ザラ場撤退スイッチ）＆資金の逃げ先**
- （予想と逆行した際の撤退トリガー／日本株17業種の中で実際に資金が逃げていた・強かったセクター）

**■ 5. パターンの再現性評価：【高 ／ 中 ／ 低】**
- （今後も同じ条件が揃えば機能する構造的な歪みか、今回限りの特殊事情か）

===RULE===
（再現性が「高」または「中」の場合のみ、翌朝以降の事前アラートとして使える行動ルールを「【条件】〜のときは、【行動】〜せよ」の形式で120文字以内に1行で書く。再現性「低」なら「NONE」とだけ書く）

===SENTIMENT===
（大引け後の日本株全体の心理状態を -100（総悲観）〜 0（中立）〜 +100（総楽観・FOMO過熱）の整数1つだけで出力。例: 20）

【厳守ルール】
・未確認の極端な噂や釣り見出しは採用しない。
・本文は1300文字以内に収める。

--- 大引け後の主要指標 ---
{market_data_text}

--- 大引け確定：日本株内部レントゲン ---
{jp_xray_text}

--- 大引け確定：日本株セクターモメンタム ---
{jp_sector_text}

--- 米国センチメント定量指標 ---
{sentiment_quant_text}

--- 本日朝のログ ---
{morning_context}

--- 直近ニュース一覧（場中解説含む） ---
{news_text}
"""
    raw_review = generate_with_retry(client, prompt_review, model_candidates)
    review_without_sent, sentiment_score = extract_sentiment(raw_review)
    if "===RULE===" in review_without_sent:
        parts = review_without_sent.split("===RULE===", 1)
        evening_review = parts[0].strip()
        extracted_rule = parts[1].strip()
    else:
        evening_review = review_without_sent.strip()
        extracted_rule = "NONE"

    news_sent_line = format_sentiment_summary(sentiment_score, history)
    sentiment_block = f"{sentiment_quant_text}\n{news_sent_line}"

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

    macro_data, macro_diff = update_macro_scenario(
        client=client,
        model_candidates=model_candidates,
        now_str=now_str,
        session_label="夕方・大引け後",
        market_data_text=market_data_text,
        jp_xray_text=jp_xray_text,
        sentiment_block=sentiment_block,
        jp_sector_text=jp_sector_text,
        us_sector_text=us_sector_text,
        daily_summary=evening_review,
    )

    past_hypotheses = load_json_data(HYPOTHESES_FILE, [])
    past_hyp_titles = "\n".join(
        [f"- {h['timestamp']}: {h['hypotheses'][:120]}..." for h in past_hypotheses[-5:]]
    )

    prompt_hypothesis = f"""
あなたはクオンツリサーチャーです。
現在の大局シナリオ（地合いレジーム）、大引け確定の「日本株内部レントゲン（健全度・ドル建て225・NT倍率・17業種ブレッドス・FOMO売りぶつけサイン）」「日本株セクターモメンタム」「5軸事後検証」を踏まえ、**「目に見えないモメンタムやセンチメント（恐怖・強欲・資金循環）を可視化し、Pythonで検証できるオリジナル指標とトレード仮説」を2つ**提案してください。

【狙うべきエッジの方向性】
・米国株頼みではなく、日本株内部の歪み（ブレッドスとのダイバージェンス、ドル建てvs円建て乖離、グロース資金循環、高値圏の上ヒゲ出来高など）も活用すること。
・VIX20割れのような遅行サインではなく、**転換点やFOMO過熱の1歩手前**を捉える指標。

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

=== 日本株内部レントゲン＆心理スコア ===
{jp_xray_text}
{sentiment_block}

=== 日本株セクターモメンタム ===
{jp_sector_text}

=== 本日の事後検証分析 ===
{evening_review}
"""
    new_hypotheses = generate_with_retry(client, prompt_hypothesis, model_candidates)

    history.append(
        {
            "timestamp": now_str,
            "session": "evening",
            "sentiment_score": sentiment_score,
            "market_data": market_data_text,
            "jp_xray": jp_xray_text,
            "sector_flow": jp_sector_text,
            "summary": evening_review,
        }
    )
    save_json_list(HISTORY_FILE, history, keep=20)

    past_hypotheses.append(
        {
            "timestamp": now_str,
            "macro_version": macro_data["version"],
            "sentiment_score": sentiment_score,
            "market_data": market_data_text,
            "hypotheses": new_hypotheses,
        }
    )
    save_json_list(HYPOTHESES_FILE, past_hypotheses, keep=50)

    # カード1：日本株大引け内部レントゲン＋日本株セクターランキング
    send_discord_embed(
        webhook_url,
        f"🩻 大引け確定・日本株内部レントゲン＆セクター｜{now_str}",
        f"**【日本株・内部構造レントゲン】**\n{jp_xray_text}\n\n**【センチメント定量スコア】**\n{sentiment_block}\n\n━━━━━━━━━━━━━━━━━━\n{jp_sector_text}",
        color_orange,
    )
    # カード2：5軸事後検証＋プレイブック学習結果
    send_discord_embed(
        webhook_url,
        f"🌆 引け後5軸事後検証（Post-Mortem）｜{now_str}",
        f"{evening_review}\n\n━━━━━━━━━━━━━━━━━━\n{rule_saved_msg}",
        color_orange,
    )
    # カード3：大局シナリオ更新
    send_discord_embed(
        webhook_url,
        f"🧭 大局シナリオ更新（Ver.{macro_data['version']}）｜{now_str}",
        f"**【本日の動きを受けた修正ポイント】**\n{macro_diff}\n\n━━━━━━━━━━━━━━━━━━\n{macro_data['scenario_text']}",
        color_purple,
    )
    # カード4：オリジナル指標仮説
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

    market_data_text, sentiment_quant_text, n225_hist, usdjpy_hist = fetch_market_data()
    jp_xray_text, jp_sector_text = fetch_jp_internal_xray(n225_hist, usdjpy_hist)
    us_sector_text = fetch_us_sector_flow()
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
                jp_xray_text,
                jp_sector_text,
                sentiment_quant_text,
                us_sector_text,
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
                jp_xray_text,
                jp_sector_text,
                sentiment_quant_text,
                us_sector_text,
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
            f"**【日本株内部レントゲン】**\n{jp_xray_text}\n\n"
            f"エラー詳細: `{str(e)[:200]}`",
            0xE74C3C,
        )
        raise


if __name__ == "__main__":
    main()
