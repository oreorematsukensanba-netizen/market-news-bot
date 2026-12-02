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

# ① 主要マーケット指標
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
    ("小型株(IWM)", "IWM"),
]

# ③ 東証TOPIX-17 全17業種ETF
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

JP_EXTRA_ETFS = [
    ("日経半導体", "200A.T"),
    ("東証グロース250", "2516.T"),
]

# ④ ニュース収集（網羅＋国策＋局所テーマ爆発）
TOPIC_RSS_FEEDS = [
    (
        "ビジネス総合",
        "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=ja&gl=JP&ceid=JP:ja",
        15,
    ),
]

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
    (
        "局所テーマ・お祭り初動",
        "(ストップ高 OR 急騰 OR 関連株 OR 物色) (自動運転 OR サイバーセキュリティ OR 防衛 OR 宇宙 OR ロボット OR AIエージェント OR 量子 OR 核融合 OR ドローン) when:1d",
        "ja",
        "JP",
        "JP:ja",
        12,
    ),
    (
        "材料株・資本提携",
        "(ストップ高 OR 値上がり率 OR 売買代金急増 OR 資本業務提携 OR TOB OR 受注 OR 実証実験) 株 when:1d",
        "ja",
        "JP",
        "JP:ja",
        10,
    ),
    ("半導体・AI電力", "半導体 OR AIインフラ OR データセンター OR 電力インフラ when:1d", "ja", "JP", "JP:ja", 10),
    ("為替・金利・マクロ", "ドル円 OR 長期金利 OR 日銀 OR FRB when:1d", "ja", "JP", "JP:ja", 10),
    ("US Market", "US stock market OR S&P 500 OR Nasdaq OR sector rotation when:1d", "en-US", "US", "US:en", 10),
    ("US Tech & Theme", "semiconductor OR AI stocks OR autonomous driving OR cybersecurity OR nuclear OR defense stocks when:1d", "en-US", "US", "US:en", 10),
]

EVENING_EXTRA_QUERIES = [
    ("場中・大引け解説", "日経平均 (前場 OR 後場 OR 大引け OR 失速 OR 切り返し OR 利益確定) when:1d", "ja", "JP", "JP:ja", 12),
    ("個別物色・テーマ爆発", "(東証 OR グロース) (ストップ高 OR 急伸 OR 急落 OR 逆行高 OR テーマ株 OR 人気テーマ) when:1d", "ja", "JP", "JP:ja", 12),
]


def get_available_models(client: genai.Client) -> list[str]:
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
                print(f"[{model_name} Attempt {attempt}/{max_retries}] Error: {e}. Retrying in {wait_sec}s...")
                time.sleep(wait_sec)
    raise last_err


def fetch_all_ohlcv_batch() -> dict[str, pd.DataFrame]:
    """全監視ティッカーの1年分OHLCVを並列一括取得する"""
    symbols = set()
    for _, s, _ in MARKET_TICKERS:
        symbols.add(s)
    for _, s in US_SECTOR_ETFS + JP_SECTOR_ETFS + JP_EXTRA_ETFS:
        symbols.add(s)
    symbols.update(["SPY", "IWM", "1306.T", "1321.T", "2516.T"])

    ticker_list = sorted(symbols)
    data_map: dict[str, pd.DataFrame] = {}

    try:
        raw = yf.download(
            tickers=ticker_list,
            period="1y",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            for sym in ticker_list:
                if sym in lvl0:
                    df_sym = raw[sym].dropna(subset=["Close"])
                    if not df_sym.empty:
                        data_map[sym] = df_sym
    except Exception as e:
        print(f"Batch download error (falling back individually): {e}")

    for sym in [s for s in ticker_list if s not in data_map]:
        try:
            df_sym = yf.Ticker(sym).history(period="1y").dropna(subset=["Close"])
            if not df_sym.empty:
                data_map[sym] = df_sym
        except Exception:
            continue

    print(f"Fetched OHLCV for {len(data_map)}/{len(ticker_list)} tickers.")
    return data_map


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


def _calc_vol_ratio_median(hist: pd.DataFrame) -> float:
    """大口ノイズを排除した20日中央値（median）比の出来高倍率"""
    if "Volume" not in hist.columns:
        return 1.0
    vol_series = hist["Volume"].dropna()
    if len(vol_series) < 2:
        return 1.0
    latest_vol = float(vol_series.iloc[-1])
    past_vols = vol_series.iloc[:-1].tail(20)
    past_nonzero = past_vols[past_vols > 0]
    if past_nonzero.empty:
        return 1.0
    med_vol = float(past_nonzero.median())
    return (latest_vol / med_vol) if med_vol > 0 else 1.0


def _calc_overheat_signal(hist: pd.DataFrame | None, label: str) -> str | None:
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
    vol_ratio = _calc_vol_ratio_median(hist)

    last_row = hist.iloc[-1]
    o_val = float(last_row.get("Open", latest_close))
    h_val = float(last_row.get("High", latest_close))
    l_val = float(last_row.get("Low", latest_close))
    bar_range = h_val - l_val
    upper_wick = ((h_val - max(o_val, latest_close)) / bar_range) if bar_range > 0 else 0.0

    flag = "平常"
    if dev25 >= 3.0 and vol_ratio >= 1.3 and upper_wick >= 0.40:
        flag = "🔥売りぶつけ痕跡(FOMO)"
    elif dev25 >= 5.0:
        flag = "⚠️短期過熱"
    elif dev25 <= -5.0 and vol_ratio >= 1.4:
        flag = "💧投げ売り底打ち圏"
    elif dev25 <= -5.0:
        flag = "❄️売られすぎ圏"

    return f"• {label}: 25MA乖離 `{dev25:+.1f}%` / 出来高 `{vol_ratio:.2f}倍` / 上ヒゲ `{upper_wick*100:.0f}%` → {flag}"


def build_market_data(data_map: dict[str, pd.DataFrame]) -> tuple[str, str]:
    """主要指標（コンパクト中期位置つき）と米国側センチメント定量指標"""
    lines = []
    for name, symbol, unit in MARKET_TICKERS:
        hist = data_map.get(symbol)
        if hist is None or hist.empty:
            lines.append(f"• **{name}**: 取得エラー")
            continue
        closes = hist["Close"].dropna()
        if len(closes) >= 2:
            latest = float(closes.iloc[-1])
            prev = float(closes.iloc[-2])
            pct_1d = ((latest - prev) / prev) * 100
            meta_parts = []
            p1m = _pct_change(closes, 20)
            if p1m is not None:
                meta_parts.append(f"1M {p1m:+.1f}%")
            if len(closes) >= 200:
                ma200 = float(closes.tail(200).mean())
                if ma200 > 0:
                    meta_parts.append(f"200MA {((latest - ma200) / ma200) * 100:+.1f}%")
            high_52w = float(closes.max())
            if high_52w > 0 and symbol not in ("^VIX", "^TNX"):
                meta_parts.append(f"52W高値 {((latest - high_52w) / high_52w) * 100:+.1f}%")
            meta_str = f"（{' / '.join(meta_parts)}）" if meta_parts else ""
            lines.append(f"• **{name}**: `{latest:,.2f}{unit}` (**{pct_1d:+.2f}%**) {meta_str}")
        elif len(closes) == 1:
            lines.append(f"• **{name}**: `{float(closes.iloc[-1]):,.2f}{unit}`")

    sent_lines = []
    vix_df = data_map.get("^VIX")
    if vix_df is not None and len(vix_df["Close"].dropna()) >= 20:
        vix_hist = vix_df["Close"].dropna()
        vix_now = float(vix_hist.iloc[-1])
        vix_20h = float(vix_hist.tail(20).max())
        drop_from_peak = ((vix_now - vix_20h) / vix_20h) * 100 if vix_20h > 0 else 0.0
        vix_5d = _pct_change(vix_hist, 5)
        vix_5d_str = f"{vix_5d:+.1f}%" if vix_5d is not None else "N/A"

        if vix_now >= 20.0 and drop_from_peak <= -10.0:
            vix_stage = "🔥**恐怖ピークアウト初動(20割れ前)**"
        elif vix_now >= 25.0:
            vix_stage = "⚠️パニック拡大中"
        elif vix_now >= 20.0:
            vix_stage = "🟠警戒圏(20超え滞留)"
        elif vix_now < 20.0 and drop_from_peak <= -25.0:
            vix_stage = "💡20割れ・リバ成熟期(利確選別)"
        elif vix_now <= 15.0:
            vix_stage = "😌低ボラ楽観圏(FOMO注意)"
        else:
            vix_stage = "平常圏"

        sent_lines.append(
            f"• **VIXフェーズ**: `{vix_now:.2f}`（20日高値 `{vix_20h:.2f}` から **{drop_from_peak:+.1f}%** / 5日 {vix_5d_str}）→ {vix_stage}"
        )

    iwm_df = data_map.get("IWM")
    spy_df = data_map.get("SPY")
    if iwm_df is not None and spy_df is not None:
        iwm = iwm_df["Close"].dropna()
        spy = spy_df["Close"].dropna()
        iwm_5d, spy_5d = _pct_change(iwm, 5), _pct_change(spy, 5)
        iwm_20d, spy_20d = _pct_change(iwm, 20), _pct_change(spy, 20)
        if None not in (iwm_5d, spy_5d, iwm_20d, spy_20d):
            rs_5d = iwm_5d - spy_5d
            mood = "小型リスク選好" if rs_5d > 0.5 else ("大型防御退避" if rs_5d < -0.5 else "中立")
            sent_lines.append(f"• **米・小型/大型(IWM vs SPY)**: 5日差 `{rs_5d:+.2f}%` / 20日差 `{iwm_20d - spy_20d:+.2f}%` → **{mood}**")

    return "\n".join(lines), ("\n".join(sent_lines) if sent_lines else "• 米国センチメント取得エラー")


def build_jp_internal_xray(data_map: dict[str, pd.DataFrame]) -> tuple[str, str]:
    """日本株内部レントゲン＋日本株セクターTop3/Bottom3"""
    xray_lines = []
    usd_n225_20d = 0.0

    n225_df = data_map.get("^N225")
    fx_df = data_map.get("JPY=X")
    if n225_df is not None and fx_df is not None:
        s_n225 = _normalize_series(n225_df["Close"])
        s_fx = _normalize_series(fx_df["Close"])
        df_usd = pd.concat([s_n225.rename("n225"), s_fx.rename("fx")], axis=1).ffill().dropna()
        usd_n225 = df_usd["n225"] / df_usd["fx"]
        if len(usd_n225) >= 21:
            latest_usd = float(usd_n225.iloc[-1])
            u1d = _pct_change(usd_n225, 1) or 0.0
            usd_n225_20d = _pct_change(usd_n225, 20) or 0.0
            ma200_str = ""
            if len(usd_n225) >= 200:
                ma200 = float(usd_n225.tail(200).mean())
                if ma200 > 0:
                    ma200_str = f" / 200MA {((latest_usd - ma200) / ma200) * 100:+.1f}%"
            xray_lines.append(
                f"• **ドル建て225(海外勢)**: `${latest_usd:,.2f}`（1D `{u1d:+.2f}%` / 20D `{usd_n225_20d:+.1f}%`{ma200_str}）"
            )

    topix_hist = data_map.get("1306.T")
    n225_etf_hist = data_map.get("1321.T")
    growth_hist = data_map.get("2516.T")
    topix_20d = 0.0
    n225_5d = 0.0

    if topix_hist is not None and n225_etf_hist is not None and growth_hist is not None:
        t_close = topix_hist["Close"].dropna()
        n_close = n225_etf_hist["Close"].dropna()
        g_close = growth_hist["Close"].dropna()

        topix_20d = _pct_change(t_close, 20) or 0.0
        n225_5d = _pct_change(n_close, 5) or 0.0
        t_5d = _pct_change(t_close, 5) or 0.0

        nt_5d = n225_5d - t_5d
        nt_label = "値がさ偏重" if nt_5d > 0.6 else ("TOPIX幅広い買い" if nt_5d < -0.6 else "均衡")
        xray_lines.append(f"• **NT倍率(日経vsTOPIX)**: 5日差 `{nt_5d:+.2f}%` → **{nt_label}**")

        gt_5d = (_pct_change(g_close, 5) or 0.0) - t_5d
        g_label = "個人活発/FOMO注意" if gt_5d > 1.2 else ("大型偏重・新興離散" if gt_5d < -1.2 else "中立")
        xray_lines.append(f"• **個人マネー(グロースvsTOPIX)**: 5日差 `{gt_5d:+.2f}%` → **{g_label}**")

    above_5ma = 0
    above_25ma = 0
    valid_sectors = 0
    jp_rows = []
    topix17_syms = {s for _, s in JP_SECTOR_ETFS}

    for name, symbol in JP_SECTOR_ETFS + JP_EXTRA_ETFS:
        hist = data_map.get(symbol)
        if hist is None or len(hist["Close"].dropna()) < 26:
            continue
        closes = hist["Close"].dropna()
        latest = float(closes.iloc[-1])
        if symbol in topix17_syms:
            valid_sectors += 1
            if latest > float(closes.tail(5).mean()):
                above_5ma += 1
            if latest > float(closes.tail(25).mean()):
                above_25ma += 1

        p1 = _pct_change(closes, 1)
        p5 = _pct_change(closes, 5)
        p20 = _pct_change(closes, 20)
        if p1 is None or p5 is None:
            continue
        rs20 = (p20 - topix_20d) if p20 is not None else 0.0
        vol_ratio = _calc_vol_ratio_median(hist)
        vol_weight = min(max(vol_ratio, 0.5), 2.5)
        score = (p1 * 0.4 + p5 * 0.35 + rs20 * 0.25) * vol_weight
        jp_rows.append((score, p1, p5, rs20, vol_ratio, name, symbol))

    if valid_sectors > 0:
        b5_pct = (above_5ma / valid_sectors) * 100
        b25_pct = (above_25ma / valid_sectors) * 100
        div_warn = ""
        if n225_5d > 1.0 and b5_pct < 50:
            div_warn = " ⚠️ハリボテ警戒"
        elif n225_5d < -1.0 and b5_pct >= 60:
            div_warn = " 💡押し目好機"

        xray_lines.append(
            f"• **17業種ブレッドス**: 5MA上 `{above_5ma}/{valid_sectors}({b5_pct:.0f}%)` / 25MA上 `{above_25ma}/{valid_sectors}({b25_pct:.0f}%)`{div_warn}"
        )

        usd_pts = max(0.0, min(30.0, ((usd_n225_20d + 5.0) / 10.0) * 30.0))
        health_score = round((b5_pct / 100.0) * 35.0 + (b25_pct / 100.0) * 35.0 + usd_pts)
        health_label = (
            "強固な本物の上昇"
            if health_score >= 75
            else ("健全・循環物色" if health_score >= 55 else ("選別・警戒ゾーン" if health_score >= 35 else "内部悪化・防御優先"))
        )
        xray_lines.insert(0, f"• **日本株健全度スコア**: **`{health_score}/100`**（{health_label}）")

    overheat_lines = []
    for h_df, lbl in [
        (n225_etf_hist, "日経225"),
        (topix_hist, "TOPIX"),
        (growth_hist, "グロース250"),
    ]:
        sig = _calc_overheat_signal(h_df, lbl)
        if sig:
            overheat_lines.append(sig)
    if overheat_lines:
        xray_lines.extend(overheat_lines)

    if jp_rows:
        jp_rows.sort(key=lambda x: x[0], reverse=True)
        s_lines = ["**🇯🇵 日本セクター強弱（Top3 / Bottom3）**"]
        for score, p1, p5, rs20, vr, name, sym in jp_rows[:3]:
            hot = " 🔥" if vr >= 1.4 else ""
            s_lines.append(f"• ▲{name}(`{sym}`): 1D **{p1:+.1f}%** / 5D {p5:+.1f}% / 20RS {rs20:+.1f}% / 出来高{vr:.1f}倍{hot}")
        for score, p1, p5, rs20, vr, name, sym in jp_rows[-3:]:
            hot = " ⚠️" if vr >= 1.4 else ""
            s_lines.append(f"• ▼{name}(`{sym}`): 1D **{p1:+.1f}%** / 5D {p5:+.1f}% / 20RS {rs20:+.1f}% / 出来高{vr:.1f}倍{hot}")
        jp_sector_text = "\n".join(s_lines)
    else:
        jp_sector_text = "日本株セクター取得エラー"

    return ("\n".join(xray_lines) if xray_lines else "日本株内部取得エラー"), jp_sector_text


def build_us_sector_flow(data_map: dict[str, pd.DataFrame]) -> str:
    """米国セクターTop3/Bottom3（コンパクト表示）"""
    spy_df = data_map.get("SPY")
    spy_20d = (_pct_change(spy_df["Close"].dropna(), 20) if spy_df is not None else 0.0) or 0.0

    rows = []
    for name, symbol in US_SECTOR_ETFS:
        hist = data_map.get(symbol)
        if hist is None or len(hist["Close"].dropna()) < 6:
            continue
        closes = hist["Close"].dropna()
        p1 = _pct_change(closes, 1)
        p5 = _pct_change(closes, 5)
        p20 = _pct_change(closes, 20)
        if p1 is None or p5 is None:
            continue
        rs20 = (p20 - spy_20d) if p20 is not None else 0.0
        vr = _calc_vol_ratio_median(hist)
        score = (p1 * 0.4 + p5 * 0.35 + rs20 * 0.25) * min(max(vr, 0.5), 2.5)
        rows.append((score, p1, p5, rs20, vr, name, symbol))

    if not rows:
        return "米国セクター取得エラー"

    rows.sort(key=lambda x: x[0], reverse=True)
    lines = ["**🇺🇸 米国セクター強弱（Top3 / Bottom3）**"]
    for score, p1, p5, rs20, vr, name, sym in rows[:3]:
        hot = " 🔥" if vr >= 1.4 else ""
        lines.append(f"• ▲{name}(`{sym}`): 1D **{p1:+.1f}%** / 5D {p5:+.1f}% / 20RS {rs20:+.1f}% / 出来高{vr:.1f}倍{hot}")
    for score, p1, p5, rs20, vr, name, sym in rows[-3:]:
        hot = " ⚠️" if vr >= 1.4 else ""
        lines.append(f"• ▼{name}(`{sym}`): 1D **{p1:+.1f}%** / 5D {p5:+.1f}% / 20RS {rs20:+.1f}% / 出来高{vr:.1f}倍{hot}")
    return "\n".join(lines)


def fetch_news(is_evening: bool) -> str:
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
            lines.append(f"[{category}] {title} ({entry.get('published', '')})")
            count += 1
            if count >= limit:
                break

    queries = (EVENING_EXTRA_QUERIES + COMMON_RSS_QUERIES) if is_evening else list(COMMON_RSS_QUERIES)
    for category, query, hl, gl, ceid, limit in queries:
        url = f"https://news.google.com/rss/search?q={quote(query)}&hl={hl}&gl={gl}&ceid={ceid}"
        feed = feedparser.parse(url)
        count = 0
        for entry in feed.entries:
            title = entry.get("title", "").strip()
            if not title or title in seen:
                continue
            seen.add(title)
            lines.append(f"[{category}] {title} ({entry.get('published', '')})")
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
    if "===SENTIMENT===" not in raw_text:
        return raw_text.strip(), None
    body, sent_part = raw_text.rsplit("===SENTIMENT===", 1)
    m = re.search(r"[+-]?\d+", sent_part)
    if not m:
        return body.strip(), None
    return body.strip(), max(-100, min(100, int(m.group(0))))


def format_sentiment_summary(current_score: int | None, history: list) -> str:
    if current_score is None:
        return "• **AI心理スコア**: 算出なし"
    past_scores = [h["sentiment_score"] for h in history if isinstance(h.get("sentiment_score"), (int, float))]
    label = (
        "強気・FOMO警戒"
        if current_score >= 50
        else ("やや強気" if current_score >= 15 else ("総悲観・逆張り圏" if current_score <= -50 else ("やや弱気" if current_score <= -15 else "中立")))
    )
    if past_scores:
        ma5 = sum(past_scores[-5:]) / len(past_scores[-5:])
        return f"• **AI心理スコア**: `{current_score:+d}`（{label} ｜ 直近平均 `{ma5:+.1f}` / 乖離 `{current_score - ma5:+.1f}`）"
    return f"• **AI心理スコア**: `{current_score:+d}`（{label} ｜ 初回計測）"


def send_discord_embed(webhook_url: str, title: str, description: str, color: int) -> None:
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
        payload = {"embeds": [{"title": card_title[:250], "description": chunk, "color": color}]}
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
    current_macro = load_json_data(MACRO_FILE, {})
    prev_version = current_macro.get("version", 0)
    prev_text = current_macro.get("scenario_text", "")
    prev_updated = current_macro.get("updated_at", "なし")

    if not prev_text:
        prompt_init = f"""
あなたはグローバルマクロ＆日本株ストラテジストです。
以下の全データから、個人投資家の判断軸となる**「大局シナリオ（Ver.1）」**を簡潔に構築してください。

【出力フォーマット（全体650文字以内・簡潔に）】
**■ 現レジーム＆建玉方針**：（レジーム名と建玉上限・基本スタイルを2行で）
**■ メインシナリオ（〇〇%｜1〜3ヶ月）**：（3行以内で）
**■ サブ／リスクケース（〇〇%）**：（2行以内で）
**■ 転換トリガー**：（VIX・ドル円・米10年債・健全度など具体数値3つ）

=== 最新データ ===
{market_data_text}
{jp_xray_text}
{sentiment_block}
{jp_sector_text}
{us_sector_text}
=== 本日の整理 ===
{daily_summary}
"""
        new_scenario_text = generate_with_retry(client, prompt_init, model_candidates)
        diff_note = "🆕 初回の大局シナリオ（Ver.1）を構築しました。"
        new_macro = {"version": 1, "updated_at": now_str, "scenario_text": new_scenario_text}
        save_json_dict(MACRO_FILE, new_macro)
        return new_macro, diff_note

    prompt_update = f"""
あなたはグローバルマクロ＆日本株ストラテジストです。
既存の「大局シナリオ（Ver.{prev_version} / {prev_updated}）」を、今回の「{session_label}」の全データと突き合わせてアップデートしてください。1日のノイズでコロコロ変えず、構造変化や確率修正だけを反映します。

【出力フォーマット（必ず `===DIFF===` で2つに分ける・全体850文字以内）】
**■ 現レジーム＆建玉方針**：
**■ メインシナリオ（〇〇%｜1〜3ヶ月）**：
**■ サブ／リスクケース（〇〇%）**：
**■ 転換トリガー**：
===DIFF===
（前回 Ver.{prev_version} からの変更点・確率修正の理由を2行・150文字以内で。変化なしなら「大局前提を維持」と明記）

=== 前回シナリオ（Ver.{prev_version}） ===
{prev_text}
=== 今回データ ===
{market_data_text}
{jp_xray_text}
{sentiment_block}
{jp_sector_text}
{us_sector_text}
=== 本日の整理 ===
{daily_summary}
"""
    raw_res = generate_with_retry(client, prompt_update, model_candidates)
    if "===DIFF===" in raw_res:
        parts = raw_res.split("===DIFF===", 1)
        new_scenario_text, diff_note = parts[0].strip(), parts[1].strip()
    else:
        new_scenario_text, diff_note = raw_res.strip(), "最新データでシナリオを更新しました。"

    new_macro = {"version": prev_version + 1, "updated_at": now_str, "scenario_text": new_scenario_text}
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
    """朝モード（2カード凝縮版）：事実 → 群衆の偏りと歪み（デイ／スイング分離）＋大局"""
    color_blue = 0x3498DB

    playbooks = load_json_data(PLAYBOOKS_FILE, [])
    recent_rules = "\n".join([f"- [{p['timestamp']}] {p['rule']}" for p in playbooks[-10:]])

    prompt_step1 = f"""
あなたはプロップトレーダーの戦略参謀です。
「明日は〇〇セクターが上がる」といったありきたりな予想（寄り付きギャップアップでエッジが消える予想）は避け、**①昨晩の事実**を正確に押さえた上で、**②今日、群衆の注文がどこに偏り、どこに期待値の高い『歪み』が発生するか**を「デイトレ視点」と「スイング視点」に分けて鋭く整理してください。

【出力フォーマット（必ず末尾に `===SENTIMENT===` をつけて整数1つを書くこと・本文1050文字以内）】
**■ 1. 昨晩〜今朝の「事実」トップ4（値動きの主因・国策・局所テーマ初動）**
- （事実のみ簡潔に。自動運転・サイバー・防衛など局所テーマの急騰材料があれば必ず含める）

**■ 2. デイトレ視点：今日9時の「群衆の偏り」と歪み**
- **寄り天・飛びつき警戒**：群衆がニュースに反応して成行買いが偏りそうな場所
- **寄り底・連れ安チャンス**：感情的な売りで理不尽に安く寄りつきそうな場所、または大口が1日で買いきれないサプライズ

**■ 3. スイング視点：数日単位の「構造的歪み」と資金の軸**
- 日本株内部（健全度・17業種ブレッドス・ドル建て225）から見た資金シフト先と、業績無傷で売られすぎている歪みゾーン

**■ 4. 過去プレイブック照合（事前アラート）**
- （過去ルールと合致する警戒条件があれば1〜2行で。なければ「合致なし」）

===SENTIMENT===
（本日の市場心理を -100（総悲観）〜 0（中立）〜 +100（総楽観・FOMO過熱）の整数1つだけで出力）

【厳守ルール】
・未確認の極端な噂や釣り見出しは採用しない。一般論や優等生的な逃げコメント禁止。

--- 過去プレイブック ---
{recent_rules if recent_rules else "なし"}
--- 主要指標 ---
{market_data_text}
--- 日本株内部レントゲン ---
{jp_xray_text}
--- 米国センチメント ---
{sentiment_quant_text}
--- 日米セクター強弱 ---
{jp_sector_text}
{us_sector_text}
--- ヘッドライン ---
{news_text}
"""
    raw_step1 = generate_with_retry(client, prompt_step1, model_candidates)
    morning_analysis, sentiment_score = extract_sentiment(raw_step1)
    news_sent_line = format_sentiment_summary(sentiment_score, history)
    sentiment_block = f"{sentiment_quant_text}\n{news_sent_line}"

    macro_data, macro_diff = update_macro_scenario(
        client, model_candidates, now_str, "朝・寄り前",
        market_data_text, jp_xray_text, sentiment_block, jp_sector_text, us_sector_text, morning_analysis
    )

    history.append({
        "timestamp": now_str,
        "session": "morning",
        "sentiment_score": sentiment_score,
        "market_data": market_data_text,
        "jp_xray": jp_xray_text,
        "summary": morning_analysis,
    })
    save_json_list(HISTORY_FILE, history, keep=20)

    # カード1：純粋な定量ファクト（30秒で把握）
    send_discord_embed(
        webhook_url,
        f"🌅 朝の事実スナップショット｜{now_str}",
        f"**【主要指標】**\n{market_data_text}\n\n"
        f"**【日本株レントゲン＆過熱検知】**\n{jp_xray_text}\n\n"
        f"**【センチメント】**\n{sentiment_block}\n\n"
        f"{jp_sector_text}\n\n{us_sector_text}",
        color_blue,
    )
    # カード2：事実整理 × 群衆の偏りと歪み（デイ／スイング）＋大局シナリオ
    send_discord_embed(
        webhook_url,
        f"🎯 群衆の偏り・歪みマップ＆大局（Ver.{macro_data['version']}）｜{now_str}",
        f"{morning_analysis}\n\n━━━━━━━━━━━━━━━━━━\n"
        f"**🧭 大局シナリオ更新（Ver.{macro_data['version']}）**\n"
        f"*修正点*: {macro_diff}\n\n{macro_data['scenario_text']}",
        color_blue,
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
    """夕方モード（2カード凝縮版）：確定レントゲン＋5軸事後検証 → 大局更新＆オリジナル指標仮説"""
    color_orange = 0xE67E22
    color_purple = 0x9B59B6

    morning_logs = [h for h in history if h.get("session") == "morning"]
    latest_morning = morning_logs[-1] if morning_logs else None
    morning_context = (
        f"--- 本日朝の記録 ({latest_morning['timestamp']}) ---\n{latest_morning['summary']}"
        if latest_morning
        else "（本日朝のログなし）"
    )

    prompt_review = f"""
あなたはプロップファームのリスク管理官兼トレードコーチです。
本日の大引け確定データ・場中ニュース・今朝の歪みマップを突き合わせ、後知恵バイアスを排した**5軸の事後検証（Post-Mortem）**を行ってください。

【出力フォーマット（必ず末尾に `===RULE===` と `===SENTIMENT===` を順番通りにつけること・本文1100文字以内）】
**■ 1. 本日の値動きの事実と、朝の想定（群衆の偏り）とのギャップ**
- （前場・後場の変化、寄り天／寄り底がどこで起きたか）

**■ 2. 最適だった立ち回り（デイトレ視点 ／ スイング視点）**
- （事前リスク管理を前提に、デイ・スイングそれぞれで最も期待値が高かった行動）

**■ 3. 事前予測可能性：【高 ／ 中 ／ 低（突発）】**
- （朝または前場前半のどのサインで事前に察知できたか）

**■ 4. 撤退スイッチ（分水嶺）＆🔥資金の逃げ先・局所テーマ爆発**
- （想定崩壊の撤退トリガー／逆行高したセクターや中小型テーマ株）

**■ 5. パターンの再現性：【高 ／ 中 ／ 低】**
- （構造的な歪みか、今回限りの特殊事情か）

===RULE===
（再現性が「高」または「中」の場合のみ、翌朝以降の事前アラート用ルールを「【条件】〜のときは、【行動】〜せよ」の形式で120文字以内1行で書く。再現性「低」なら「NONE」）

===SENTIMENT===
（大引け後の日本株心理を -100〜+100 の整数1つだけで出力）

--- 大引け確定データ ---
{market_data_text}
{jp_xray_text}
{jp_sector_text}
--- 本日朝のログ ---
{morning_context}
--- 場中・引け後ニュース ---
{news_text}
"""
    raw_review = generate_with_retry(client, prompt_review, model_candidates)
    review_without_sent, sentiment_score = extract_sentiment(raw_review)
    if "===RULE===" in review_without_sent:
        parts = review_without_sent.split("===RULE===", 1)
        evening_review, extracted_rule = parts[0].strip(), parts[1].strip()
    else:
        evening_review, extracted_rule = review_without_sent.strip(), "NONE"

    news_sent_line = format_sentiment_summary(sentiment_score, history)
    sentiment_block = f"{sentiment_quant_text}\n{news_sent_line}"

    playbooks = load_json_data(PLAYBOOKS_FILE, [])
    rule_saved_msg = "（今回は再現性「低」のため新規ルール追加なし）"
    if extracted_rule and extracted_rule != "NONE" and len(extracted_rule) > 10:
        playbooks.append({"timestamp": now_str, "rule": extracted_rule})
        save_json_list(PLAYBOOKS_FILE, playbooks, keep=40)
        rule_saved_msg = f"📌 **新規プレイブック登録**:\n> {extracted_rule}"

    macro_data, macro_diff = update_macro_scenario(
        client, model_candidates, now_str, "夕方・大引け後",
        market_data_text, jp_xray_text, sentiment_block, jp_sector_text, us_sector_text, evening_review
    )

    past_hypotheses = load_json_data(HYPOTHESES_FILE, [])
    past_hyp_titles = "\n".join([f"- {h['timestamp']}: {h['hypotheses'][:100]}..." for h in past_hypotheses[-5:]])

    prompt_hypothesis = f"""
あなたはクオンツリサーチャーです。
現在の大局レジームと本日の5軸事後検証を踏まえ、**「目に見えないモメンタム・センチメント・群衆の歪みを可視化し、Pythonで検証できるオリジナル指標仮説」を2つ**提案してください（デイトレ用・スイング用どちらか明記）。

【出力フォーマット（各180文字以内・簡潔に）】
**💡 仮説1：【指標名】（デイ／スイング）**
- **狙う歪み**：
- **Python計算式イメージ**：
- **エントリー＆撤退**：

**💡 仮説2：【指標名】（デイ／スイング）**
- **狙う歪み**：
- **Python計算式イメージ**：
- **エントリー＆撤退**：

【過去履歴（重複回避）】
{past_hyp_titles if past_hyp_titles else "なし"}
=== 現大局シナリオ ===
{macro_data['scenario_text']}
=== 本日の確定レントゲン＆事後検証 ===
{jp_xray_text}
{evening_review}
"""
    new_hypotheses = generate_with_retry(client, prompt_hypothesis, model_candidates)

    history.append({
        "timestamp": now_str,
        "session": "evening",
        "sentiment_score": sentiment_score,
        "market_data": market_data_text,
        "jp_xray": jp_xray_text,
        "summary": evening_review,
    })
    save_json_list(HISTORY_FILE, history, keep=20)

    past_hypotheses.append({
        "timestamp": now_str,
        "macro_version": macro_data["version"],
        "sentiment_score": sentiment_score,
        "hypotheses": new_hypotheses,
    })
    save_json_list(HYPOTHESES_FILE, past_hypotheses, keep=50)

    # カード1：確定レントゲン＋5軸事後検証＋プレイブック学習
    send_discord_embed(
        webhook_url,
        f"🌆 引け後5軸事後検証（Post-Mortem）｜{now_str}",
        f"**【大引け確定レントゲン】**\n{jp_xray_text}\n{news_sent_line}\n\n{jp_sector_text}\n\n"
        f"━━━━━━━━━━━━━━━━━━\n{evening_review}\n\n{rule_saved_msg}",
        color_orange,
    )
    # カード2：大局シナリオ更新＋オリジナル指標仮説
    send_discord_embed(
        webhook_url,
        f"🧭 大局更新（Ver.{macro_data['version']}）＆🧪 指標仮説｜{now_str}",
        f"**【本日の修正点】** {macro_diff}\n\n{macro_data['scenario_text']}\n\n"
        f"━━━━━━━━━━━━━━━━━━\n{new_hypotheses}\n\n"
        f"*※ログ・シナリオ・ルール・仮説を自動更新しました*",
        color_purple,
    )


def main() -> None:
    api_key = os.environ["GEMINI_API_KEY"]
    webhook_url = os.environ["DISCORD_WEBHOOK_URL"]
    client = genai.Client(api_key=api_key)

    now_jst = datetime.now(JST)
    now_str = now_jst.strftime("%Y-%m-%d %H:%M JST")
    is_evening = now_jst.hour >= 14

    data_map = fetch_all_ohlcv_batch()
    market_data_text, sentiment_quant_text = build_market_data(data_map)
    jp_xray_text, jp_sector_text = build_jp_internal_xray(data_map)
    us_sector_text = build_us_sector_flow(data_map)
    news_text = fetch_news(is_evening=is_evening)

    if not news_text:
        send_discord_embed(webhook_url, f"⚠️ 取得エラー｜{now_str}", "ニュースを取得できませんでした。", 0xE74C3C)
        return

    model_candidates = get_available_models(client)
    history = load_json_data(HISTORY_FILE, [])

    try:
        if is_evening:
            run_evening_flow(
                client, model_candidates, now_str,
                market_data_text, jp_xray_text, jp_sector_text,
                sentiment_quant_text, us_sector_text, news_text, history, webhook_url,
            )
        else:
            run_morning_flow(
                client, model_candidates, now_str,
                market_data_text, jp_xray_text, jp_sector_text,
                sentiment_quant_text, us_sector_text, news_text, history, webhook_url,
            )
    except Exception as e:
        send_discord_embed(
            webhook_url,
            f"⚠️ AI要約スキップ・数値速報｜{now_str}",
            f"Google側混雑のためAI分析をスキップしました。\n\n"
            f"**【主要指標】**\n{market_data_text}\n\n**【日本株レントゲン】**\n{jp_xray_text}\n\n"
            f"エラー詳細: `{str(e)[:200]}`",
            0xE74C3C,
        )
        raise


if __name__ == "__main__":
    main()
