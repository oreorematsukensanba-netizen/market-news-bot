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
DRY_RUN = os.environ.get("DRY_RUN", "0").strip().lower() in ("1", "true", "yes")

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

# ④ ニュース収集（網羅＋国策＋局所テーマ＋重要イベント／需給）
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
        "重要イベント・需給",
        "(FOMC OR CPI OR 雇用統計 OR メジャーSQ OR SQ OR 国債入札 OR 決算 OR 提出期限 OR 10-Q) (株 OR 市場 OR 日経) when:1d",
        "ja",
        "JP",
        "JP:ja",
        10,
    ),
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
        "材料株・レーティング",
        "(ストップ高 OR 値上がり率 OR 売買代金急増 OR 資本業務提携 OR TOB OR 受注 OR 実証実験 OR 格上げ OR 格下げ OR 投資判断 OR 目標株価) 株 when:1d",
        "ja",
        "JP",
        "JP:ja",
        12,
    ),
    ("半導体・AI電力", "半導体 OR AIインフラ OR データセンター OR 電力インフラ when:1d", "ja", "JP", "JP:ja", 10),
    ("為替・金利・マクロ", "ドル円 OR 長期金利 OR 日銀 OR FRB when:1d", "ja", "JP", "JP:ja", 10),
    ("US Market & Macro", "US stock market OR FOMC OR CPI OR Treasury auction OR Nasdaq when:1d", "en-US", "US", "US:en", 10),
    ("US Tech & Theme", "semiconductor OR Nvidia OR OpenAI OR AI stocks OR autonomous driving OR cybersecurity OR nuclear OR defense stocks when:1d", "en-US", "US", "US:en", 10),
]

EVENING_EXTRA_QUERIES = [
    ("場中・大引け解説", "日経平均 (前場 OR 後場 OR 大引け OR 失速 OR 切り返し OR 利益確定 OR 踏み上げ OR 先物) when:1d", "ja", "JP", "JP:ja", 12),
    ("個別物色・テーマ爆発", "(東証 OR グロース) (ストップ高 OR 急伸 OR 急落 OR 逆行高 OR テーマ株 OR 人気テーマ) when:1d", "ja", "JP", "JP:ja", 12),
]


def get_available_models(client: genai.Client) -> list[str]:
    """非liteの最新Flashを最優先し、flash-liteはフォールバック下位に配置"""
    fallback = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]
    found: list[str] = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            actions = m.supported_actions or []
            if "generateContent" not in actions:
                continue
            if not name.startswith("gemini-"):
                continue
            if any(x in name for x in ("image", "tts", "audio", "embedding", "robotics", "computer-use", "live")):
                continue
            if name not in found:
                found.append(name)
    except Exception as e:
        print(f"Model list fetch failed: {e}")

    if not found:
        return fallback

    def sort_key(n: str) -> tuple:
        is_lite = "lite" in n
        is_preview = any(x in n for x in ("exp", "preview"))
        m_ver = re.search(r"gemini-(\d+)\.(\d+)", n)
        ver_score = -(int(m_ver.group(1)) * 100 + int(m_ver.group(2))) if m_ver else 0
        if not is_lite and "flash" in n:
            tier = 0 if not is_preview else 1
        elif not is_lite and "pro" in n:
            tier = 2 if not is_preview else 3
        elif is_lite:
            tier = 4
        else:
            tier = 5
        return (tier, ver_score, n)

    sorted_models = sorted(found, key=sort_key)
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


def get_calendar_flags(now_jst: datetime) -> tuple[str, bool]:
    """第2金曜日のSQ週（3/6/9/12月はメジャーSQ週）を自動判定する"""
    first_day = now_jst.replace(day=1)
    days_to_first_fri = (4 - first_day.weekday()) % 7  # 月=0..金=4
    second_fri_day = 1 + days_to_first_fri + 7
    sq_week_start = second_fri_day - 4  # 月曜日
    if sq_week_start <= now_jst.day <= second_fri_day:
        is_major = now_jst.month in (3, 6, 9, 12)
        sq_type = "メジャーSQ週" if is_major else "ミニSQ週"
        msg = (
            f"⚠️ **{sq_type}（SQ日: {now_jst.month}/{second_fri_day}）**: "
            "節目価格へのピンニング・ロールオーバー需給が強く、指数終値や後場の急動意が実態より歪みやすい。"
        )
        return msg, True
    return "通常週（SQ特殊需給なし）", False


def build_data_freshness(
    data_map: dict[str, pd.DataFrame], now_jst: datetime
) -> tuple[str, list[str]]:
    """取得データの最終営業日と鮮度警告（日本株の巻き戻り・米ザラ場途中）を判定"""
    def _last_date(sym: str):
        df = data_map.get(sym)
        if df is None or df.empty:
            return None
        return pd.Timestamp(df.index[-1]).date()

    n225_dt = _last_date("^N225")
    etf_dt = _last_date("1321.T")
    us_dt = _last_date("^GSPC")

    wd = now_jst.weekday()  # 月=0..日=6
    if wd < 5 and now_jst.hour >= 16:
        expected_jp = now_jst.date()
    elif wd == 0:
        expected_jp = now_jst.date() - timedelta(days=3)
    elif wd == 6:
        expected_jp = now_jst.date() - timedelta(days=2)
    else:
        expected_jp = now_jst.date() - timedelta(days=1)

    warnings: list[str] = []
    if n225_dt is not None and n225_dt < expected_jp:
        warnings.append(
            f"⚠️ **日本株データ日付ズレ検知**（`^N225` 最終日 `{n225_dt}` / 想定 `{expected_jp}`：yfinance遅延または休場の可能性）"
        )
    if n225_dt is not None and etf_dt is not None and n225_dt != etf_dt:
        warnings.append(
            f"⚠️ **指数とETFの日付不一致**（`^N225`: `{n225_dt}` / `1321.T`: `{etf_dt}`）"
        )
    if (wd < 5 and now_jst.hour >= 22) or (1 <= wd <= 5 and now_jst.hour < 6):
        warnings.append(
            "⚠️ **米国市場ザラ場中の取得**（米国指数・セクターETFの終値および出来高は未確定の途中値）"
        )

    base = f"• 取得最終日: 日本株(`^N225`) `{n225_dt}` / 日本ETF(`1321.T`) `{etf_dt}` / 米国株(`^GSPC`) `{us_dt}`"
    if warnings:
        return base + "\n" + "\n".join(warnings), warnings
    return base + "（鮮度OK）", warnings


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


def build_jp_internal_xray(data_map: dict[str, pd.DataFrame]) -> tuple[str, str, dict]:
    """日本株内部レントゲン＋日本株セクターTop3/Bottom3＋ハード制約用メトリクス"""
    xray_lines = []
    metrics: dict[str, float | None] = {
        "health_score": None,
        "b5_pct": None,
        "b25_pct": None,
        "n225_vol_ratio": None,
        "usd_n225_20d": None,
    }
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
            metrics["usd_n225_20d"] = usd_n225_20d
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

    if n225_etf_hist is not None:
        metrics["n225_vol_ratio"] = _calc_vol_ratio_median(n225_etf_hist)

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
        metrics["b5_pct"] = b5_pct
        metrics["b25_pct"] = b25_pct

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
        metrics["health_score"] = float(health_score)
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

    return ("\n".join(xray_lines) if xray_lines else "日本株内部取得エラー"), jp_sector_text, metrics


def build_hard_guardrails(
    metrics: dict,
    current_score: int | None,
    history: list,
    calendar_flag_text: str,
    is_sq_week: bool,
) -> str:
    """定量レントゲン数値に基づくAI作文の暴走防止（強制ロック）を生成"""
    rules = []
    health = metrics.get("health_score")
    b5 = metrics.get("b5_pct")
    vol_r = metrics.get("n225_vol_ratio")

    defensive_triggers = []
    if health is not None and health < 35:
        defensive_triggers.append(f"健全度 {health:.0f}/100 (<35)")
    if b5 is not None and b5 < 20:
        defensive_triggers.append(f"17業種5MA上 {b5:.0f}% (<20%)")
    if vol_r is not None and vol_r < 0.90:
        defensive_triggers.append(f"日経出来高 {vol_r:.2f}倍 (<0.90倍の薄商い)")

    if defensive_triggers:
        rules.append(
            f"🔒 **【強気判定ロック発動】**（根拠: {' / '.join(defensive_triggers)}）\n"
            "  - 日経平均の終値が高く見えても、内部スカスカのハリボテ反発の疑いが濃厚。\n"
            "  - ①「パニック収束」「底堅い推移へ移行」等の楽観認定を禁止。\n"
            "  - ②強気（上昇・底堅い）メインシナリオの確率引き上げを禁止（前回以下を維持）。\n"
            "  - ③建玉上限は最大20%以下（防御優先・短期回転のみ）に制限し、薄商い・SQ週のデイトレは「9:00〜10:30限定・後場の新規エントリー禁止」と明記すること。"
        )

    if current_score is not None:
        past_scores = [h["sentiment_score"] for h in history if isinstance(h.get("sentiment_score"), (int, float))]
        if past_scores:
            ma5 = sum(past_scores[-5:]) / len(past_scores[-5:])
            diff = current_score - ma5
            if diff >= 35:
                rules.append(
                    f"⚠️ **【心理スコア急反発アラート】**（今回 `{current_score:+d}` / 直近平均 `{ma5:+.1f}` / 乖離 `{diff:+.1f}`）\n"
                    "  - たった1日の反発やヘッドラインで市場・AI心理が楽観へ急振れしている警戒シグナル。早とちり・ショートカバーによる一時的過熱として割り引け。"
                )

    if is_sq_week:
        sq_header = calendar_flag_text.splitlines()[0]
        rules.append(
            f"📅 **【SQ需給歪み注意】** {sq_header} "
            "（デイトレは9:00〜10:30限定・後場の新規エントリー原則禁止）"
        )

    if "データ鮮度に警告" in calendar_flag_text:
        rules.append(
            "⚠️ **【データ鮮度警告】** 取得データに日付ズレまたは米ザラ場中の未確定値が含まれている。"
            "古い日付の数値や未確定の出来高を根拠にシナリオ転換・断定を行わず、前回大局前提の維持を優先すること。"
        )

    if not rules:
        return "（強制ロックなし：通常評価可）"
    return "\n".join(rules)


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
    if DRY_RUN:
        print(f"[DRY_RUN] Skipped saving {filepath}")
        return
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data[-keep:], f, ensure_ascii=False, indent=2)


def save_json_dict(filepath: str, data: dict) -> None:
    if DRY_RUN:
        print(f"[DRY_RUN] Skipped saving {filepath}")
        return
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def extract_tagged_sections(raw_text: str, tags: list[str]) -> tuple[str, dict[str, str]]:
    """末尾の ===TAG=== セクションを順序ゆらぎに強く安全抽出する"""
    pattern = r"===(" + "|".join(re.escape(t) for t in tags) + r")===\s*"
    matches = list(re.finditer(pattern, raw_text))
    if not matches:
        return raw_text.strip(), {}
    body = raw_text[: matches[0].start()].strip()
    extracted: dict[str, str] = {}
    for i, m in enumerate(matches):
        tag_name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        extracted[tag_name] = raw_text[start:end].strip()
    return body, extracted


def parse_sentiment_int(sent_text: str | None) -> int | None:
    if not sent_text:
        return None
    m = re.search(r"[+-]?\d+", sent_text)
    if not m:
        return None
    return max(-100, min(100, int(m.group(0))))


def validate_playbook_rule(
    rule_text: str, contaminated: str, reproducibility: str
) -> tuple[bool, str]:
    """過学習・イベント汚染・絶対価格ハードコードのルール登録をPython側で物理ブロック"""
    if contaminated.upper().startswith("YES"):
        return False, "（突発ヘッドライン／SQ／重要イベント前の汚染日のため新規ルール登録を自動ブロック）"
    if not reproducibility.upper().startswith("HIGH"):
        return False, f"（再現性 `{reproducibility or 'LOW'}` のため新規ルール追加なし ※HIGHのみ登録）"
    if not rule_text or rule_text.upper() == "NONE" or len(rule_text) <= 10:
        return False, "（新規ルール該当なし）"
    if re.search(r"(日経|先物|TOPIX|株価).{0,8}\d[\d,\.]*\s*(万?円)", rule_text):
        return False, f"（絶対価格ハードコードを検知したため登録却下: `{rule_text[:60]}...`）"
    return True, ""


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
    if DRY_RUN:
        title = f"[DRY_RUN] {title}"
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
    hard_guardrails: str,
) -> tuple[dict, str]:
    current_macro = load_json_data(MACRO_FILE, {})
    prev_version = current_macro.get("version", 0)
    prev_text = current_macro.get("scenario_text", "")
    prev_updated = current_macro.get("updated_at", "なし")

    if not prev_text:
        prompt_init = f"""
あなたはグローバルマクロ＆日本株ストラテジストです。
以下の全データから、個人投資家の判断軸となる**「大局シナリオ（Ver.1）」**を簡潔に構築してください。

【絶対厳守：システム強制制約（これに反する解釈は禁止）】
{hard_guardrails}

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
既存の「大局シナリオ（Ver.{prev_version} / {prev_updated}）」を、今回の「{session_label}」の全データと突き合わせてアップデートしてください。
1日のノイズやイベント前の薄商い反発でコロコロ強気転換せず、定量レントゲン（健全度・ブレッドス・出来高）との整合性を最優先してください。

【絶対厳守：システム強制制約（これに反する楽観解釈・確率引き上げは禁止）】
{hard_guardrails}

【出力フォーマット（必ず `===DIFF===` で2つに分ける・全体850文字以内）】
**■ 現レジーム＆建玉方針**：
**■ メインシナリオ（〇〇%｜1〜3ヶ月）**：
**■ サブ／リスクケース（〇〇%）**：
**■ 転換トリガー**：
===DIFF===
（前回 Ver.{prev_version} からの変更点・確率修正の理由を2行・150文字以内で。定量ロックが発動している場合はその旨も明記。変化なしなら「大局前提を維持」と明記）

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
    xray_metrics: dict,
    calendar_flag_text: str,
    is_sq_week: bool,
    history: list,
    webhook_url: str,
) -> None:
    """朝モード（2カード凝縮版）：事実 → 群衆の偏りと歪み（デイ／スイング分離）＋大局"""
    color_blue = 0x3498DB

    playbooks = load_json_data(PLAYBOOKS_FILE, [])
    recent_rules = "\n".join([f"- [{p['timestamp']}] {p['rule']}" for p in playbooks[-10:]])

    pre_guardrails = build_hard_guardrails(
        xray_metrics, None, history, calendar_flag_text, is_sq_week
    )

    prompt_step1 = f"""
あなたはプロップトレーダーの戦略参謀です。
「〇〇セクターが上がる」といったありきたりな予想は避け、**①昨晩〜今朝の事実と予定イベント**を正確に押さえた上で、**②今日、群衆の注文がどこに偏り、どこに期待値の高い『歪み』が発生するか**を「デイトレ視点」と「スイング視点」に分けて整理してください。

【出力フォーマット（必ず末尾に `===SENTIMENT===` をつけて整数1つを書くこと・本文1050文字以内）】
**■ 1. 昨晩〜今朝の「事実」トップ4（値動きの主因・控える重要イベント・国策／レーティング／局所テーマ）**
- （事実のみ簡潔に。FOMC・CPI・決算・SQ週など重要イベントが控えていれば必ず1行目に明記）

**■ 2. デイトレ視点：今日9時の「群衆の偏り」と歪み**
- **時間帯・出撃制約**：（システム強制制約に時間帯ロックがある場合は「9:00〜10:30限定・後場の新規エントリー禁止」を先頭に明記）
- **寄り天・早とちり警戒**：見出しだけ派手だが中身が薄い材料（既出計画の焼き直し、予算額未定の原案、指標すり替えや留保ワード付きの火消しコメント）で成行買いが偏りそうな場所
- **寄り底・連れ安・レーティング歪み**：感情的な売りや格下げ・格上げで需給が偏りそうな場所、または業績に直結する本物のサプライズ

**■ 3. スイング視点：数日単位の「構造的歪み」と資金の軸**
- 日本株内部（健全度・17業種ブレッドス・ドル建て225・出来高）から見た資金シフト先と警戒点

**■ 4. 過去プレイブック照合（事前アラート）**
- （過去ルールと合致する警戒条件があれば1〜2行で。なければ「合致なし」）

===SENTIMENT===
（本日の市場心理を -100（総悲観）〜 0（中立）〜 +100（総楽観・FOMO過熱）の整数1つだけで出力）

【厳守ルール】
・未確認の噂や釣り見出しは採用しない。一般論や優等生的な逃げコメント禁止。
・メディア見出しを鵜呑みにせず、「新事実・具体金額があるか」で材料の強弱を必ず仕分けること。
・確認できた一次事実と推測を明確に分け、手口やアルゴ動向など裏付けのない後付け解説を禁止する。個別銘柄に言及する場合は必ず記事上で確認できたもののみ記載し、不明な情報は書かないこと。

--- カレンダー需給・データ鮮度 ---
{calendar_flag_text}
--- システム強制制約（朝分析にも適用） ---
{pre_guardrails}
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
    morning_analysis, tags = extract_tagged_sections(raw_step1, ["SENTIMENT"])
    sentiment_score = parse_sentiment_int(tags.get("SENTIMENT"))
    news_sent_line = format_sentiment_summary(sentiment_score, history)
    sentiment_block = f"{sentiment_quant_text}\n{news_sent_line}"

    hard_guardrails = build_hard_guardrails(
        xray_metrics, sentiment_score, history, calendar_flag_text, is_sq_week
    )

    macro_data, macro_diff = update_macro_scenario(
        client, model_candidates, now_str, "朝・寄り前",
        market_data_text, jp_xray_text, sentiment_block, jp_sector_text, us_sector_text,
        morning_analysis, hard_guardrails,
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
        f"**【カレンダー需給・データ鮮度】**\n{calendar_flag_text}\n\n"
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
    xray_metrics: dict,
    calendar_flag_text: str,
    is_sq_week: bool,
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
本日の大引け確定データ・場中ニュース・今朝の歪みマップを突き合わせ、結果論や後知恵バイアスを厳格に排した**5軸の事後検証（Post-Mortem）**を行ってください。

【最重要ルール（過学習・早とちり防止）】
1. **原因の汚染チェックを最優先する**：今日の値動きが「場中の突発ヘッドライン（要人・経営陣発言、報道）」「SQ週の節目ピンニング需給」「直前に控える巨大イベント（FOMC・CPI・重要決算・10-Q等）前の持ち高調整」による一時的な歪みである場合、それを『自然な自律反発』や『再現性の高い法則』と認定することを**禁止**する。
2. **定量レントゲンとの整合性**：健全度が低い・5MA上業種が少ない・出来高が薄いのに指数終値だけ高い日は「中身スカスカのハリボテ上昇」として評価し、後知恵で「朝一で逆張り買いが最適だった」と安易に肯定しないこと。
3. **絶対価格ハードコード禁止**：新規ルールに「日経先物59,000円」のような具体的な円水準を埋め込むな（必ず変化率％・乖離率・MA・出来高倍率など相対指標で記述すること）。
4. **事実と推測の厳格分離**：確認できた一次事実と推測を明確に分け、手口やアルゴ動向など裏付けのない後付け解説を禁止する。個別銘柄に言及する場合は必ず記事上で確認できたもののみ記載し、不明・曖昧な銘柄情報は書かないこと。

【出力フォーマット（必ず末尾に4つのタグを順番通りにつけること・本文1100文字以内）】
**■ 1. 本日の値動きの事実・原因仕分け（ヘッドライン／SQ／イベント汚染の有無）**
- （前場・後場の変化、主因が「純粋需給」か「突発ニュース・SQ歪み」か、朝想定とのギャップ）

**■ 2. 事前リスク管理ベースで最適だった立ち回り（デイトレ ／ スイング）**
- （結果論で一番儲かった手ではなく、朝時点で期待値とリスク管理が釣り合っていた行動。見送りが正解なら「見送り」と明記）

**■ 3. 事前予測可能性：【高 ／ 中 ／ 低（突発）】**
- （朝または前場前半のどの定量サインで察知できたか。突発ヘッドライン依存なら必ず「低」）

**■ 4. 撤退スイッチ（分水嶺）＆🔥資金の逃げ先・局所テーマ**
- （想定崩壊の撤退トリガー／逆行高したセクターや中小型テーマ株）

**■ 5. パターンの再現性：【高 ／ 中 ／ 低】**
- （突発ニュース・SQ歪み・イベント前の特殊事情が混ざる場合は必ず「低」）

===CONTAMINATED===
（本日の値動きが突発ヘッドライン・SQピンニング・重要イベント前調整に大きく汚染されていたなら「YES」、純粋な需給・トレンドなら「NO」の1語のみ）

===REPRODUCIBILITY===
（再現性判定を「HIGH」「MID」「LOW」の1語のみ。汚染日がYESなら必ず「LOW」）

===RULE===
（CONTAMINATEDが「NO」かつREPRODUCIBILITYが「HIGH」のときのみ、翌朝以降の事前アラート用ルールを「【条件】〜のときは、【行動】〜せよ」の形式で120文字以内1行で書く。具体的な円水準の記載禁止。それ以外は必ず「NONE」）

===SENTIMENT===
（大引け後の日本株心理を -100〜+100 の整数1つだけで出力）

--- カレンダー需給・データ鮮度 ---
{calendar_flag_text}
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
    evening_review, tags = extract_tagged_sections(
        raw_review, ["CONTAMINATED", "REPRODUCIBILITY", "RULE", "SENTIMENT"]
    )
    contaminated = tags.get("CONTAMINATED", "YES").strip()
    reproducibility = tags.get("REPRODUCIBILITY", "LOW").strip()
    extracted_rule = tags.get("RULE", "NONE").strip()
    sentiment_score = parse_sentiment_int(tags.get("SENTIMENT"))

    news_sent_line = format_sentiment_summary(sentiment_score, history)
    sentiment_block = f"{sentiment_quant_text}\n{news_sent_line}"

    # Python側の物理ゲートでプレイブック汚染をブロック
    playbooks = load_json_data(PLAYBOOKS_FILE, [])
    ok_to_save, reject_reason = validate_playbook_rule(extracted_rule, contaminated, reproducibility)
    if ok_to_save:
        playbooks.append({"timestamp": now_str, "rule": extracted_rule})
        save_json_list(PLAYBOOKS_FILE, playbooks, keep=40)
        rule_saved_msg = f"📌 **新規プレイブック登録（再現性HIGH・非汚染確認済）**:\n> {extracted_rule}"
    else:
        rule_saved_msg = reject_reason

    hard_guardrails = build_hard_guardrails(
        xray_metrics, sentiment_score, history, calendar_flag_text, is_sq_week
    )

    macro_data, macro_diff = update_macro_scenario(
        client, model_candidates, now_str, "夕方・大引け後",
        market_data_text, jp_xray_text, sentiment_block, jp_sector_text, us_sector_text,
        evening_review, hard_guardrails,
    )

    past_hypotheses = load_json_data(HYPOTHESES_FILE, [])
    past_hyp_titles = "\n".join([
        f"- {h['timestamp']}: " + " / ".join(re.findall(r"【([^】]+)】", h.get("hypotheses", ""))[:2])
        for h in past_hypotheses[-8:]
    ])

    prompt_hypothesis = f"""
あなたは厳格なクオンツリサーチャーです。
現在の大局レジームと本日の5軸事後検証を踏まえ、**実際にPython＋yfinanceで今すぐバックテストできるオリジナル指標仮説を2つ**提案してください。

【絶対厳守：データ制約（取得不能データの使用禁止）】
- 使用可能なデータ：`yfinance` で取得できる日足OHLCV（`Open, High, Low, Close, Volume`）、日米指数・セクターETF（1617.T〜1633.T, 1306.T, 1321.T, 200A.T, 2516.T, SMH, XLK, SPY, IWM等）、`^VIX`、`^TNX`、`JPY=X` のみ。
- **使用禁止**：板情報（Order Book Depth）、歩み値・ティックデータ、日中分足、信用残、オプション建玉など、本スクリプトで取得していないデータは絶対に使わないこと。

【出力前の必須自己検算（1つでも違反したら書き直してから出力せよ）】
1. **計算順序チェック**：`z_score(x).rolling(N).mean()` のような分散が潰れる誤計算は禁止。必ず `((x - x.rolling(N).mean()) / x.rolling(N).std())` のようにローリングZスコアで正しく書く。
2. **符号チェック**：上昇と下落を区別すべき式で `abs()` を使って方向情報を潰さない。
3. **出来高倍率(vr)の暴走防止チェック**：`vr` は必ず20日中央値（`Volume / Volume.rolling(20).median()`）で定義し、**単純乗算（`x * vr`）や分母に `vr` を置く除算（`x / vr`）を禁止**する（薄商いや1日の出来高スパイクで標準偏差が壊れるため）。必ず `vr.clip(0.3, 3.0)` や `np.log1p(vr)` で上限・下限処理するか、価格シグナルと出来高フィルタ（例：`vr < 0.8` や `vr > 1.5`）をエントリー条件として分離すること。
4. **売買方向とギャップ制約のチェック**：ロングなら「上＝利確／下＝損切り」、ショートなら「下＝利確／上＝損切り」を**必ず両方**明記すること。また、翌日寄りエントリー戦略では、前日終値比の過大ギャップ除外（GU/GD上限）と重要イベント通過直後の扱いを必ず併記すること。

【出力フォーマット（各240文字以内・簡潔に）】
**💡 仮説1：【指標名】（スイング／翌日寄り戦略）**
- **狙う歪み**：
- **Python計算式（yfinance日足のみ）**：
- **エントリー**：
- **利確／損切り**：

**💡 仮説2：【指標名】（スイング／翌日寄り戦略）**
- **狙う歪み**：
- **Python計算式（yfinance日足のみ）**：
- **エントリー**：
- **利確／損切り**：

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
        f"**【カレンダー需給・データ鮮度】**\n{calendar_flag_text}\n"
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
    calendar_flag_text, is_sq_week = get_calendar_flags(now_jst)

    data_map = fetch_all_ohlcv_batch()
    freshness_text, freshness_warnings = build_data_freshness(data_map, now_jst)
    calendar_flag_text = f"{calendar_flag_text}\n{freshness_text}"
    if freshness_warnings:
        calendar_flag_text += "\n※データ鮮度に警告があるため、古い日付や未確定の出来高を根拠に断定しないこと。"

    market_data_text, sentiment_quant_text = build_market_data(data_map)
    jp_xray_text, jp_sector_text, xray_metrics = build_jp_internal_xray(data_map)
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
                sentiment_quant_text, us_sector_text, news_text,
                xray_metrics, calendar_flag_text, is_sq_week, history, webhook_url,
            )
        else:
            run_morning_flow(
                client, model_candidates, now_str,
                market_data_text, jp_xray_text, jp_sector_text,
                sentiment_quant_text, us_sector_text, news_text,
                xray_metrics, calendar_flag_text, is_sq_week, history, webhook_url,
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
