import html
import os
import time
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# ⚙️ 第一階段改善版設定
# ==============================================================================
MARKET_TICKER = "^TWII"                 # 加權指數
MIN_AVG_VOLUME_20 = 1_000_000           # 20日平均成交量至少 1,000 張
MIN_AVG_TURNOVER_20 = 30_000_000        # 20日平均成交金額至少 3,000 萬元
MAX_CANDIDATES_FOR_MULTITIMEFRAME = 80  # 先以日K評分排序，再下載多週期資料

# ==============================================================================
# 🇹🇼 台股全市場資料模組
# ==============================================================================
DYNAMIC_STOCK_NAMES = {}

def fetch_all_taiwan_market_tickers():
    """ 下載全台股市場代碼與中文名稱 """
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    all_tickers = []
    
    url_twse = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    for attempt in range(1, 4):
        try:
            res = requests.get(url_twse, headers=headers, timeout=15)
            res.raise_for_status()
            data = res.json()
            if not isinstance(data, list):
                raise ValueError(f"TWSE API 回傳格式異常: {type(data).__name__}")
            for item in data:
                code = str(item.get("Code", "")).strip()
                name = str(item.get("Name", "")).strip()
                if code.isdigit() and len(code) == 4:
                    ticker_id = f"{code}.TW"
                    all_tickers.append(ticker_id)
                    DYNAMIC_STOCK_NAMES[ticker_id] = name
            if all_tickers:
                break
            raise ValueError("TWSE API 未回傳任何符合條件的股票代碼")
        except Exception as e:
            print(f"⚠️ 撈取全市場名單異常 (第 {attempt}/3 次): {e}")
            all_tickers = []
            if attempt < 3:
                time.sleep(attempt * 2)

    if not all_tickers:
        backup_dict = {"2330.TW": "台積電", "2317.TW": "鴻海", "2454.TW": "聯發科"}
        for k, v in backup_dict.items():
            all_tickers.append(k)
            DYNAMIC_STOCK_NAMES[k] = v
            
    return sorted(list(set(all_tickers)))

# ==============================================================================
# 📈 技術面指標計算模組
# ==============================================================================
def calculate_macd(close_series, fast=12, slow=26, signal=9):
    fast_ema = close_series.ewm(span=fast, adjust=False).mean()
    slow_ema = close_series.ewm(span=slow, adjust=False).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def calculate_kd(df_single, n=9, m1=3, m2=3):
    low_min = df_single['Low'].astype(float).rolling(window=n).min()
    high_max = df_single['High'].astype(float).rolling(window=n).max()
    close = df_single['Close'].astype(float)
    
    rsv = ((close - low_min) / (high_max - low_min)) * 100
    rsv = rsv.fillna(50)
    
    k_list, d_list = [50.0], [50.0]
    for i in range(1, len(rsv)):
        current_k = (k_list[-1] * (m1 - 1) + rsv.iloc[i]) / m1
        current_d = (d_list[-1] * (m2 - 1) + current_k) / m2
        k_list.append(current_k)
        d_list.append(current_d)
        
    return pd.Series(k_list, index=df_single.index), pd.Series(d_list, index=df_single.index)

def check_above_ma60(df_daily):
    """ 檢查日線是否站上 60 日均線（季線） """
    try:
        c = df_daily['Close'].squeeze().astype(float)
        if len(c) < 60: return False
        ma60 = c.rolling(window=60).mean().iloc[-1]
        return c.iloc[-1] >= ma60
    except Exception:
        return False


# ==============================================================================
# 🧭 第一階段改善：大盤濾網、相對強度、量價確認、過熱排除與評分排序
# ==============================================================================
def normalize_ohlcv(df):
    """將 yfinance 回傳格式整理成單一標的的 OHLCV DataFrame。"""
    if df is None or len(df) == 0:
        return pd.DataFrame()
    result = df.copy()
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = result.columns.get_level_values(0)
    result = result.loc[:, ~result.columns.duplicated()]
    rename_map = {c: str(c).strip().title() for c in result.columns}
    result = result.rename(columns=rename_map)
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column].squeeze(), errors="coerce")
    if "Close" not in result.columns:
        return pd.DataFrame()
    result = result.dropna(subset=["Close"]).sort_index()
    result = result[~result.index.duplicated(keep="last")]
    return result


def extract_ticker_df(full_df, ticker):
    """從 yf.download 的批次結果取出單一標的。"""
    if full_df is None or len(full_df) == 0:
        return pd.DataFrame()
    if isinstance(full_df.columns, pd.MultiIndex):
        for level in range(full_df.columns.nlevels):
            if ticker in full_df.columns.get_level_values(level):
                return normalize_ohlcv(full_df.xs(ticker, axis=1, level=level))
        # 單一標的下載時欄位可能是 (Price, Ticker)，直接正規化即可。
        tickers_in_columns = set(full_df.columns.get_level_values(-1))
        if len(tickers_in_columns) > 1:
            return pd.DataFrame()
    return normalize_ohlcv(full_df)


def calculate_rsi(close_series, period=14):
    close = close_series.squeeze().astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    return (100 - (100 / (1 + rs))).fillna(50)


def evaluate_market_regime(df_market):
    """以加權指數位置與均線方向判斷市場環境。"""
    df = normalize_ohlcv(df_market)
    if len(df) < 70:
        return {"label": "未知", "score": 0, "min_score": 65, "top_n": 15,
                "close": None, "ma20": None, "ma60": None, "ret20": None}
    close = df["Close"].astype(float)
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    checks = [
        close.iloc[-1] > ma60.iloc[-1],
        close.iloc[-1] > ma20.iloc[-1],
        ma20.iloc[-1] > ma60.iloc[-1],
        ma20.iloc[-1] > ma20.iloc[-6],
    ]
    score = int(sum(bool(x) for x in checks))
    if score >= 3:
        label, min_score, top_n = "多頭", 60, 20
    elif score == 2:
        label, min_score, top_n = "中性", 65, 15
    else:
        label, min_score, top_n = "空頭", 72, 10
    return {
        "label": label, "score": score, "min_score": min_score, "top_n": top_n,
        "close": float(close.iloc[-1]), "ma20": float(ma20.iloc[-1]),
        "ma60": float(ma60.iloc[-1]),
        "ret20": float(close.iloc[-1] / close.iloc[-21] - 1),
    }


def calculate_daily_metrics(df_daily):
    """計算單一標的的日K趨勢、量價、位置與風險指標。"""
    df = normalize_ohlcv(df_daily)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if len(df) < 70 or any(column not in df.columns for column in required):
        return None
    df = df.dropna(subset=required)
    if len(df) < 70:
        return None

    close = df["Close"].astype(float)
    open_ = df["Open"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    macd_line, _, macd_hist = calculate_macd(close)
    k_ser, d_ser = calculate_kd(df)
    rsi = calculate_rsi(close)

    latest_close = float(close.iloc[-1])
    day_range = float(high.iloc[-1] - low.iloc[-1])
    close_location = ((latest_close - float(low.iloc[-1])) / day_range) if day_range > 0 else 0.5
    avg_volume_20 = float(volume.iloc[-21:-1].mean())
    volume_ratio = float(volume.iloc[-1] / avg_volume_20) if avg_volume_20 > 0 else 0.0
    avg_turnover_20 = float((close.iloc[-21:-1] * volume.iloc[-21:-1]).mean())
    prior_high_20 = float(high.iloc[-21:-1].max())
    prior_high_60 = float(high.iloc[-61:-1].max())
    recent_high_10 = float(high.iloc[-10:].max())
    bias_ma20 = (latest_close / float(ma20.iloc[-1]) - 1) * 100
    bias_ma60 = (latest_close / float(ma60.iloc[-1]) - 1) * 100
    rsi_value = float(rsi.iloc[-1])
    k_value = float(k_ser.iloc[-1])

    is_breakout = latest_close >= prior_high_20 * 0.995 and volume_ratio >= 1.2
    pullback_from_high = (latest_close / recent_high_10 - 1) * 100
    is_pullback = (
        latest_close >= float(ma60.iloc[-1])
        and -3 <= bias_ma20 <= 4
        and pullback_from_high <= -3
        and 40 <= rsi_value <= 65
    )
    if bias_ma20 > 12 or rsi_value > 78 or k_value > 88:
        setup = "過熱觀察"
    elif is_breakout:
        setup = "突破型"
    elif is_pullback:
        setup = "回檔型"
    else:
        setup = "趨勢延續"

    severe_overheat = bias_ma20 > 18 or rsi_value > 85 or k_value > 92
    distribution_risk = (
        volume_ratio > 2.5 and close_location < 0.35
        and latest_close < float(open_.iloc[-1])
    )

    # ATR 僅供報告呈現波動風險，不直接作為買賣訊號。
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = float(true_range.rolling(14).mean().iloc[-1])

    return {
        "close": latest_close,
        "prev_close": float(close.iloc[-2]),
        "open": float(open_.iloc[-1]),
        "ma10": float(ma10.iloc[-1]),
        "ma20": float(ma20.iloc[-1]),
        "ma60": float(ma60.iloc[-1]),
        "ma60_slope_pct": float((ma60.iloc[-1] / ma60.iloc[-11] - 1) * 100),
        "ret20": float(close.iloc[-1] / close.iloc[-21] - 1),
        "ret60": float(close.iloc[-1] / close.iloc[-61] - 1),
        "rs_pct20": 50.0,
        "rs_pct60": 50.0,
        "avg_volume_20": avg_volume_20,
        "volume_ratio": volume_ratio,
        "avg_turnover_20": avg_turnover_20,
        "close_location": float(close_location),
        "prior_high_20": prior_high_20,
        "prior_high_60": prior_high_60,
        "bias_ma20": float(bias_ma20),
        "bias_ma60": float(bias_ma60),
        "rsi": rsi_value,
        "k": k_value,
        "d": float(d_ser.iloc[-1]),
        "macd": float(macd_line.iloc[-1]),
        "macd_hist": float(macd_hist.iloc[-1]),
        "macd_hist_prev": float(macd_hist.iloc[-2]),
        "atr14": atr14,
        "setup": setup,
        "severe_overheat": bool(severe_overheat),
        "distribution_risk": bool(distribution_risk),
    }


def assign_relative_strength_percentiles(metrics_by_ticker):
    """在全市場有效標的中，計算20日與60日報酬百分位。"""
    if not metrics_by_ticker:
        return
    for return_key, percentile_key in [("ret20", "rs_pct20"), ("ret60", "rs_pct60")]:
        returns = pd.Series({
            ticker: metrics[return_key]
            for ticker, metrics in metrics_by_ticker.items()
            if metrics is not None and pd.notna(metrics.get(return_key))
        }, dtype=float)
        if returns.empty:
            continue
        percentiles = returns.rank(pct=True) * 100
        for ticker, percentile in percentiles.items():
            metrics_by_ticker[ticker][percentile_key] = float(percentile)


def score_daily_metrics(metrics):
    """
    日K基礎評分滿分90分：趨勢25、相對強度25、量價20、進場位置20。
    其餘10分留給日／60分／30分多週期共振。
    """
    reasons, flags = [], []
    trend_score = 0.0
    if metrics["close"] > metrics["ma20"]:
        trend_score += 5
        reasons.append("站上20日線")
    elif metrics["close"] > metrics["ma60"]:
        trend_score += 2
    if metrics["ma20"] > metrics["ma60"]:
        trend_score += 5
        reasons.append("均線多頭排列")
    if metrics["ma60_slope_pct"] > 0:
        trend_score += 5
    elif metrics["ma60_slope_pct"] > -0.5:
        trend_score += 2
    if metrics["macd"] > 0:
        trend_score += 5
    if 50 <= metrics["k"] <= 85 and metrics["k"] >= metrics["d"]:
        trend_score += 5
    elif 35 <= metrics["k"] < 50:
        trend_score += 3
    elif metrics["k"] > 90:
        flags.append("KD過熱")

    rs_score = 12.5 * metrics["rs_pct20"] / 100 + 12.5 * metrics["rs_pct60"] / 100
    if metrics["rs_pct20"] >= 80 and metrics["rs_pct60"] >= 80:
        reasons.append("相對強度領先")
    elif metrics["rs_pct60"] >= 80:
        reasons.append("60日相對強勢")

    volume_score = 0.0
    ratio = metrics["volume_ratio"]
    if metrics["setup"] == "突破型":
        if 1.3 <= ratio <= 3.5:
            volume_score += 8
            reasons.append("突破量能確認")
        elif 1.0 <= ratio < 1.3:
            volume_score += 5
        elif ratio > 3.5:
            volume_score += 3
            flags.append("爆量需防追高")
        else:
            volume_score += 1
    elif metrics["setup"] == "回檔型":
        if 0.5 <= ratio <= 1.1:
            volume_score += 7
            reasons.append("回檔量縮")
        elif 1.1 < ratio <= 1.8:
            volume_score += 5
        elif ratio > 2.5:
            volume_score += 2
            flags.append("回檔爆量")
        else:
            volume_score += 3
    else:
        if 0.9 <= ratio <= 2.5:
            volume_score += 7
        elif 0.6 <= ratio < 0.9 or 2.5 < ratio <= 3.5:
            volume_score += 4
        elif ratio > 3.5:
            volume_score += 2
            flags.append("異常爆量")
        else:
            volume_score += 2

    if metrics["close_location"] >= 0.75:
        volume_score += 6
        reasons.append("收盤接近高點")
    elif metrics["close_location"] >= 0.55:
        volume_score += 4
    elif metrics["close_location"] >= 0.35:
        volume_score += 2
    if metrics["close"] > metrics["open"] and metrics["close"] > metrics["prev_close"]:
        volume_score += 3
    elif metrics["close"] > metrics["prev_close"]:
        volume_score += 2
    if metrics["avg_turnover_20"] >= 100_000_000:
        volume_score += 3
    elif metrics["avg_turnover_20"] >= 50_000_000:
        volume_score += 2
    elif metrics["avg_turnover_20"] >= MIN_AVG_TURNOVER_20:
        volume_score += 1

    position_score = 0.0
    bias20 = metrics["bias_ma20"]
    if -2 <= bias20 <= 6:
        position_score += 8
        reasons.append("進場位置未過熱")
    elif 6 < bias20 <= 10:
        position_score += 6
    elif 10 < bias20 <= 15:
        position_score += 3
        flags.append("乖離20日線偏高")
    elif -5 <= bias20 < -2:
        position_score += 4
    elif bias20 > 15:
        flags.append("乖離20日線過高")
    else:
        position_score += 1

    bias60 = metrics["bias_ma60"]
    if 0 <= bias60 <= 15:
        position_score += 4
    elif 15 < bias60 <= 25:
        position_score += 2
    elif bias60 > 30:
        flags.append("乖離季線過高")

    if 50 <= metrics["rsi"] <= 72:
        position_score += 5
    elif 42 <= metrics["rsi"] < 50 or 72 < metrics["rsi"] <= 78:
        position_score += 3
    elif 78 < metrics["rsi"] <= 85:
        position_score += 1
        flags.append("RSI偏熱")

    if metrics["setup"] in ("突破型", "回檔型"):
        position_score += 3
    elif metrics["setup"] == "趨勢延續":
        position_score += 2
    else:
        flags.append("短線過熱")

    if metrics["severe_overheat"]:
        flags.append("嚴重過熱已排除排名")
    if metrics["distribution_risk"]:
        flags.append("爆量收低疑似出貨已排除排名")

    components = {
        "trend": trend_score,
        "relative_strength": rs_score,
        "volume_price": volume_score,
        "position": position_score,
    }
    return {
        "base_score": float(sum(components.values())),
        "components": components,
        "reasons": reasons,
        "flags": flags,
    }

# ==============================================================================
# 🎯 核心策略檢測邏輯
# ==============================================================================
def check_macd_gt_zero_and_kd_above(df_single, min_kd_val=20):
    """ 檢測 MACD > 0 且 KD > min_kd_val """
    try:
        if df_single.empty or len(df_single) < 26: return False
        c = df_single['Close'].squeeze().astype(float)
        
        macd_line, _, _ = calculate_macd(c)
        if len(macd_line) < 1 or macd_line.iloc[-1] <= 0: return False
        
        k_ser, d_ser = calculate_kd(df_single)
        if len(k_ser) < 1: return False
        
        return (k_ser.iloc[-1] > min_kd_val) and (d_ser.iloc[-1] > min_kd_val)
    except Exception:
        return False

def check_macd_up_and_kd_above(df_single, min_kd_val=20):
    """ 檢測 MACD 趨向 0 軸向上 且 KD > min_kd_val """
    try:
        if df_single.empty or len(df_single) < 26: return False
        c = df_single['Close'].squeeze().astype(float)
        
        macd_line, _, hist = calculate_macd(c)
        if len(macd_line) < 2: return False
        
        macd_up = (macd_line.iloc[-1] > macd_line.iloc[-2]) and (
            macd_line.iloc[-1] >= 0 or (hist.iloc[-1] > hist.iloc[-2])
        )
        if not macd_up: return False
        
        k_ser, d_ser = calculate_kd(df_single)
        if len(k_ser) < 1: return False
        
        return (k_ser.iloc[-1] > min_kd_val) and (d_ser.iloc[-1] > min_kd_val)
    except Exception:
        return False

def check_ma20_rebound(df_daily):
    """精準拉回（源自 trytrytry，條件收緊版）的日K檢測。

    月/週長線多頭由主程式既有的 pass_monthly/pass_weekly 判斷
    （月K MACD>0,KD>20；週K MACD>0,KD>50），此函數只檢測日K部分：
    - MA20 斜率向上（今日 MA20 > 5 日前 MA20）
    - 近 3 日內低點觸及 MA20（low <= 當日 MA20 * 1.005）
    - 今日收盤站回 MA20 之上，且距 MA20 不超過 +3%（避免追高；
      trytrytry 原版允許收盤在 MA20 下方 1.5% 也算，收緊版不允許）
    - 量能：近 3 日均量 <= 前 20 日均量（回檔量縮），或今日量比
      >= 1.2 且收紅（站回量能確認），兩者擇一
    - 日K MACD 柱狀體綠柱縮小（hist<0 且高於前一日）或翻紅
    流動性與嚴重過熱排除由主程式的候選池過濾統一處理。
    """
    try:
        df = normalize_ohlcv(df_daily)
        required = ["Open", "Low", "Close", "Volume"]
        if len(df) < 35 or any(column not in df.columns for column in required):
            return False
        df = df.dropna(subset=required)
        if len(df) < 35:
            return False

        close = df["Close"].astype(float)
        low = df["Low"].astype(float)
        open_ = df["Open"].astype(float)
        volume = df["Volume"].astype(float)
        ma20 = close.rolling(20).mean()

        if pd.isna(ma20.iloc[-1]) or pd.isna(ma20.iloc[-6]):
            return False
        if not ma20.iloc[-1] > ma20.iloc[-6]:
            return False

        touched = bool((low.iloc[-3:] <= ma20.iloc[-3:] * 1.005).any())
        if not touched:
            return False

        latest_close = float(close.iloc[-1])
        latest_ma20 = float(ma20.iloc[-1])
        if not (latest_ma20 < latest_close <= latest_ma20 * 1.03):
            return False

        avg_volume_20 = float(volume.iloc[-21:-1].mean())
        if avg_volume_20 <= 0:
            return False
        pullback_volume_shrinking = float(volume.iloc[-3:].mean()) <= avg_volume_20
        volume_confirmation = (
            float(volume.iloc[-1]) >= avg_volume_20 * 1.2
            and latest_close > float(open_.iloc[-1])
        )
        if not (pullback_volume_shrinking or volume_confirmation):
            return False

        _, _, hist = calculate_macd(close)
        hist_curr = float(hist.iloc[-1])
        hist_prev = float(hist.iloc[-2])
        green_shrinking = hist_curr < 0 and hist_curr > hist_prev
        turning_positive = hist_prev <= 0 < hist_curr
        return bool(green_shrinking or turning_positive)
    except Exception:
        return False

def find_ma20_rebound_extra_tickers(metrics_by_ticker, daily_df_by_ticker, qualified_tickers):
    """找出候選池外、仍符合精準拉回日K條件的標的。

    日K資料在主程式步驟 1 已全市場下載，因此擴大檢測範圍不需要
    為所有股票補下載月／週K：先用既有日K篩出池外通過者，
    主程式再只為這些少數標的下載月／週K確認長線多頭。
    基礎門檻與候選池一致（流動性、站上季線、排除嚴重過熱與
    爆量收低），但不套用 base_score >= 45 與前 80 名上限——
    回檔到 MA20 的標的評分本來就可能偏低，那正是要擴大的原因。
    回傳依 base_score 由高到低排序（無分數者排最後）。
    """
    qualified = set(qualified_tickers)
    extras = []
    for ticker, metrics in metrics_by_ticker.items():
        if ticker in qualified or ticker not in daily_df_by_ticker:
            continue
        liquid_enough = (
            metrics["avg_volume_20"] >= MIN_AVG_VOLUME_20
            and metrics["avg_turnover_20"] >= MIN_AVG_TURNOVER_20
        )
        if (
            not liquid_enough
            or metrics["close"] < metrics["ma60"]
            or metrics["severe_overheat"]
            or metrics["distribution_risk"]
        ):
            continue
        if check_ma20_rebound(daily_df_by_ticker[ticker]):
            extras.append(ticker)
    extras.sort(
        key=lambda ticker: metrics_by_ticker[ticker].get("base_score", -1),
        reverse=True,
    )
    return extras


def check_short_reversal(df_m, df_w, df_d, df_m60, df_m30):
    """ 長多短急轉折：月週 MACD > 0，日 60k MACD 綠柱縮小，30k 股價下跌反彈 """
    try:
        c_m = df_m['Close'].squeeze().astype(float)
        c_w = df_w['Close'].squeeze().astype(float)
        macd_m, _, _ = calculate_macd(c_m)
        macd_w, _, _ = calculate_macd(c_w)
        if macd_m.iloc[-1] <= 0 or macd_w.iloc[-1] <= 0: return False

        c_d = df_d['Close'].squeeze().astype(float)
        c_m60 = df_m60['Close'].squeeze().astype(float)
        _, _, hist_d = calculate_macd(c_d)
        _, _, hist_m60 = calculate_macd(c_m60)

        hist_d_shrinking = (hist_d.iloc[-1] < 0) and (hist_d.iloc[-1] > hist_d.iloc[-2])
        hist_60m_shrinking = (hist_m60.iloc[-1] < 0) and (hist_m60.iloc[-1] > hist_m60.iloc[-2])
        if not (hist_d_shrinking and hist_60m_shrinking): return False

        c_m30 = df_m30['Close'].squeeze().astype(float)
        o_m30 = df_m30['Open'].squeeze().astype(float)
        if len(c_m30) < 3: return False

        prev_drop = c_m30.iloc[-2] < c_m30.iloc[-3]
        curr_rebound = c_m30.iloc[-1] > o_m30.iloc[-1] and c_m30.iloc[-1] > c_m30.iloc[-2]

        return prev_drop and curr_rebound
    except Exception:
        return False

# ==============================================================================
# 🕐 排程時間守衛
# ==============================================================================
# 主要觸發改由 Muse 於台北時間週一至週五 14:40 以 workflow_dispatch 啟動；
# GitHub schedule 僅作備援，cron 移至 16:10（08:10 UTC）。schedule 事件只在
# 台北時間週一至週五 15:50–17:30 的盤後備援窗口內才發送報告：若 GitHub
# 排程如近期般延遲 15–20 小時、拖到隔天清晨或盤中才執行，守衛會直接跳過，
# 避免用盤中/過期資料送出報告。workflow_dispatch（手動或 Muse 主動觸發）
# 不受守衛限制。
SCHEDULE_GUARD_START = dt_time(15, 50)
SCHEDULE_GUARD_END = dt_time(17, 30)
TAIPEI_TZ = ZoneInfo("Asia/Taipei")


def should_send_report(event_name, now=None):
    """Decide whether this run may send the Telegram report.

    Returns (allowed, reason). Only `schedule` events are guarded;
    `workflow_dispatch` and local runs are always allowed.
    """
    if event_name != "schedule":
        return True, f"事件 {event_name or 'local'} 不受排程時間守衛限制"
    if now is None:
        now = datetime.now(TAIPEI_TZ)
    now_tw = now.astimezone(TAIPEI_TZ)
    if now_tw.weekday() >= 5:
        return False, (
            f"schedule 事件於台北時間 {now_tw:%Y-%m-%d %H:%M}（週末）執行，"
            "不在週一至週五盤後備援窗口，跳過發送以免過期報告"
        )
    if not (SCHEDULE_GUARD_START <= now_tw.time() <= SCHEDULE_GUARD_END):
        return False, (
            f"schedule 事件於台北時間 {now_tw:%Y-%m-%d %H:%M} 執行，"
            f"不在備援窗口 {SCHEDULE_GUARD_START:%H:%M}–{SCHEDULE_GUARD_END:%H:%M}，"
            "疑似 GitHub 排程延遲，跳過發送以免過期/重複報告"
        )
    return True, f"schedule 事件於台北時間 {now_tw:%Y-%m-%d %H:%M} 執行，位於備援窗口內"


# ==============================================================================
# 💬 Telegram 發送模組
# ==============================================================================
def split_telegram_message(message, max_length=3500):
    """Split a report into Telegram-sized chunks.

    Strategy sections join many stock labels into one very long line, so
    splitting only on newlines can still produce a chunk over Telegram's
    limit. Prefer splitting long lines at ", " between labels, and never
    return a chunk longer than max_length.
    """
    chunks = []
    current = ""

    def flush():
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    for line in message.split("\n"):
        remaining = line
        while True:
            room = max_length - len(current) - 1  # room plus the newline
            if len(remaining) <= room:
                current += remaining + "\n"
                break
            if room <= 0:
                flush()
                continue
            cut = remaining.rfind(", ", 0, room)
            if cut > 0:
                current += remaining[:cut] + ",\n"
                remaining = remaining[cut + 2:]
            else:
                # Hard split as a last resort, backing off so an HTML tag
                # is not cut in half.
                cut = room
                open_tag = remaining.rfind("<", 0, cut)
                close_tag = remaining.rfind(">", 0, cut)
                if open_tag > close_tag and open_tag > 0:
                    cut = open_tag
                current += remaining[:cut] + "\n"
                remaining = remaining[cut:]
            flush()
    flush()
    return chunks


def send_telegram_message(message, max_length=3500):
    bot_token = os.environ.get("TG_BOT_TOKEN")
    chat_id = os.environ.get("TG_CHAT_ID")
    if not bot_token or not chat_id:
        raise RuntimeError("缺少 TG_BOT_TOKEN 或 TG_CHAT_ID，Telegram 報告未送出")

    bot_token = str(bot_token).strip()
    chat_id = str(chat_id).strip()
    if bot_token.lower().startswith("bot"):
        bot_token = bot_token[3:]

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    chunks = split_telegram_message(message, max_length=max_length)

    for idx, chunk in enumerate(chunks):
        payload = {"chat_id": chat_id, "text": chunk, "parse_mode": "HTML"}
        res = requests.post(url, json=payload, timeout=10)
        print(f"📢 TG 發送狀態碼 ({idx+1}/{len(chunks)}): {res.status_code}")
        if res.status_code != 200:
            # Fail the workflow visibly instead of reporting success when
            # the report never reached Telegram.
            raise RuntimeError(
                f"Telegram 發送失敗 ({idx+1}/{len(chunks)})："
                f"HTTP {res.status_code} {res.text[:300]}"
            )
        time.sleep(0.5)
    return True


def format_stock_label(ticker, close_price):
    name_zh = html.escape(DYNAMIC_STOCK_NAMES.get(ticker, ""))
    price_str = f"[{close_price:.1f}元]" if not pd.isna(close_price) else ""
    if name_zh:
        return f"<code>{ticker}</code>(<i>{name_zh}</i>){price_str}"
    return f"<code>{ticker}</code>{price_str}"

# ==============================================================================
# 🚀 主程式
# ==============================================================================
if __name__ == "__main__":
    _allowed, _reason = should_send_report(os.environ.get("GITHUB_EVENT_NAME", ""))
    print(f"🕐 時間守衛：{_reason}")
    if not _allowed:
        print("⏭️ 本次排程執行已跳過，不下載資料、不發送 Telegram 報告。")
        raise SystemExit(0)

    now_tw = pd.Timestamp.now(tz='UTC').tz_convert('Asia/Taipei')
    tw_time_str = now_tw.strftime('%Y-%m-%d %H:%M:%S')

    print("🚀 啟動【台股盤後選股報告｜第一階段改善版】...")
    tech_scan_pool = fetch_all_taiwan_market_tickers()
    if not tech_scan_pool:
        raise SystemExit("無法取得台股名單，程式結束。")

    print("⏳ 步驟 1: 下載加權指數與全市場日K，計算大盤環境、相對強度與日K評分...")
    market_df = yf.download(
        MARKET_TICKER, period="1y", interval="1d", progress=False, auto_adjust=True
    )
    market_regime = evaluate_market_regime(market_df)
    print(
        f"🧭 大盤環境: {market_regime['label']} "
        f"({market_regime['score']}/4)，入選門檻 {market_regime['min_score']} 分，"
        f"最多列出 {market_regime['top_n']} 檔。"
    )

    full_df_daily = yf.download(
        tech_scan_pool, period="1y", interval="1d", progress=False, auto_adjust=True
    )

    metrics_by_ticker = {}
    daily_df_by_ticker = {}
    for ticker in tech_scan_pool:
        try:
            df_d = extract_ticker_df(full_df_daily, ticker)
            metrics = calculate_daily_metrics(df_d)
            if metrics is not None:
                metrics_by_ticker[ticker] = metrics
                daily_df_by_ticker[ticker] = df_d
        except Exception:
            continue

    assign_relative_strength_percentiles(metrics_by_ticker)

    preliminary = []
    for ticker, metrics in metrics_by_ticker.items():
        score_info = score_daily_metrics(metrics)
        metrics.update(score_info)
        liquid_enough = (
            metrics["avg_volume_20"] >= MIN_AVG_VOLUME_20
            and metrics["avg_turnover_20"] >= MIN_AVG_TURNOVER_20
        )
        if (
            liquid_enough
            and metrics["close"] >= metrics["ma60"]
            and not metrics["severe_overheat"]
            and not metrics["distribution_risk"]
            and metrics["base_score"] >= 45
        ):
            preliminary.append((ticker, metrics))

    preliminary.sort(key=lambda item: item[1]["base_score"], reverse=True)
    qualified_tickers = [
        ticker for ticker, _ in preliminary[:MAX_CANDIDATES_FOR_MULTITIMEFRAME]
    ]
    print(
        f"🎯 日K初篩通過 {len(preliminary)} 檔，"
        f"取評分前 {len(qualified_tickers)} 檔進行多週期檢測。"
    )
    # 精準拉回擴大檢測：用已下載的全市場日K先篩池外通過者，
    # 之後只為這些標的補下載月／週K，不必整批擴大下載。
    ma20_extra_tickers = find_ma20_rebound_extra_tickers(
        metrics_by_ticker, daily_df_by_ticker, qualified_tickers
    )
    print(
        f"🎯 精準拉回池外日K通過 {len(ma20_extra_tickers)} 檔，"
        "將補下載月／週K確認長線多頭。"
    )

    set_day, set_60m, set_30m, set_rev = set(), set(), set(), set()
    label_map = {}
    ranked_candidates = []
    strat1_matches, strat2_matches, strat3_matches, strat6_matches = [], [], [], []
    strat7_matches = []  # 精準拉回（trytrytry 收緊版併入）

    if qualified_tickers:
        print("⏳ 步驟 2: 批次下載多週期 K 線資料 (30m, 60m, Weekly, Monthly)...")
        full_df_30m = yf.download(qualified_tickers, period="1mo", interval="30m", progress=False, auto_adjust=True)
        full_df_60m = yf.download(qualified_tickers, period="1mo", interval="60m", progress=False, auto_adjust=True)
        full_df_weekly = yf.download(qualified_tickers, period="2y", interval="1wk", progress=False, auto_adjust=True)
        full_df_monthly = yf.download(qualified_tickers, period="5y", interval="1mo", progress=False, auto_adjust=True)

        print("⏳ 步驟 3: 執行月週長多過濾、短線策略與最終評分...")
        for ticker in qualified_tickers:
            try:
                df_d = daily_df_by_ticker[ticker]
                df_m30 = extract_ticker_df(full_df_30m, ticker)
                df_m60 = extract_ticker_df(full_df_60m, ticker)
                df_w = extract_ticker_df(full_df_weekly, ticker)
                df_m = extract_ticker_df(full_df_monthly, ticker)

                if df_d.empty or df_m30.empty or df_m60.empty or df_w.empty or df_m.empty:
                    continue

                pass_monthly = check_macd_gt_zero_and_kd_above(df_m, min_kd_val=20)
                pass_weekly = check_macd_gt_zero_and_kd_above(df_w, min_kd_val=50)
                if not (pass_monthly and pass_weekly):
                    continue

                metrics = metrics_by_ticker[ticker]
                stock_label = format_stock_label(ticker, metrics["close"])
                label_map[ticker] = stock_label

                resonance_score = 0
                if check_macd_gt_zero_and_kd_above(df_d, min_kd_val=20):
                    set_day.add(ticker)
                    strat1_matches.append(stock_label)
                    resonance_score += 4
                if check_macd_up_and_kd_above(df_m60, min_kd_val=20):
                    set_60m.add(ticker)
                    strat2_matches.append(stock_label)
                    resonance_score += 3
                if check_macd_up_and_kd_above(df_m30, min_kd_val=20):
                    set_30m.add(ticker)
                    strat3_matches.append(stock_label)
                    resonance_score += 2
                if check_short_reversal(df_m, df_w, df_d, df_m60, df_m30):
                    set_rev.add(ticker)
                    strat6_matches.append(stock_label)
                    resonance_score += 1
                # 精準拉回：月/週長多已由上方 pass_monthly/pass_weekly 把關，
                # 流動性/過熱排除已由候選池過濾；此處只加日K檢測與標記，
                # 不改變既有評分與共振分數。
                if check_ma20_rebound(df_d):
                    strat7_matches.append(stock_label)
                    metrics["ma20_rebound"] = True
                    metrics["setup"] = "精準拉回"
                    if "精準拉回MA20" not in metrics["reasons"]:
                        metrics["reasons"].insert(0, "精準拉回MA20")

                final_score = min(100.0, metrics["base_score"] + resonance_score)
                ranked_candidates.append({
                    "ticker": ticker,
                    "label": stock_label,
                    "score": final_score,
                    "resonance_score": resonance_score,
                    "metrics": metrics,
                })
            except Exception:
                continue

    if ma20_extra_tickers:
        # 只補月／週K（精準拉回不需要 30m/60m），確認長線多頭後
        # 加入策略七名單；不進綜合排名，不影響既有評分與門檻。
        extra_df_weekly = yf.download(
            ma20_extra_tickers, period="2y", interval="1wk",
            progress=False, auto_adjust=True,
        )
        extra_df_monthly = yf.download(
            ma20_extra_tickers, period="5y", interval="1mo",
            progress=False, auto_adjust=True,
        )
        for ticker in ma20_extra_tickers:
            try:
                df_w = extract_ticker_df(extra_df_weekly, ticker)
                df_m = extract_ticker_df(extra_df_monthly, ticker)
                if df_w.empty or df_m.empty:
                    continue
                if not (
                    check_macd_gt_zero_and_kd_above(df_m, min_kd_val=20)
                    and check_macd_gt_zero_and_kd_above(df_w, min_kd_val=50)
                ):
                    continue
                metrics = metrics_by_ticker[ticker]
                strat7_matches.append(
                    format_stock_label(ticker, metrics["close"])
                )
                metrics["ma20_rebound"] = True
            except Exception:
                continue

    ranked_candidates.sort(key=lambda item: item["score"], reverse=True)
    selected_candidates = [
        item for item in ranked_candidates
        if item["score"] >= market_regime["min_score"]
    ][:market_regime["top_n"]]
    # 若無標的達門檻，仍列出最接近的5檔供觀察，但明確標示未達門檻。
    display_candidates = selected_candidates or ranked_candidates[:5]

    set4_intersection = set_day & set_60m
    set5_intersection = set_day & set_60m & set_30m
    strat4_matches = [label_map[t] for t in sorted(set4_intersection) if t in label_map]
    strat5_matches = [label_map[t] for t in sorted(set5_intersection) if t in label_map]

    if market_regime["close"] is not None:
        market_line = (
            f"🧭 大盤環境：<b>{market_regime['label']}</b> "
            f"({market_regime['score']}/4)｜指數 {market_regime['close']:.0f}｜"
            f"20日報酬 {market_regime['ret20'] * 100:+.1f}%｜"
            f"入選門檻 {market_regime['min_score']} 分\n"
        )
    else:
        market_line = "🧭 大盤環境：未知（指數資料不足，採中性門檻）\n"

    tw_msg = "🇹🇼 <b>【台股盤後精選策略報告｜第一階段改善版】</b>\n"
    tw_msg += market_line
    tw_msg += (
        "🛡️ <i>基礎過濾：20日均量≥1000張 / 20日均成交額≥3000萬 / 站上季線 / "
        "月K(MACD&gt;0,KD&gt;20) / 週K(MACD&gt;0,KD&gt;50) / 排除嚴重過熱與爆量收低</i>\n"
    )
    tw_msg += f"⏰ 時間: {tw_time_str}\n───────────────────\n\n"

    if selected_candidates:
        tw_msg += f"🏆 <b>【綜合評分前 {len(selected_candidates)} 名】</b>\n"
    elif display_candidates:
        tw_msg += "👀 <b>【未達入選門檻，僅列最接近的觀察標的】</b>\n"
    else:
        tw_msg += "🏆 <b>【綜合評分排名】</b>\n↳ 今日無符合標的。 💤\n"

    for rank, item in enumerate(display_candidates, start=1):
        metrics = item["metrics"]
        reasons = "、".join(metrics["reasons"][:4]) or "綜合條件較佳"
        flags = "、".join(metrics["flags"][:3])
        tw_msg += (
            f"{rank}. {item['label']} <b>{item['score']:.0f}分</b>｜{metrics['setup']}\n"
            f"   RS百分位20/60日 {metrics['rs_pct20']:.0f}/{metrics['rs_pct60']:.0f}｜"
            f"量比 {metrics['volume_ratio']:.1f}｜乖離MA20 {metrics['bias_ma20']:+.1f}%｜"
            f"RSI {metrics['rsi']:.0f}｜ATR {metrics['atr14']:.1f}\n"
            f"   理由：{html.escape(reasons)}"
        )
        if flags:
            tw_msg += f"｜風險：{html.escape(flags)}"
        tw_msg += "\n"
    if display_candidates:
        tw_msg += "\n"

    tw_msg += "🚀 <b>【策略七】精準拉回（月週長多＋MA20有撐站回＋綠柱縮小）</b>\n"
    if market_regime["label"] == "空頭":
        tw_msg += "⚠️ <i>大盤空頭，拉回策略僅供觀察，請嚴控部位與停損</i>\n"
    tw_msg += "↳ " + (", ".join(strat7_matches) if strat7_matches else "今日無符合標的。 💤") + "\n\n"
    tw_msg += "📈 <b>【策略一】日K MACD &gt; 0 & KD &gt; 20</b>\n↳ " + (", ".join(strat1_matches) if strat1_matches else "今日無符合標的。 💤") + "\n\n"
    tw_msg += "📈 <b>【策略二】60分K MACD趨向0軸向上 & KD &gt; 20</b>\n↳ " + (", ".join(strat2_matches) if strat2_matches else "今日無符合標的。 💤") + "\n\n"
    tw_msg += "📈 <b>【策略三】30分K MACD趨向0軸向上 & KD &gt; 20</b>\n↳ " + (", ".join(strat3_matches) if strat3_matches else "今日無符合標的。 💤") + "\n\n"
    tw_msg += "🎯 <b>【策略四】日分時共振 (策略一 ∩ 策略二)</b>\n↳ " + (", ".join(strat4_matches) if strat4_matches else "今日無符合標的。 💤") + "\n\n"
    tw_msg += "🔥 <b>【策略五】全短線極致共振 (策略一 ∩ 策略二 ∩ 策略三)</b>\n↳ " + (", ".join(strat5_matches) if strat5_matches else "今日無符合標的。 💤") + "\n\n"
    tw_msg += "⚡ <b>【策略六】長多短急轉折 (日60k綠柱縮 + 30k跌後反彈)</b>\n↳ " + (", ".join(strat6_matches) if strat6_matches else "今日無符合標的。 💤") + "\n"

    print(tw_msg)
    send_telegram_message(tw_msg)
    print("✅ 第一階段改善版選股報告處理完畢！")
