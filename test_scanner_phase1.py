import sys
import types
import unittest

import numpy as np
import pandas as pd

# 本機測試環境不一定安裝 yfinance；評分函數本身不需要它。
sys.modules.setdefault("yfinance", types.ModuleType("yfinance"))
import scanner


def make_ohlcv(closes, volumes=None):
    closes = np.asarray(closes, dtype=float)
    index = pd.bdate_range("2025-01-01", periods=len(closes))
    if volumes is None:
        volumes = np.full(len(closes), 2_000_000.0)
    return pd.DataFrame(
        {
            "Open": closes * 0.995,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.asarray(volumes, dtype=float),
        },
        index=index,
    )


class PhaseOneTests(unittest.TestCase):
    def test_market_regime_bullish(self):
        closes = np.linspace(20_000, 24_000, 120)
        regime = scanner.evaluate_market_regime(make_ohlcv(closes))
        self.assertEqual(regime["label"], "多頭")
        self.assertEqual(regime["min_score"], 60)

    def test_market_regime_bearish_is_stricter(self):
        closes = np.linspace(24_000, 20_000, 120)
        regime = scanner.evaluate_market_regime(make_ohlcv(closes))
        self.assertEqual(regime["label"], "空頭")
        self.assertGreater(regime["min_score"], 60)
        self.assertLess(regime["top_n"], 20)

    def test_relative_strength_percentiles(self):
        metrics = {
            "A.TW": {"ret20": 0.20, "ret60": 0.30},
            "B.TW": {"ret20": 0.05, "ret60": 0.10},
            "C.TW": {"ret20": -0.05, "ret60": -0.10},
        }
        scanner.assign_relative_strength_percentiles(metrics)
        self.assertEqual(metrics["A.TW"]["rs_pct20"], 100)
        self.assertLess(metrics["C.TW"]["rs_pct60"], metrics["B.TW"]["rs_pct60"])

    def test_strong_breakout_scores_higher_than_weak_stock(self):
        strong_closes = np.concatenate([
            np.linspace(80, 100, 119),
            [103],
        ])
        strong_volumes = np.full(120, 2_000_000.0)
        strong_volumes[-1] = 4_000_000
        strong = scanner.calculate_daily_metrics(
            make_ohlcv(strong_closes, strong_volumes)
        )
        strong["rs_pct20"] = 95
        strong["rs_pct60"] = 95

        weak_closes = np.linspace(100, 90, 120)
        weak = scanner.calculate_daily_metrics(make_ohlcv(weak_closes))
        weak["rs_pct20"] = 10
        weak["rs_pct60"] = 10

        self.assertEqual(strong["setup"], "突破型")
        self.assertGreater(
            scanner.score_daily_metrics(strong)["base_score"],
            scanner.score_daily_metrics(weak)["base_score"],
        )

    def test_severe_overheat_is_flagged(self):
        closes = np.concatenate([
            np.linspace(90, 100, 110),
            np.linspace(102, 135, 10),
        ])
        metrics = scanner.calculate_daily_metrics(make_ohlcv(closes))
        self.assertTrue(metrics["severe_overheat"])
        self.assertEqual(metrics["setup"], "過熱觀察")

    def test_distribution_risk_is_flagged(self):
        closes = np.linspace(80, 100, 120)
        df = make_ohlcv(closes)
        df.iloc[-1, df.columns.get_loc("Open")] = 105
        df.iloc[-1, df.columns.get_loc("High")] = 106
        df.iloc[-1, df.columns.get_loc("Low")] = 99
        df.iloc[-1, df.columns.get_loc("Close")] = 100
        df.iloc[-1, df.columns.get_loc("Volume")] = 8_000_000
        metrics = scanner.calculate_daily_metrics(df)
        self.assertTrue(metrics["distribution_risk"])

    def test_extract_ticker_from_multiindex(self):
        dates = pd.bdate_range("2025-01-01", periods=3)
        columns = pd.MultiIndex.from_product(
            [["Open", "High", "Low", "Close", "Volume"], ["2330.TW", "2317.TW"]]
        )
        full = pd.DataFrame(1.0, index=dates, columns=columns)
        extracted = scanner.extract_ticker_df(full, "2330.TW")
        self.assertEqual(list(extracted.columns), ["Open", "High", "Low", "Close", "Volume"])
        self.assertEqual(len(extracted), 3)


if __name__ == "__main__":
    unittest.main()
