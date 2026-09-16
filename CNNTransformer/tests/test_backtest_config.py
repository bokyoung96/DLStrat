import json
import tempfile
import unittest
from pathlib import Path

from stock.backtest.conf import BacktestConfig


class BacktestConfigTests(unittest.TestCase):
    def test_explicit_execution_and_universe(self):
        cfg = BacktestConfig(execution="actual", universe="kospi200")
        self.assertEqual(cfg.state()["universe"], "kospi200")
        self.assertEqual(cfg.state()["execution"], "actual")
        for universe in ("kospi200", "kospi", "all"):
            self.assertEqual(BacktestConfig(universe=universe).universe, universe)
        for values in ({"universe": "unknown"}, {"universe": None}, {"execution": "ignore_volume"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                BacktestConfig(**values)

    def test_dates_are_strict_and_ordered(self):
        cfg = BacktestConfig(start="2024-02-29", end="2025-01-01", lag=0)
        self.assertEqual(cfg.lag, 0)
        self.assertIsNone(BacktestConfig().start)
        for value in ("2025-02-29", "2024-2-01", "2024-01-01T00:00:00", "", 2024, True):
            for key in ("start", "end"):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    BacktestConfig(**{key: value})
        with self.assertRaises(ValueError):
            BacktestConfig(start="2025-01-02", end="2025-01-01")

    def test_trading_parameters_reject_invalid_types_and_values(self):
        for key, values in {
            "step": (0, -1, 1.5, True, "20", None),
            "lag": (-1, 1.5, False, "1", None),
            "buy_bps": (-1, 10000, float("nan"), float("inf"), True, "3", None),
            "sell_bps": (-1, 10000, float("nan"), float("inf"), False, "3", None),
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    BacktestConfig(**{key: value})
        self.assertEqual(BacktestConfig(buy_bps=3, sell_bps=9.5).sell_bps, 9.5)

    def test_bom_and_paths_are_relative_to_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            file = folder / "backtest.json"
            file.write_text(json.dumps({"scores": "scores.csv"}), encoding="utf-8-sig")
            cfg = BacktestConfig.load(file)
            self.assertEqual(cfg.paths.data, (folder / "input/data").resolve())
            self.assertEqual(cfg.paths.out, (folder / "out").resolve())
            self.assertEqual(cfg.score_path(), (folder / "scores.csv").resolve())
            self.assertEqual(
                cfg.score_path("cli.csv"), (Path.cwd() / "cli.csv").resolve()
            )
            self.assertNotIn("_base", cfg.state())

    def test_packaged_backtest_config_keeps_project_root_paths(self):
        root = Path(__file__).resolve().parents[1]
        cfg = BacktestConfig.load(root / "configs" / "backtest.json")
        self.assertEqual(cfg.paths.data, root / "input" / "data")
        self.assertEqual(cfg.paths.out, root / "out")
        self.assertNotIn("_base", cfg.state())

    def test_missing_scores_requires_input(self):
        with self.assertRaises(ValueError):
            BacktestConfig().score_path()
        with self.assertRaises(ValueError):
            BacktestConfig(scores="")

    def test_unknown_keys_and_nonobject_json_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "backtest.json"
            for raw in (
                {"model": "unknown"},
                {"epochs": 10},
                {"_base": "other"},
                [],
                None,
            ):
                file.write_text(json.dumps(raw), encoding="utf-8")
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    BacktestConfig.load(file)

    def test_supported_models_are_selectable(self):
        for model in ("cnn", "cnn_mean", "transformer", "mfd"):
            self.assertEqual(BacktestConfig(model=model).model, model)


if __name__ == "__main__":
    unittest.main()
