import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class CoreTest(unittest.TestCase):
    def test_paths_are_relative_to_config_not_working_directory(self):
        from stock.core.conf import Config
        from stock.core.path import Data

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"data": "./input", "out": "./out"}))
            cfg = Config.load(path)
            self.assertEqual(
                cfg.paths.file(Data.PRICE), Path(tmp).resolve() / "input" / "price.parquet"
            )

    def test_packaged_configs_keep_project_root_paths_and_state(self):
        from stock.core.conf import Config

        root = Path(__file__).resolve().parents[1]
        for name in ("config", "cnn", "cnn_mean", "transformer", "mfd"):
            cfg = Config.load(root / "configs" / f"{name}.json")
            self.assertEqual(cfg.paths.data, root / "input" / "data")
            self.assertEqual(cfg.paths.out, root / "out")
            self.assertEqual(cfg.training_universe, "kospi")
            self.assertTrue(cfg.tag.endswith("_kospi"))
            self.assertNotIn("_base", cfg.state())

    def test_config_rejects_invalid_model_and_window(self):
        from stock.core.conf import Config

        for values in (
            {"model": "fusion"},
            {"cnn_window": 7},
            {"horizon": 0},
            {"training_universe": "kosdaq"},
        ):
            with self.assertRaises(ValueError):
                Config(**values)

    def test_training_universe_defaults_to_legacy_k200_tag(self):
        from stock.core.conf import Config

        cfg = Config(model="cnn", cnn_window=20, horizon=20)
        self.assertEqual(cfg.training_universe, "kospi200")
        self.assertEqual(cfg.tag, "cnn_20_20")
        self.assertEqual(
            Config(model="cnn", cnn_window=20, horizon=20, training_universe="kospi").tag,
            "cnn_20_20_kospi",
        )

    def test_old_checkpoint_cost_fields_are_ignored_only_for_checkpoints(self):
        from stock.core.conf import Config

        saved = Config().state()
        saved.update(step=20, lag=0, buy_bps=10, sell_bps=20)
        cfg = Config.from_checkpoint(saved)
        self.assertNotIn("lag", cfg.state())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.json"
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "Unknown config"):
                Config.load(path)

    def test_fold_purges_labels_at_each_boundary(self):
        from stock.data.split import Fold

        dates = pd.bdate_range("2019-01-01", "2024-12-31")
        fold = Fold(2024, 5, 0.2)
        end = np.arange(len(dates) - 20)
        train, valid, test = fold.masks(dates, end, 20)
        self.assertTrue(train.any() and valid.any() and test.any())
        self.assertTrue((dates[end[train] + 20] < fold.bounds(dates)[1]).all())
        self.assertTrue((dates[end[valid] + 20] < pd.Timestamp("2024-01-01")).all())
        self.assertFalse((train & valid | train & test | valid & test).any())

    def test_fold_does_not_select_last_training_year_as_test(self):
        from stock.data.split import Fold

        dates = pd.bdate_range("2019-01-01", "2025-01-31")
        ends = np.arange(len(dates) - 5)
        _, _, test = Fold(2024, 5, 0.2).masks(dates, ends, 5)
        self.assertTrue((dates[ends[test]].year == 2024).all())
        self.assertTrue((dates[ends[test] + 5].year == 2024).all())


if __name__ == "__main__":
    unittest.main()
