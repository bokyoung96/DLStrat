import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stock.cnn.image import Images
from stock.core.conf import Config
from stock.core.path import Data
from stock.data.cache import Cache
from stock.data.update import Refresh
from stock.mfd.score import MFD


class StabilityTests(unittest.TestCase):
    def test_flat_charts_preserve_valid_samples_for_all_windows(self):
        for window, height in ((5, 32), (20, 64), (60, 96)):
            frame = pd.DataFrame(
                100.0,
                index=range(2 * window - 1),
                columns=["open", "high", "low", "close", "volume"],
            )
            for volume in (0.0, 100.0):
                frame["volume"] = volume
                image = Images().render(frame, window)
                self.assertEqual(image.shape, (height, 3 * window))
                self.assertTrue(image.any())
                price_pixels = image[: height - height // 5 - 1]
                self.assertEqual(np.count_nonzero(price_pixels.any(axis=1)), 1)

    def test_mfd_requires_complete_views_before_any_rank(self):
        full = pd.DataFrame([[0.1, 0.5, 0.9]], columns=list("ABC"))
        views = {key: full.copy() for key in MFD.views}
        views["tech"].loc[0, "A"] = np.nan
        actual = MFD(keep=1).compute(views)
        expected = MFD(keep=1).compute(
            {key: value[["B", "C"]] for key, value in views.items()}
        )
        for key in actual:
            self.assertTrue(np.isnan(actual[key].loc[0, "A"]))
            pd.testing.assert_frame_equal(actual[key][["B", "C"]], expected[key])

    def test_mfd_rejects_out_of_range_probability(self):
        for value in (-0.1, 1.1):
            views = {key: pd.DataFrame([[0.5]]) for key in MFD.views}
            views["liq"].iloc[0, 0] = value
            with self.assertRaisesRegex(ValueError, "probabilit"):
                MFD().compute(views)

    def test_bom_config_activation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "config.json"
            config.write_text(
                json.dumps({"data": "before", "model": "cnn"}), encoding="utf-8-sig"
            )
            Refresh.activate(config, root / "data")
            self.assertEqual(json.loads(config.read_text())["data"], "data")

    def test_packaged_config_activation_keeps_project_relative_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "configs"
            folder.mkdir()
            config = folder / "config.json"
            config.write_text(
                json.dumps({"data": "before", "out": "out"}), encoding="utf-8-sig"
            )
            Refresh.activate(config, root / "input" / "data")
            updated = json.loads(config.read_text())
            self.assertEqual(updated["data"], "input/data")
            self.assertEqual(
                Config.load(config).paths.data, (root / "input" / "data").resolve()
            )

    def test_bom_config_activation_normalizes_target_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            alias = root.parent / f"{root.name}-alias"
            try:
                alias.symlink_to(root, target_is_directory=True)
            except OSError:
                self.skipTest("Creating Windows symlinks requires privileges")
            self.addCleanup(alias.unlink, missing_ok=True)
            config = root / "config.json"
            config.write_text(json.dumps({"data": "before"}), encoding="utf-8-sig")
            Refresh.activate(config, alias / "data")
            self.assertEqual(json.loads(config.read_text())["data"], "data")

    def test_cache_rejects_source_changed_during_render(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(cnn_window=5, _base=Path(temp))
            cache = Cache(cfg)
            dates = pd.bdate_range("2026-01-01", periods=10)
            close = pd.DataFrame(np.arange(10) + 100.0, index=dates, columns=["A"])
            universe = close > 0

            def read(kind, field=None, assets=None):
                return universe if kind is Data.UNIVERSE else close

            with patch.object(
                cache, "signature", side_effect=["before", "after"]
            ), patch("stock.data.cache.Market") as market:
                market.return_value.frame.side_effect = read
                market.return_value.universe.return_value = universe
                with self.assertRaisesRegex(ValueError, "changed"):
                    cache.build()
            self.assertFalse((cache.root / "info.json").exists())
            self.assertFalse((cache.root / "images.npy").exists())


if __name__ == "__main__":
    unittest.main()
