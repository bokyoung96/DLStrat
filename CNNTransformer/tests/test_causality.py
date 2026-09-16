"""Synthetic fixed-weight causal tests; no vendor data or model training is used."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from stock.cnn.image import Images
from stock.cnn.mean import Mean
from stock.cnn.model import CNN
from stock.core.path import Paths
from stock.data.features import Features
from stock.data.panel import Scaler
from stock.data.read import Market
from stock.data.set import Index, Windows
from stock.data.split import Fold
from stock.mfd.score import MFD
from stock.train.predict import Scores
from stock.transformer.model import Transformer


class CausalityTests(unittest.TestCase):
    cutoff = pd.Timestamp("2026-07-31")
    signals = pd.DatetimeIndex(["2026-06-30", "2026-07-31"])

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def prices(self):
        dates = pd.bdate_range("2019-01-01", "2026-08-31")
        t = np.arange(len(dates))[:, None]
        a = np.arange(6)[None, :]
        close = pd.DataFrame(
            100 + t * (0.015 + a * 0.005) + np.sin(t / (3 + a)) * 2,
            index=dates,
            columns=list("ABCDEF"),
        )
        volume = pd.DataFrame(
            1000 + a * 80 + 50 * np.cos(t / (7 + a)), index=dates, columns=close.columns
        )
        return dict(
            close=close,
            open=close - 0.2,
            high=close + 1,
            low=close - 1,
            vol=volume,
            mcap=close * 1000000,
        )

    def variants(self):
        price = self.prices()
        changed = {key: frame.copy() for key, frame in price.items()}
        for frame in changed.values():
            frame.loc[frame.index > self.cutoff] *= 1000
        truncated = {
            key: frame.loc[: self.cutoff].copy() for key, frame in price.items()
        }
        return price, changed, truncated

    def test_cnn_5_20_60_inputs_probabilities_and_mean_ignore_future(self):
        variants = self.variants()
        probabilities = [{}, {}, {}]
        for window in (5, 20, 60):
            torch.manual_seed(100 + window)
            model = CNN(window).eval()
            baseline_images = None
            for version, price in enumerate(variants):
                close = price["close"]
                eligible = Index.make(
                    close,
                    close > 0,
                    np.ones(close.shape, bool),
                    2 * window - 1,
                    60,
                    labeled=False,
                )
                chosen = eligible.select(
                    np.isin(eligible.dates[eligible.ends], self.signals)
                )
                self.assertEqual(len(chosen), 12)
                self.assertIn(self.cutoff, chosen.dates[chosen.ends])
                images = []
                for end, col in zip(chosen.ends, chosen.cols):
                    history = pd.DataFrame(
                        {
                            ("volume" if key == "vol" else key): frame.iloc[
                                end + 1 - (2 * window - 1) : end + 1, col
                            ]
                            for key, frame in price.items()
                            if key != "mcap"
                        }
                    )
                    self.assertLessEqual(history.index.max(), self.cutoff)
                    images.append(Images().render(history, window))
                images = np.stack(images)
                if baseline_images is None:
                    baseline_images = images
                else:
                    np.testing.assert_array_equal(images, baseline_images)
                dataset = TensorDataset(
                    torch.from_numpy(images.astype(np.float32)).unsqueeze(1),
                    torch.zeros(len(images), dtype=torch.long),
                )
                values = Scores(model, "cpu", batch=12).predict(dataset)["full"]
                probabilities[version][window] = Scores.frame(chosen, values)
            for version in (1, 2):
                pd.testing.assert_frame_equal(
                    probabilities[0][window], probabilities[version][window]
                )
        for version in (1, 2):
            pd.testing.assert_frame_equal(
                Mean.combine(probabilities[0]), Mean.combine(probabilities[version])
            )

    def snapshot(self, root, price):
        root.mkdir()
        (root / "features").mkdir()
        frame = pd.concat(price, axis=1)
        frame.columns = frame.columns.map(str)
        frame.to_parquet(root / "price.parquet")
        Features().build(price, price["close"]).to_parquet(
            root / "features/features_price.parquet"
        )
        (price["close"] > 0).to_parquet(root / "universe_k200.parquet")
        price["close"].to_csv(root / "raw_close.csv")
        return Market(Paths(root, root / "out")).panel()

    def test_transformer_features_scaler_probabilities_and_mfd_ignore_future(self):
        torch.manual_seed(42)
        model = Transformer(43, d_model=64, n_layers=1, d_ff=128, max_len=160).eval()
        variants = self.variants()
        with tempfile.TemporaryDirectory() as temp:
            panels = [
                self.snapshot(Path(temp) / str(i), price)
                for i, price in enumerate(variants)
            ]
            scaler = Scaler.fit(panels[0], Fold(2026).fit_mask(panels[0].dates))
            baseline_inputs = baseline_frames = baseline_mfd = None
            for price, panel in zip(variants, panels):
                prefix = panel.dates <= self.cutoff
                np.testing.assert_array_equal(
                    panel.values[prefix],
                    panels[0].values[panels[0].dates <= self.cutoff],
                )
                candidate_scaler = Scaler.fit(panel, Fold(2026).fit_mask(panel.dates))
                np.testing.assert_array_equal(candidate_scaler.mean, scaler.mean)
                np.testing.assert_array_equal(candidate_scaler.scale, scaler.scale)
                index = Index.make(
                    price["close"],
                    price["close"] > 0,
                    panel.valid,
                    60,
                    60,
                    labeled=False,
                )
                chosen = index.select(np.isin(index.dates[index.ends], self.signals))
                self.assertEqual(len(chosen), 12)
                dataset = Windows(scaler.transform(panel), chosen, 60)
                inputs = np.stack([dataset[i][0].numpy() for i in range(len(dataset))])
                if baseline_inputs is None:
                    baseline_inputs = inputs
                else:
                    np.testing.assert_array_equal(inputs, baseline_inputs)
                frames = {
                    key: Scores.frame(chosen, values)
                    for key, values in Scores(model, "cpu", batch=12)
                    .predict(dataset, views=True)
                    .items()
                }
                mfd = MFD(keep=0.8).compute(frames, price["close"] > 0)
                self.assertTrue(mfd["final"].notna().any().any())
                if baseline_frames is None:
                    baseline_frames, baseline_mfd = frames, mfd
                else:
                    for key in frames:
                        pd.testing.assert_frame_equal(frames[key], baseline_frames[key])
                    for key in mfd:
                        pd.testing.assert_frame_equal(mfd[key], baseline_mfd[key])

    def test_all_horizons_purge_labels_but_inference_needs_no_future_rows(self):
        close = self.prices()["close"]
        fold = Fold(2026)
        start, cut, stop = fold.bounds(close.index)
        truncated = close.loc[: self.cutoff]
        for horizon in (5, 20, 60):
            ends = np.arange(len(close) - horizon)
            train, valid, test = fold.masks(close.index, ends, horizon)
            self.assertTrue(train.any() and valid.any() and test.any())
            self.assertTrue((close.index[ends[train]] >= start).all())
            self.assertTrue((close.index[ends[train] + horizon] < cut).all())
            self.assertTrue((close.index[ends[valid]] >= cut).all())
            self.assertTrue((close.index[ends[valid] + horizon] < stop).all())
            for window in (5, 20, 60):
                index = Index.make(
                    truncated,
                    truncated > 0,
                    np.ones(truncated.shape, bool),
                    2 * window - 1,
                    horizon,
                    labeled=False,
                )
                self.assertEqual(index.dates[index.ends].max(), self.cutoff)
                self.assertTrue((index.labels == -1).all())


if __name__ == "__main__":
    unittest.main()
