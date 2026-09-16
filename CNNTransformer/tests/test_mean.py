import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stock.cnn.mean import Mean
from stock.core.conf import Config


class MeanTests(unittest.TestCase):
    def test_provenance_rejects_other_training_label_policies(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full.parquet"
            frame = self.frames()[20]
            for policy in (None, "complete_outcomes", "unknown"):
                with self.subTest(policy=policy):
                    self.manifest(path, 20, training_label_policy=policy)
                    with self.assertRaisesRegex(ValueError, "training label policy"):
                        Mean.provenance(path, frame, "cnn", window=20, horizon=20)
            self.manifest(path, 20)
            info = Mean.provenance(path, frame, "cnn", window=20, horizon=20)
            self.assertEqual(info["training_label_policy"], "observed_outcomes")

    def manifest(self, path, window, **changes):
        info = {
            "schema": 2,
            "model": "cnn",
            "window": window,
            "horizon": 20,
            "test_start": "2025-01-01",
            "data_hashes": {"PRICE": "a" * 64},
            "checkpoint_hash": "b" * 64,
            "training_label_policy": "observed_outcomes",
        }
        path.with_name("info.json").write_text(json.dumps({**info, **changes}))

    def frames(self):
        dates = pd.date_range("2025-01-01", periods=2)
        return {
            window: pd.DataFrame(value, index=dates, columns=["A", "B"])
            for window, value in ((5, 0.2), (20, 0.5), (60, 0.8))
        }

    def test_equal_probability_average(self):
        result = Mean.combine(self.frames())
        np.testing.assert_allclose(result, 0.5)

    def test_outer_alignment_requires_every_vote(self):
        frames = self.frames()
        frames[5].loc[pd.Timestamp("2025-01-03"), "C"] = 0.9
        frames[20].loc[pd.Timestamp("2025-01-01"), "A"] = np.nan
        frames[60] = frames[60].iloc[::-1, ::-1]
        result = Mean.combine(frames)
        self.assertEqual(list(result.columns), ["A", "B", "C"])
        self.assertTrue(result.index.is_monotonic_increasing)
        self.assertTrue(np.isnan(result.loc["2025-01-01", "A"]))
        self.assertTrue(result.loc["2025-01-03"].isna().all())
        self.assertAlmostEqual(result.loc["2025-01-02", "B"], 0.5)

    def test_missing_window_or_no_complete_votes(self):
        frames = self.frames()
        del frames[60]
        with self.assertRaisesRegex(ValueError, "exactly"):
            Mean.combine(frames)
        frames = self.frames()
        frames[60][:] = np.nan
        with self.assertRaisesRegex(ValueError, "all three"):
            Mean.combine(frames)

    def test_invalid_probabilities(self):
        for invalid in (-0.1, 1.1, np.inf, -np.inf):
            with self.subTest(invalid=invalid):
                frames = self.frames()
                frames[5].iloc[0, 0] = invalid
                with self.assertRaises(ValueError):
                    Mean.combine(frames)
        frames = self.frames()
        frames[5] = frames[5].astype(str)
        with self.assertRaisesRegex(ValueError, "numeric"):
            Mean.combine(frames)

    def test_invalid_axes(self):
        for kind in ("duplicate_dates", "nat", "duplicate_assets", "non_dates"):
            frames = self.frames()
            if kind == "duplicate_dates":
                frames[5].index = pd.DatetimeIndex(["2025-01-01"] * 2)
            elif kind == "nat":
                frames[5].index = pd.DatetimeIndex(["2025-01-01", pd.NaT])
            elif kind == "duplicate_assets":
                frames[5].columns = ["A", "A"]
            else:
                frames[5].index = [1, 2]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                Mean.combine(frames)

    def test_reuses_saved_scores_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(model="cnn", out="out", _base=Path(temp))
            for window, frame in self.frames().items():
                member = replace(cfg, cnn_window=window)
                path = member.paths.run(member.tag) / "2025" / "scores" / "cnn"
                path.mkdir(parents=True)
                frame.to_parquet(path / "full.parquet")
                self.manifest(path / "full.parquet", window)
            with patch("stock.train.run.Run.score") as score:
                result = Mean(cfg).score(2025)
                score.assert_not_called()
            np.testing.assert_allclose(pd.read_parquet(result), 0.5)
            info = json.loads(result.with_name("info.json").read_text())
            self.assertEqual(info["windows"], [5, 20, 60])
            self.assertTrue(all(v["reused"] for v in info["sources"].values()))
            self.assertTrue(
                all(len(v["sha256"]) == 64 for v in info["sources"].values())
            )
            with self.assertRaises(FileExistsError):
                Mean(cfg).score(2025)

    def test_orchestration_keeps_horizon_and_visits_each_window(self):
        cfg = Config(model="cnn", horizon=5)
        with patch("stock.data.cache.Cache") as cache:
            cache.return_value.build.return_value = Path("images")
            self.assertEqual(len(Mean(cfg).images()), 3)
            self.assertEqual(
                [call.args[0].cnn_window for call in cache.call_args_list],
                [5, 20, 60],
            )
            self.assertTrue(
                all(call.args[0].horizon == 5 for call in cache.call_args_list)
            )
        with patch("stock.train.run.Run") as run:
            run.return_value.train.return_value = [Path("model.pt")]
            self.assertEqual(len(Mean(cfg).train()), 3)
            self.assertEqual(
                [call.args[0].cnn_window for call in run.call_args_list],
                [5, 20, 60],
            )
            self.assertTrue(
                all(call.args[0].horizon == 5 for call in run.call_args_list)
            )

    def test_generates_missing_member_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(model="cnn", out="out", _base=Path(temp))
            frames = self.frames()

            def generate(instance, year, *, latest):
                self.assertEqual(year, 2025)
                self.assertFalse(latest)
                path = instance.root / str(year) / "scores" / "cnn" / "full.parquet"
                path.parent.mkdir(parents=True)
                frames[instance.cfg.cnn_window].to_parquet(path)
                self.manifest(path, instance.cfg.cnn_window)
                return path

            with patch(
                "stock.train.run.Run.score", autospec=True, side_effect=generate
            ) as score:
                path = Mean(cfg).score(2025)
                self.assertEqual(score.call_count, 3)
            np.testing.assert_allclose(pd.read_parquet(path), 0.5)

    def test_reused_mixed_snapshots_fail_before_mean_save(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(model="cnn", out="out", _base=Path(temp))
            for window, frame in self.frames().items():
                member = replace(cfg, cnn_window=window)
                path = (
                    member.paths.run(member.tag)
                    / "2025"
                    / "scores"
                    / "cnn"
                    / "full.parquet"
                )
                path.parent.mkdir(parents=True)
                frame.to_parquet(path)
                self.manifest(
                    path,
                    window,
                    data_hashes={"PRICE": ("c" if window == 60 else "a") * 64},
                )
            with self.assertRaisesRegex(ValueError, "snapshot"):
                Mean(cfg).score(2025)
            self.assertFalse(
                (cfg.paths.out / "cnn_mean_20" / "2025" / "scores").exists()
            )

    def test_failed_mean_save_leaves_no_partial_result_and_can_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(model="cnn", out="out", _base=Path(temp))
            for window, frame in self.frames().items():
                member = replace(cfg, cnn_window=window)
                path = (
                    member.paths.run(member.tag)
                    / "2025"
                    / "scores"
                    / "cnn"
                    / "full.parquet"
                )
                path.parent.mkdir(parents=True)
                frame.to_parquet(path)
                self.manifest(path, window)
            with patch.object(
                pd.DataFrame, "to_parquet", side_effect=OSError("disk failure")
            ):
                with self.assertRaisesRegex(OSError, "disk failure"):
                    Mean(cfg).score(2025)
            target = cfg.paths.out / "cnn_mean_20" / "2025" / "scores" / "cnn_mean"
            self.assertFalse(target.exists())
            self.assertTrue(Mean(cfg).score(2025).is_file())


if __name__ == "__main__":
    unittest.main()
