import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from stock.backtest.conf import BacktestConfig
from stock.backtest.job import Job
from stock.backtest.source import Source
from stock.cnn.mean import Mean
from stock.core.conf import Config
from stock.run import main
from stock.tests import test_backtest_job
from stock.tests.support import score_info


class SourceTests(unittest.TestCase):
    def save(self, cfg, year, frame):
        path = Source.path(cfg, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
        if (cfg._base / "input").exists():
            score_info(
                path, frame, cfg._base / "input", cfg.model, cfg.window, cfg.horizon
            )
            return path
        path.with_name("info.json").write_text(
            json.dumps(
                {
                    "schema": 2,
                    "model": cfg.model,
                    "window": cfg.window,
                    "horizon": cfg.horizon,
                    "test_start": f"{year}-01-01",
                    "data_hashes": {"PRICE": "a" * 64},
                    "checkpoint_hash": "b" * 64,
                    "training_label_policy": "observed_outcomes",
                }
            )
        )
        return path

    def test_model_selection_and_years(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model in ("cnn", "transformer", "mfd"):
                cfg = Config(model=model, years=(2024, 2025), _base=root)
                (root / f"{model}.json").write_text(json.dumps(cfg.state()))
                for year in cfg.years:
                    self.save(
                        cfg,
                        year,
                        pd.DataFrame(
                            {"A": [0.3]}, index=pd.to_datetime([f"{year}-01-10"])
                        ),
                    )
                result = Source(BacktestConfig(model=model, _base=root)).load()
                self.assertEqual(list(result.index.year), [2024, 2025])

    def test_model_config_can_live_in_configs_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(model="transformer", years=(2025,), _base=root)
            folder = root / "configs"
            folder.mkdir()
            (folder / "transformer.json").write_text(json.dumps(cfg.state()))
            frame = pd.DataFrame({"A": [0.3]}, index=pd.to_datetime(["2025-01-10"]))
            self.save(cfg, 2025, frame)
            result = Source(BacktestConfig(model="transformer", _base=root)).load()
            pd.testing.assert_frame_equal(result, frame)

    def test_mean_selected_in_json_runs_backtest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_backtest_job.BacktestJobTests().fixture(root)
            base = pd.read_parquet(root / "scores.parquet")
            cfg = Config(model="cnn_mean", years=(2025,), _base=root)
            (root / "cnn_mean.json").write_text(json.dumps(cfg.state()))
            for window, offset in ((5, 0), (20, 0.05), (60, 0.1)):
                self.save(
                    replace(cfg, model="cnn", cnn_window=window), 2025, base + offset
                )
            settings = {
                "model": "cnn_mean",
                "data": "input",
                "rebalance": "week_end",
                "lag": 0,
            }
            path = root / "backtest.json"
            path.write_text(json.dumps(settings))
            backtest_cfg = BacktestConfig.load(path)
            source = Source(backtest_cfg)
            pd.testing.assert_frame_equal(source.load(), base + 0.05)
            self.assertEqual(len(source.files), 6)
            result = Job(backtest_cfg).run()
            info = json.loads((result / "info.json").read_text())
            self.assertEqual(info["model"], "cnn_mean")
            self.assertEqual(len(info["sources"]), 6)
            self.assertTrue((result / "scores.parquet").exists())
            with self.assertRaises(FileExistsError):
                Job(backtest_cfg).run()

    def test_mismatch_and_missing_component_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(model="cnn_mean", years=(2025,), _base=root)
            (root / "cnn_mean.json").write_text(json.dumps(cfg.state()))
            frame = pd.DataFrame({"A": [0.3]}, index=pd.to_datetime(["2025-01-10"]))
            path = self.save(replace(cfg, model="cnn", cnn_window=5), 2025, frame)
            with self.assertRaisesRegex(FileNotFoundError, "Missing saved scores"):
                Source(BacktestConfig(model="cnn_mean", _base=root)).load()
            with self.assertRaisesRegex(ValueError, "model"):
                Source(BacktestConfig(model="transformer", _base=root)).load(path)

    def test_out_of_range_year_is_not_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(years=(2025, 2026), _base=root)
            (root / "transformer.json").write_text(json.dumps(cfg.state()))
            frame = pd.DataFrame({"A": [0.3]}, index=pd.to_datetime(["2025-01-10"]))
            self.save(cfg, 2025, frame)
            source = Source(BacktestConfig(end="2025-12-31", _base=root))
            pd.testing.assert_frame_equal(source.load(), frame)
            with self.assertRaisesRegex(ValueError, "No configured"):
                Source(BacktestConfig(start="2027-01-01", _base=root)).load()

    def test_cli_mean_routes_and_backtest_override(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(tmp)
            cfg = Config(model="cnn_mean", years=(2025,), _base=root)
            file = root / "cnn_mean.json"
            file.write_text(json.dumps(cfg.state()))
            with patch("stock.cnn.mean.Mean") as mean:
                mean.return_value.images.return_value = []
                mean.return_value.train.return_value = []
                mean.return_value.score.return_value = root / "full.parquet"
                for command in ("images", "train", "score"):
                    self.assertEqual(main([command, "--config", str(file)]), 0)
                mean.return_value.images.assert_called_once()
                mean.return_value.train.assert_called_once()
                mean.return_value.score.assert_called_once_with(2025, latest=False)
            backtest = root / "backtest.json"
            backtest.write_text("{}")
            with patch("stock.backtest.job.Job") as job:
                main(["backtest", "--config", str(backtest), "--model", "cnn_mean"])
                self.assertEqual(job.call_args.args[0].model, "cnn_mean")

    def test_missing_future_and_inconsistent_provenance_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(model="cnn_mean", years=(2025,), _base=root)
            (root / "cnn_mean.json").write_text(json.dumps(cfg.state()))
            frame = pd.DataFrame({"A": [0.3]}, index=pd.to_datetime(["2025-01-10"]))
            files = [
                self.save(replace(cfg, model="cnn", cnn_window=w), 2025, frame)
                for w in Mean.windows
            ]
            manifest = files[-1].with_name("info.json")
            good = json.loads(manifest.read_text())
            for changes, error in (
                ({"test_start": "2025-02-01"}, "cutoff"),
                ({"data_hashes": {"PRICE": "c" * 64}}, "snapshot"),
                ({"window": 20}, "window"),
            ):
                manifest.write_text(json.dumps({**good, **changes}))
                with self.assertRaisesRegex(ValueError, error):
                    Source(BacktestConfig(model="cnn_mean", _base=root)).load()
            manifest.unlink()
            with self.assertRaisesRegex(ValueError, "manifest"):
                Source(BacktestConfig(model="cnn_mean", _base=root)).load()


if __name__ == "__main__":
    unittest.main()
