import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stock.pipeline import Pipeline, parse_years, select_models
from stock.core.log import session_log


class PipelineTests(unittest.TestCase):
    def test_policy_change_reuses_images_but_not_old_training_receipts(self):
        import hashlib
        from unittest.mock import MagicMock
        from stock.core.conf import Config

        for name in ("images/20", "train/cnn_20_20/2020"):
            with self.subTest(stage=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                cfg = Config(_base=root)
                artifact = root / "out/model.pt"
                artifact.parent.mkdir()
                artifact.write_bytes(b"fixture")
                identity = {"version": 1, "step": name, "config": cfg.state(), "data": {}}
                key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                folder = root / "out/pipeline"
                folder.mkdir()
                (folder / f"{key}.json").write_text(json.dumps({
                    "outputs": ["model.pt"],
                    "files": {"model.pt": hashlib.sha256(b"fixture").hexdigest()},
                }))
                job = Pipeline(root, resume=True)
                job.log = MagicMock()
                action = MagicMock(return_value=artifact)
                self.assertEqual(job.step(name, cfg, action), [artifact])
                self.assertEqual(action.call_count, 0 if name.startswith("images/") else 1)

    def test_cli_pipeline_routes_options_and_failure_code(self):
        from stock.run import main

        with patch("stock.pipeline.Pipeline") as pipeline:
            self.assertEqual(
                main(
                    ["pipeline", "--models", "mfd", "--years", "2020:2026", "--resume"]
                ),
                0,
            )
            self.assertEqual(
                pipeline.call_args.kwargs["years"], tuple(range(2020, 2027))
            )
            self.assertTrue(pipeline.call_args.kwargs["resume"])
            pipeline.return_value.run.assert_called_once_with("mfd", prepare_only=False)
            pipeline.return_value.run.side_effect = ValueError("invalid input")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["pipeline", "--models", "cnn"]), 1)

    def test_prepare_only_never_calls_training_or_scoring(self):
        from stock.core.conf import Config
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(model="cnn", _base=Path(temp))
            job = Pipeline(temp)
            job.log = MagicMock()
            with patch.object(job, "validate", return_value=cfg), patch.object(
                job, "config", return_value=cfg
            ), patch.object(job, "step") as step:
                self.assertEqual(job._run("cnn", True), [])
                self.assertEqual(
                    [call.args[0] for call in step.call_args_list], ["images/20"]
                )

    def test_yearly_sources_combine_and_reject_overlap_or_future_checkpoint(self):
        import pandas as pd
        from stock.backtest.conf import BacktestConfig
        from stock.backtest.source import Source
        from stock.tests.support import score_info

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "price.parquet").write_bytes(b"fixture")
            paths = []
            for year in (2020, 2021):
                folder = root / str(year)
                folder.mkdir()
                path = folder / "full.parquet"
                frame = pd.DataFrame(
                    {"A": [0.6]}, index=pd.to_datetime([f"{year}-06-30"])
                )
                frame.to_parquet(path)
                score_info(path, frame, root)
                paths.append(path)
            source = Source(BacktestConfig(_base=root))
            self.assertEqual(source.load(paths).index.year.tolist(), [2020, 2021])
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                source.load([paths[0], paths[0]])
            info = paths[0].with_name("info.json")
            metadata = json.loads(info.read_text())
            metadata["test_start"] = "2026-01-01"
            info.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "precede"):
                source.load(paths)

    def test_all_runs_each_fold_once_and_backtests_combined_scores(self):
        from stock.core.conf import Config
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            configs = root / "configs"
            configs.mkdir()
            for name in ("config", *("cnn", "cnn_mean", "transformer", "mfd")):
                cfg = Config(
                    model="transformer" if name == "config" else name,
                    data="input/data",
                    years=(2020, 2021),
                    keep=0.5 if name == "mfd" else 0.8,
                    _base=root,
                )
                (configs / f"{name}.json").write_text(json.dumps(cfg.state()))
            (configs / "backtest.json").write_text(
                json.dumps({"data": "input/data", "end": "2026-08-31"})
            )
            job = Pipeline(root)
            job.log = MagicMock()
            calls = []

            def stage(name, cfg, action):
                identity = (name, tuple(cfg.years))
                if identity not in calls:
                    calls.append(identity)
                    action()
                return [root / "out" / name / "artifact"]

            with patch.object(
                job, "validate", return_value=Config.load(configs / "config.json")
            ), patch.object(job, "step", side_effect=stage), patch(
                "stock.data.cache.Cache"
            ) as cache, patch(
                "stock.train.run.Run"
            ) as run, patch(
                "stock.cnn.mean.Mean.score"
            ), patch(
                "stock.backtest.job.Job"
            ) as bt, patch(
                "stock.data.read.Market"
            ) as market:
                market.return_value.panel.return_value.values.shape = (10, 6, 43)
                job._run("all", False)
                self.assertEqual(cache.return_value.build.call_count, 3)
                self.assertEqual(run.return_value.train.call_count, 8)
                self.assertEqual(bt.return_value.run.call_count, 4)
                for call in bt.return_value.run.call_args_list:
                    self.assertEqual(len(call.args[0]), 2)
                for call in bt.call_args_list:
                    self.assertEqual(call.args[0].start, "2020-01-01")
                    self.assertEqual(call.args[0].end, "2021-12-31")
            images = [i for i, x in enumerate(calls) if x[0].startswith("images/")]
            trains = [i for i, x in enumerate(calls) if x[0].startswith("train/")]
            self.assertLess(max(images), min(trains))

    def test_resume_checks_bytes_and_stops_on_change(self):
        from stock.core.conf import Config
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(_base=root)
            artifact = root / "out/model.pt"
            artifact.parent.mkdir()
            artifact.write_bytes(b"checkpoint")
            job = Pipeline(root)
            job.log = MagicMock()
            job.step("train", cfg, lambda: artifact)
            resumed = Pipeline(root, resume=True)
            resumed.log = MagicMock()
            action = MagicMock()
            self.assertEqual(resumed.step("train", cfg, action), [artifact.resolve()])
            action.assert_not_called()
            artifact.write_bytes(b"changed")
            resumed.completed.clear()
            with self.assertRaisesRegex(ValueError, "Resume artifact changed"):
                resumed.step("train", cfg, action)

    def test_selection_and_years(self):
        self.assertEqual(parse_years("2020:2026"), tuple(range(2020, 2027)))
        with self.assertRaises(ValueError):
            parse_years("2026:2020")
        with patch("builtins.input", return_value="1,3"):
            self.assertEqual(
                select_models(None, interactive=True), ("cnn", "transformer")
            )
        with self.assertRaises(ValueError):
            select_models(None, interactive=False)

    def test_default_years(self):
        from stock.core.conf import Config

        root = Path(__file__).resolve().parents[1]
        for name in ("config", "cnn", "cnn_mean", "transformer", "mfd"):
            self.assertEqual(
                Config.load(root / "configs" / f"{name}.json").years,
                tuple(range(2020, 2027)),
            )

    def test_data_failure_prevents_selection_and_training(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Pipeline(Path(temp))
            with patch.object(
                job, "validate", side_effect=ValueError("bad data")
            ), patch("stock.pipeline.select_models") as menu:
                with self.assertRaisesRegex(ValueError, "bad data"):
                    job.run()
                menu.assert_not_called()

    def test_log_survives_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            terminal = io.StringIO()
            with contextlib.redirect_stdout(terminal), contextlib.redirect_stderr(
                terminal
            ):
                with self.assertRaisesRegex(ValueError, "broken"):
                    with session_log(Path(temp)) as log:
                        print("epoch=1")
                        try:
                            raise ValueError("broken")
                        except ValueError:
                            log.exception("stage=train failed")
                            raise
            content = next((Path(temp) / "logs").glob("*.log")).read_text(
                encoding="utf-8"
            )
            self.assertIn("epoch=1", content)
            self.assertIn("ValueError: broken", content)
            self.assertIn("epoch=1", terminal.getvalue())
