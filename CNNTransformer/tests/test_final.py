import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stock.backtest.conf import BacktestConfig
from stock.backtest.job import Job
from stock.backtest.metrics import Metrics
from stock.backtest.output import Output
from stock.core.conf import Config
from stock.data.cache import Cache
from stock.data.split import Fold
from stock.data.set import Index
from stock.tests import test_backtest_job
from stock.train.run import Run


class FinalTests(unittest.TestCase):
    def test_cache_hash_detects_same_size_and_timestamp_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "price.parquet").write_bytes(b"old")
            (root / "universe_k200.parquet").write_bytes(b"universe")
            cfg = Config(data=str(root), model="cnn")
            before = Cache(cfg).signature()
            path = root / "price.parquet"
            stat = path.stat()
            path.write_bytes(b"new")
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertNotEqual(Cache(cfg).signature(), before)

    def test_kospi_cache_isolated_and_hashes_market(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "input"
            data.mkdir()
            (data / "price.parquet").write_bytes(b"price")
            (data / "market.parquet").write_bytes(b"KS")
            cfg = Config(
                data=str(data),
                out=str(root / "out"),
                model="cnn",
                cnn_window=20,
                training_universe="kospi",
            )
            cache = Cache(cfg)
            before = cache.signature()
            self.assertEqual(cache.root, (root / "out" / "images" / "kospi" / "20").resolve())
            path = data / "market.parquet"
            stat = path.stat()
            path.write_bytes(b"KQ")
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertNotEqual(Cache(cfg).signature(), before)

    def test_saved_accounting_and_performance_reconcile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            test_backtest_job.BacktestJobTests().fixture(root)
            cfg = BacktestConfig(
                data="input",
                scores="scores.parquet",
                rebalance="trading_days",
                step=4,
                buy_bps=10,
                sell_bps=20,
                _base=root,
            )
            target = Job(cfg).run()
            nav = pd.read_csv(target / "nav.csv", index_col=0, parse_dates=True)
            equity = pd.read_csv(target / "equity.csv", index_col=0, parse_dates=True)
            periods = pd.read_csv(target / "returns.csv", index_col=0, parse_dates=True)
            holdings = pd.read_csv(target / "holdings.csv")
            trades = pd.read_csv(target / "trades.csv")
            metrics = pd.read_csv(target / "metrics.csv", index_col=0)
            pd.testing.assert_frame_equal(equity, nav / cfg.initial_cash)
            np.testing.assert_allclose(
                holdings.entry_value, holdings.quantity * holdings.entry_price
            )
            np.testing.assert_allclose(
                holdings.exit_value, holdings.quantity * holdings.exit_price
            )
            np.testing.assert_allclose(trades.notional, trades.price * trades.quantity)
            np.testing.assert_allclose(
                metrics.total_return, nav.iloc[-1].to_numpy() / cfg.initial_cash - 1
            )
            np.testing.assert_allclose(
                nav.iloc[-1],
                (1 + periods[[f"Q{i}" for i in range(1, 6)]]).prod() * cfg.initial_cash,
            )
            self.assertEqual(
                nav.index[-1], pd.read_parquet(root / "input/price.parquet").index.max()
            )
            tail = nav.loc[pd.to_datetime(periods.exit_date).max() :]
            np.testing.assert_allclose(
                tail, np.repeat(tail.iloc[0].to_numpy()[None, :], len(tail), axis=0)
            )
            self.assertTrue((target / "scores.parquet").is_file())

    def test_metrics_include_entry_fee_and_intermediate_drawdown(self):
        dates = pd.bdate_range("2026-07-31", periods=4)
        frame = pd.DataFrame({"Q1": [99, 80, 110, 100]}, index=dates)
        result = Metrics.compute(frame, 100).loc["Q1"]
        self.assertEqual(result.total_return, 0)
        self.assertAlmostEqual(result.max_drawdown, -0.2)
        self.assertGreater(result.annual_volatility, 0)
        self.assertAlmostEqual(
            Metrics.compute(frame.iloc[:1], 100).loc["Q1", "max_drawdown"], -0.01
        )

    def test_failed_save_never_publishes_and_can_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "result"
            frame = pd.DataFrame({"Q1": [1.0]})
            with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    Output.save(target, {"nav": frame}, {})
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(temp).iterdir()), [])
            Output.save(target, {"nav": frame}, {})
            self.assertTrue((target / "info.json").exists())
            with self.assertRaises(FileExistsError):
                Output.save(target, {"nav": frame}, {})

    def test_july_score_cutoff_ignores_august_and_needs_no_future_label(self):
        dates = pd.bdate_range("2026-01-01", "2026-08-31")
        run = Run.__new__(Run)
        run.cfg = Config(score_end="2026-07-31")
        for latest in (False, True):
            selected = dates[run._score_dates(dates, 2026, latest)]
            self.assertEqual(selected[-1], pd.Timestamp("2026-07-31"))
        close = pd.DataFrame(100.0, index=dates, columns=["A"])
        valid = np.ones(close.shape, dtype=bool)
        for window in (9, 39, 119):
            prefix = close.loc[:"2026-07-31"]
            index = Index.make(
                prefix,
                prefix.astype(bool),
                valid[: len(prefix)],
                window,
                60,
                labeled=False,
            )
            self.assertEqual(index.dates[index.ends[-1]], pd.Timestamp("2026-07-31"))
            self.assertTrue((index.labels == -1).all())

    def test_missing_training_outcome_is_audited_and_zero_loss_is_kept(self):
        dates = pd.bdate_range("2025-01-01", "2026-03-31")
        close = pd.DataFrame(100.0, index=dates, columns=["A"])
        candidates = Index.make(
            close, close.astype(bool), np.ones(close.shape, bool), 5, 2, labeled=False
        )
        known_date = candidates.ends + 2 < len(candidates.dates)
        bounded = candidates.select(known_date)
        train, valid, _ = Fold(2026, 1, 0.5).masks(
            bounded.dates, bounded.ends, 2
        )
        train_row = np.flatnonzero(train)[0]
        valid_row = np.flatnonzero(valid)[0]
        zero_row = np.flatnonzero(train)[1]
        values = close.to_numpy().copy()
        values[bounded.ends[train_row] + 2, bounded.cols[train_row]] = np.nan
        values[bounded.ends[valid_row] + 2, bounded.cols[valid_row]] = -1
        values[bounded.ends[zero_row] + 2, bounded.cols[zero_row]] = 0

        for model in ("cnn", "transformer"):
            with self.subTest(model=model):
                run = Run.__new__(Run)
                run.cfg = Config(
                    model=model,
                    years=(2026,),
                    train_years=1,
                    validation=0.5,
                    horizon=2,
                )
                audit = run._check_labels(candidates, values)
                self.assertEqual(
                    audit[2026]["counts"],
                    {"train": 1, "validation": 1, "total": 2},
                )
                self.assertEqual(audit[2026]["train"][0]["asset"], "A")
                self.assertEqual(
                    audit[2026]["train"][0]["signal_date"],
                    str(dates[bounded.ends[train_row]].date()),
                )
                self.assertEqual(
                    audit[2026]["train"][0]["label_date"],
                    str(dates[bounded.ends[train_row] + 2].date()),
                )
                self.assertEqual(
                    audit[2026]["validation"][0]["reason"], "missing_future_price"
                )
        prices = pd.DataFrame(values, index=dates, columns=["A"])
        with patch.object(Run, "_close", return_value=prices):
            run = Run.__new__(Run)
            run.cfg = Config(
                model="cnn",
                years=(2026,),
                train_years=1,
                validation=0.5,
                horizon=2,
            )
            labeled, rows, audit = run._cnn_labeled(candidates)
        self.assertEqual(audit[2026]["counts"]["total"], 2)
        self.assertNotIn(known_date.nonzero()[0][train_row], rows.tolist())
        self.assertIn(known_date.nonzero()[0][zero_row], rows.tolist())
        zero_position = rows.tolist().index(known_date.nonzero()[0][zero_row])
        self.assertEqual(labeled.labels[zero_position], 0)

    def test_score_rejects_pre_observed_outcome_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "out/transformer_60_20/2026/model.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            run = Run.__new__(Run)
            run.cfg = Config(_base=root)
            run.root = root / "out/transformer_60_20"
            with (
                patch("stock.train.run._hash", return_value="a" * 64),
                patch("stock.train.run.load") as loader,
            ):
                loader.return_value = (
                    object(),
                    {
                        "training_label_policy": "complete_outcomes",
                        "config": run.cfg.state(),
                    },
                )
                with self.assertRaisesRegex(ValueError, "observed-outcome"):
                    run.score(2026)
