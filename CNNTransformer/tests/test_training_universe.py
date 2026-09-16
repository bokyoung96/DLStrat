import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pandas as pd

from stock.core.conf import Config
from stock.core.path import Data
from stock.data.cache import Cache, source_kinds
from stock.data.read import Market
from stock.tests import test_run
from stock.train.run import Run


class TrainingUniverseTests(unittest.TestCase):
    def test_legacy_default_and_isolated_paths(self):
        legacy = Config(model='cnn')
        kospi = replace(legacy, training_universe='kospi')
        self.assertEqual(legacy.training_universe, 'kospi200')
        self.assertNotEqual(legacy.tag, kospi.tag)
        self.assertNotEqual(Cache(legacy).root, Cache(kospi).root)
        self.assertIn(Data.MARKET, source_kinds(kospi))
        with self.assertRaises(ValueError):
            replace(legacy, training_universe='unknown')

    def test_kospi_includes_nonmembers_and_hashes_market(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = test_run.RunTest().fixture(root)
            path = cfg.paths.file(Data.UNIVERSE)
            membership = pd.read_parquet(path)
            membership.iloc[:, 0] = False
            membership.to_parquet(path)
            market = pd.DataFrame('KS', index=membership.index, columns=membership.columns)
            market.iloc[:, 1] = 'KQ'
            market.to_parquet(cfg.paths.file(Data.MARKET))
            kospi = replace(cfg, training_universe='kospi', model='cnn')
            reader = Market(cfg.paths)
            self.assertFalse(reader.universe('kospi200').iloc[:, 0].any())
            self.assertTrue(reader.universe('kospi').iloc[:, 0].all())
            self.assertFalse(reader.universe('kospi').iloc[:, 1].any())
            cache = Cache(kospi)
            cache.build()
            _, index = cache.load()
            self.assertIn(membership.columns[0], index.assets[index.cols])
            self.assertNotIn(membership.columns[1], index.assets[index.cols])
            signature = cache.signature()
            market.iloc[-1, 0] = 'KQ'
            market.to_parquet(cfg.paths.file(Data.MARKET))
            self.assertNotEqual(signature, cache.signature())
            with self.assertRaisesRegex(ValueError, 'different source'):
                cache.load()

    def test_kospi_training_scoring_and_backtest_provenance(self):
        import contextlib
        import io
        import torch
        from stock.backtest.conf import BacktestConfig
        from stock.backtest.job import Job
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cfg, _ = test_run.RunTest().fixture(root)
            membership = pd.read_parquet(cfg.paths.file(Data.UNIVERSE))
            pd.DataFrame('KS', index=membership.index, columns=membership.columns).to_parquet(cfg.paths.file(Data.MARKET))
            cfg = replace(cfg, training_universe='kospi')
            run = Run(cfg)
            run.train()
            score = run.score(2025)
            info = json.loads(score.with_name('info.json').read_text())
            self.assertEqual(info['training_universe'], 'kospi')
            self.assertIn('MARKET', info['data_hashes'])
            bt = BacktestConfig(data=cfg.data, out=cfg.out, scores=str(score),
                                execution='actual', universe='kospi200',
                                rebalance='trading_days', step=2, lag=0)
            result = Job(bt).run()
            self.assertEqual(json.loads((result/'info.json').read_text())['training_universe'], 'kospi')
