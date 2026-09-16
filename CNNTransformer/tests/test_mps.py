"""Exercise the actual training/checkpoint path on available Apple GPUs."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from stock.core.conf import Config
from stock.train.fit import Trainer, load


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS requires an Apple GPU")
class MPSTest(unittest.TestCase):
    def test_training_and_checkpoint_inference(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("cnn", "transformer"):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as tmp:
                cfg = replace(
                    Config.load(root / "configs" / f"{name}.json"),
                    device="mps",
                    epochs=1,
                )
                shape = (
                    (cfg.batch, 1, 64, 60)
                    if name == "cnn"
                    else (cfg.batch, cfg.lookback, 43)
                )
                torch.manual_seed(cfg.seed)
                data = TensorDataset(torch.randn(shape), torch.arange(cfg.batch) % 2)
                trainer = Trainer(cfg)
                before = [p.detach().cpu().clone() for p in trainer.model.parameters()]
                checkpoint = Path(tmp) / "smoke.pt"
                trainer.fit(data, data, checkpoint, {"smoke": True})
                restored, meta = load(checkpoint, "mps")
                self.assertTrue(meta["smoke"])
                self.assertEqual(next(restored.parameters()).device.type, "mps")
                self.assertTrue(any(
                    not torch.equal(old, new.detach().cpu())
                    for old, new in zip(before, restored.parameters())
                ))
                with torch.no_grad():
                    inputs = data.tensors[0].to("mps")
                    outputs = restored(inputs)
                    torch.testing.assert_close(outputs, trainer.model(inputs))
                self.assertEqual(tuple(outputs.shape), (cfg.batch, 2))
                self.assertTrue(torch.isfinite(outputs).all().item())
                torch.mps.synchronize()
