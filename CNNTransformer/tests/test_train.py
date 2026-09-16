import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


class TrainTest(unittest.TestCase):
    def test_nonfinite_inference_cannot_silently_remove_stocks(self):
        from stock.train.predict import Scores

        class Broken(torch.nn.Module):
            def forward(self, x):
                return torch.full((len(x), 2), float("nan"))

        ds = TensorDataset(torch.ones(1, 5, 43), torch.zeros(1, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            Scores(Broken(), "cpu").predict(ds)

    def test_checkpoint_roundtrip_keeps_outputs_and_metadata(self):
        from stock.core.conf import Config
        from stock.train.fit import Trainer, load

        torch.set_num_threads(1)
        torch.manual_seed(8)
        cfg = Config(epochs=1, batch=2, layers=1, device="cpu")
        ds = TensorDataset(torch.randn(4, 5, 43), torch.tensor([0, 1, 0, 1]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            trainer = Trainer(cfg)
            trainer.fit(
                ds, ds, path, {"assets": ["A"], "scaler": {"mean": np.ones((1, 43))}}
            )
            restored, info = load(path, "cpu")
            self.assertEqual(info["assets"], ["A"])
            np.testing.assert_array_equal(info["scaler"]["mean"], np.ones((1, 43)))
            trainer.model.eval()
            with torch.no_grad():
                torch.testing.assert_close(
                    trainer.model(ds.tensors[0]), restored(ds.tensors[0])
                )

    def test_mfd_views_use_same_model_and_preserve_shape(self):
        from stock.train.predict import Scores
        from stock.transformer.model import Transformer

        torch.set_num_threads(1)
        model = Transformer(n_feat=43, n_layers=1)
        ds = TensorDataset(torch.randn(3, 5, 43), torch.zeros(3, dtype=torch.long))
        result = Scores(model, "cpu", 2).predict(ds, views=True)
        self.assertEqual(set(result), {"full", "pm", "liq", "tech"})
        for probs in result.values():
            self.assertEqual(probs.shape, (3,))
            self.assertTrue(((probs >= 0) & (probs <= 1)).all())


if __name__ == "__main__":
    unittest.main()
