"""Synthetic regression fixtures captured from the original models before extraction.

CNN: PriceTrends/core/models/model1.py; chart: prediction/image.py.
Transformer: Grads/KR/transformer/core/model/model.py. CPU, seed 1729.
No legacy project or market data is needed to run these tests after copying stock.
"""

import hashlib
import unittest

import numpy as np
import pandas as pd
import torch

from stock.cnn.image import Images
from stock.cnn.model import CNN
from stock.transformer.groups import FEATURE_ORDER
from stock.transformer.model import Transformer


class ModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cnn_legacy_outputs(self):
        expected = {
            5: [[0.112748928, 0.151135489], [0.079693817, 0.154182434]],
            20: [[0.016084189, -0.054505169], [0.044846810, -0.113882802]],
            60: [[-0.084076218, -0.073889464], [-0.117022455, -0.130020544]],
        }
        for window, height in ((5, 32), (20, 64), (60, 96)):
            torch.manual_seed(1729)
            model = CNN(window=window).eval()
            x = torch.linspace(0, 1, 2 * height * window * 3).reshape(
                2, 1, height, window * 3
            )
            torch.testing.assert_close(
                model(x), torch.tensor(expected[window]), atol=2e-6, rtol=2e-5
            )
            self.assertEqual(len(model.state_dict()), 23)

    def test_transformer_legacy_outputs(self):
        self.assertEqual(len(FEATURE_ORDER), 43)
        torch.manual_seed(1729)
        model = Transformer(
            43, d_model=64, nhead=4, n_layers=2, d_ff=128, drop=0.1, max_len=126
        ).eval()
        x = torch.linspace(-1, 1, 2 * 20 * 43).reshape(2, 20, 43)
        expected = torch.tensor(
            [[-1.784075975, 1.603426695], [0.229553640, -2.821601629]]
        )
        torch.testing.assert_close(model(x), expected, atol=3e-6, rtol=2e-5)
        self.assertEqual(len(model.state_dict()), 49)
        with self.assertRaises(ValueError):
            Transformer(42)

    def test_chart_legacy_pixels(self):
        hashes = {
            5: "b29a31aab75f8459212041ab8ed969792ecfa5a146079d065accd7f4a9a70796",
            20: "54efa38dff77c681bc84e359734a5e095484a76d3392daf86825f048bfb59d8a",
            60: "57ae3e00a5aee0e0b4773bbc13fe3429330253ac2dd76e96c0ad757653bcacf4",
        }
        for window, height in ((5, 32), (20, 64), (60, 96)):
            t = np.arange(window * 2, dtype=float)
            close = 100 + t * 0.2 + np.sin(t)
            frame = pd.DataFrame(
                dict(
                    open=close - 0.3,
                    low=close - 1,
                    high=close + 1,
                    close=close,
                    volume=1000 + t * 7,
                )
            )
            pixels = Images().render(frame, window)
            self.assertEqual(pixels.shape, (height, window * 3))
            self.assertEqual(pixels.dtype, np.uint8)
            self.assertEqual(
                hashlib.sha256(pixels.tobytes()).hexdigest(), hashes[window]
            )

    def test_cnn_backward(self):
        for window, height in ((5, 32), (20, 64), (60, 96)):
            model = CNN(window)
            loss = model(torch.rand(2, 1, height, window * 3)).square().mean()
            loss.backward()
            self.assertIsNotNone(model.fc.weight.grad)

    def test_cnn_architecture_is_fixed(self):
        with self.assertRaises(TypeError):
            CNN(channels=(32, 64, 128, 256))
        with self.assertRaises(TypeError):
            CNN(dropout=0.5)

    def test_chart_rejects_incomplete_history(self):
        frame = pd.DataFrame(
            {
                name: np.arange(20) + 100.0
                for name in ("open", "low", "high", "close", "volume")
            }
        )
        with self.assertRaisesRegex(ValueError, "trailing MA"):
            Images().render(frame, 20)


if __name__ == "__main__":
    unittest.main()
