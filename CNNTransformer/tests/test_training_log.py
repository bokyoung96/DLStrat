import tempfile
import unittest
from pathlib import Path

from stock.core.conf import Config
from stock.data.store import KINDS
from stock.train.run import _format_training_summary


class TrainingLogTests(unittest.TestCase):
    def test_training_summary_is_readable_and_labels_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(
                data=str(root / "input"),
                out=str(root / "out"),
                model="cnn",
                cnn_window=20,
                horizon=20,
                device="mps",
            )
            audit = {
                "year": 2020,
                "source": {
                    kind.name: {"bytes": 1024 + i, "modified_ns": 9000 + i}
                    for i, kind in enumerate(KINDS)
                },
                "data_hashes": {
                    kind.name: f"{i:064x}" for i, kind in enumerate(KINDS, start=1)
                },
                "training_label_policy": "observed_outcomes",
                "train_signal_start": "2013-01-02",
                "train_signal_end": "2019-10-31",
                "train_label_end": "2019-11-28",
                "validation_signal_start": "2019-11-01",
                "validation_signal_end": "2019-12-31",
                "validation_label_end": "2020-01-29",
                "counts": {
                    "train": 12345,
                    "validation": 678,
                    "test_labeled": 90,
                    "train_label_excluded": 91,
                    "validation_label_excluded": 20,
                },
                "excluded_future_labels": {
                    "counts": {"train": 91, "validation": 20, "total": 111},
                    "train": [],
                    "validation": [],
                },
            }

            text = _format_training_summary(
                cfg, audit, root / "out/cnn_20_20/2020/model.pt"
            )

        self.assertIn("model=cnn tag=cnn_20_20 year=2020 device=mps", text)
        self.assertIn("source_data=", text)
        self.assertIn("PRICE: bytes=1,024 sha256=", text)
        self.assertNotIn("modified_ns", text)
        self.assertIn(
            "train: signals=2013-01-02..2019-10-31 "
            "labels_through=2019-11-28 samples=12,345 "
            "excluded_missing_future_labels=91",
            text,
        )
        self.assertIn(
            "validation: signals=2019-11-01..2019-12-31 "
            "labels_through=2020-01-29 samples=678 "
            "excluded_missing_future_labels=20",
            text,
        )
        self.assertIn(
            "training_label_policy=observed_outcomes "
            "total_excluded_missing_future_labels=111",
            text,
        )
        self.assertIn("checkpoint=", text)


if __name__ == "__main__":
    unittest.main()
