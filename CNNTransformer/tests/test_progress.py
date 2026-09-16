import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from stock.core.log import session_log
from stock.core.progress import Progress


class ProgressTests(unittest.TestCase):
    def test_redirected_progress_is_visible_in_terminal_and_session_log(self):
        terminal = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with contextlib.redirect_stdout(terminal), session_log(root):
                with Progress(total=3, desc="cnn year=2020 epoch=1 train", mininterval=0) as bar:
                    bar.set_postfix(loss="0.123456", refresh=False)
                    bar.update(2)
                    bar.update(1)
            saved = next((root / "logs").glob("*.log")).read_text()
            for output in (terminal.getvalue(), saved):
                self.assertIn("year=2020", output)
                self.assertIn("2/3", output)
                self.assertIn("3/3", output)
                self.assertIn("100%", output)
                self.assertIn("loss=0.123456", output)
                self.assertNotIn("\r", output)

    def test_interrupted_progress_does_not_claim_completion(self):
        output = io.StringIO()
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with Progress(total=10, file=output, mininterval=0) as bar:
                bar.update(2)
                raise RuntimeError("stop")
        self.assertIn("2/10", output.getvalue())
        self.assertNotIn("100%", output.getvalue())
