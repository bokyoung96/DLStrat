"""Capture stage messages and existing epoch output in one durable session log."""

import contextlib
import logging
import sys
from datetime import datetime


class Tee:
    def __init__(self, terminal, file):
        self.terminal, self.file = terminal, file

    def write(self, value):
        self.terminal.write(value)
        self.file.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def isatty(self):
        return self.terminal.isatty()


@contextlib.contextmanager
def session_log(out):
    folder = out / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"pipeline-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
    logger = logging.Logger("stock.pipeline", logging.INFO)
    with path.open("w", encoding="utf-8") as file:
        stream = Tee(sys.stdout, file)
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        try:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(
                Tee(sys.stderr, file)
            ):
                logger.info("log=%s", path)
                yield logger
        finally:
            logger.removeHandler(handler)
            handler.close()
