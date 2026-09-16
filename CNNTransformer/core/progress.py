"""tqdm progress that also stays readable in redirected background logs."""

import sys

from tqdm import tqdm


class Progress(tqdm):
    def __init__(self, *args, **kwargs):
        stream = kwargs.setdefault("file", sys.stdout)
        self.line_log = not stream.isatty()
        kwargs.setdefault("mininterval", 10 if self.line_log else 1)
        kwargs.setdefault("miniters", 1)
        kwargs.setdefault("unit", "sample")
        kwargs.setdefault("ascii", True)
        kwargs.setdefault("disable", False)
        super().__init__(*args, **kwargs)

    def display(self, msg=None, pos=None):
        if not self.line_log:
            return super().display(msg, pos)
        if msg != "":
            self.fp.write((str(self) if msg is None else msg) + "\n")
            self.fp.flush()
        return True
