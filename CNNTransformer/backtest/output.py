"""Publish a complete result directory only after every artifact is written."""

import json
import os
import tempfile
from pathlib import Path


class Output:
    @staticmethod
    def save(target, frames, info):
        target = Path(target)
        if target.exists():
            raise FileExistsError(f"Backtest already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=target.parent) as temp:
            staged = Path(temp) / "result"
            staged.mkdir()
            for name, frame in frames.items():
                if name == "scores":
                    frame.to_parquet(staged / "scores.parquet")
                else:
                    frame.to_csv(
                        staged / f"{name}.csv", index=name not in {"trades", "holdings"}
                    )
            (staged / "info.json").write_text(
                json.dumps(info, indent=2, allow_nan=False), encoding="utf-8"
            )
            if target.exists():
                raise FileExistsError(f"Backtest already exists: {target}")
            os.rename(staged, target)
        return target
