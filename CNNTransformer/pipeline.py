"""Sequential model experiments with verified data and resumable artifacts."""

import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from .core.config_path import config_path
from .core.conf import Config
from .core.log import session_log

MODELS = ("cnn", "cnn_mean", "transformer", "mfd")


def parse_years(value):
    parts = value.split(":")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError("--years requires an inclusive range such as 2020:2026")
    start, end = map(int, parts)
    if not 1900 <= start <= end <= 2200:
        raise ValueError("Invalid evaluation year range")
    return tuple(range(start, end + 1))


def select_models(value, *, interactive):
    if value is None:
        if not interactive:
            raise ValueError(
                "Noninteractive pipeline requires --models cnn,cnn_mean,transformer,mfd or all"
            )
        print("1: cnn   2: cnn_mean (5/20/60)   3: transformer   4: mfd   5: all")
        value = input("모델 선택 (예: 1,3): ").strip()
    aliases = {str(i + 1): model for i, model in enumerate(MODELS)}
    names = [aliases.get(x.strip(), x.strip()) for x in value.split(",")]
    if names in (["all"], ["5"]):
        return MODELS
    if not names or any(x not in MODELS for x in names):
        raise ValueError("Select cnn, cnn_mean, transformer, mfd or all")
    return tuple(dict.fromkeys(names))


class Pipeline:
    def __init__(self, root, *, years=None, device=None, resume=False, refresh=False):
        self.root = Path(root).resolve()
        self.years, self.device = years, device
        self.resume, self.refresh = resume, refresh
        self.completed = {}
        self.hashes = {}
        self.log = None

    def config(self, model):
        cfg = Config.load(config_path(self.root, f"{model}.json"))
        return replace(
            cfg, years=self.years or cfg.years, device=self.device or cfg.device
        )

    def validate(self):
        from .data.layout import Layout
        from .data.store import Snapshot, _hash
        from .data.update import Refresh

        cfg = Config.load(config_path(self.root, "config.json"))
        self.log.info("stage=data status=start path=%s", cfg.paths.data)
        if self.refresh:
            root = cfg.paths.data.parent
            target = Refresh(root / "raw").build(root / "old", current=cfg.paths.data)
            Layout(root).publish(target)
        Layout(cfg.paths.data.parent)._verify(cfg.paths.data)
        report = Snapshot(cfg.paths).inspect()
        manifest = json.loads(
            (cfg.paths.data / "manifest.json").read_text(encoding="utf-8-sig")
        )
        self.hashes = {
            entry["destination"]: _hash(cfg.paths.data / entry["destination"])
            for entry in manifest["files"].values()
        }
        self.log.info("data validated: %s", json.dumps(report, ensure_ascii=False))
        for warning in manifest.get("warnings", []):
            self.log.warning("%s", warning)
        return cfg

    def step(self, name, cfg, action):
        from .data.store import _hash

        identity = {
            "version": 1,
            "step": name,
            "config": cfg.state(),
            "data": self.hashes,
        }
        if not name.startswith("images/"):
            identity["training_label_policy"] = "observed_outcomes"
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if key in self.completed:
            return self.completed[key]
        folder = cfg.paths.out / "pipeline"
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / f"{key}.json"
        if self.resume and receipt.exists():
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            outputs = saved["outputs"]
            if not outputs or not saved["files"]:
                raise ValueError("Incomplete pipeline receipt")
            for rel, digest in saved["files"].items():
                path = (cfg.paths.out / rel).resolve()
                if not path.is_relative_to(cfg.paths.out) or _hash(path) != digest:
                    raise ValueError(f"Resume artifact changed: {path}")
            paths = [(cfg.paths.out / p).resolve() for p in outputs]
            if any(
                not p.is_relative_to(cfg.paths.out) or not p.exists() for p in paths
            ):
                raise ValueError("Missing or invalid resume output")
            self.log.info("stage=%s status=reused outputs=%s", name, paths)
        else:
            started = time.monotonic()
            self.log.info("stage=%s status=start years=%s", name, cfg.years)
            result = action()
            paths = list(result) if isinstance(result, (tuple, list)) else [result]
            paths = [Path(p).resolve() for p in paths]
            files = {}
            for path in paths:
                candidates = (
                    list(path.rglob("*"))
                    if path.is_dir()
                    else [
                        path,
                        *path.parent.glob("*.json"),
                        *path.parent.glob("*.parquet"),
                    ]
                )
                for file in candidates:
                    if file.is_file():
                        files[str(file.relative_to(cfg.paths.out))] = _hash(file)
            if not files:
                raise ValueError(f"Stage produced no artifacts: {name}")
            temporary = receipt.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "outputs": [str(p.relative_to(cfg.paths.out)) for p in paths],
                        "files": files,
                    }
                ),
                encoding="utf-8",
            )
            os.replace(temporary, receipt)
            self.log.info(
                "stage=%s status=done elapsed=%.1fs outputs=%s",
                name,
                time.monotonic() - started,
                paths,
            )
        self.completed[key] = paths
        gc.collect()
        return paths

    def run(self, models=None, *, prepare_only=False):
        out = self.root / "out"
        with session_log(out) as self.log:
            try:
                return self._run(models, prepare_only)
            except BaseException:
                self.log.exception(
                    "pipeline status=failed; completed stages can be retried with --resume"
                )
                raise

    def _run(self, models, prepare_only):
        from .backtest.conf import BacktestConfig
        from .backtest.job import Job
        from .cnn.mean import Mean
        from .core.device import Device
        from .data.cache import Cache
        from .data.read import Market
        from .train.run import Run

        base = self.validate()
        models = select_models(models, interactive=sys.stdin.isatty())
        configs = {name: self.config(name) for name in models}
        for cfg in configs.values():
            if cfg.paths.data != base.paths.data:
                raise ValueError(
                    "Selected models must use the validated common data folder"
                )
            self.log.info(
                "model=%s years=%s device=%s",
                cfg.model,
                cfg.years,
                Device(cfg.device).value,
            )
        # Shared checkpoint paths must mean the same experiment, even for all.
        dependencies = {}
        for cfg in configs.values():
            variants = (
                [replace(cfg, model="cnn", cnn_window=w) for w in Mean.windows]
                if cfg.model == "cnn_mean"
                else [replace(cfg, model=cfg.backbone, keep=Config().keep)]
            )
            for item in variants:
                key = str(item.paths.run(item.tag))
                if key in dependencies and dependencies[key].state() != item.state():
                    raise ValueError(
                        f"Conflicting settings for shared checkpoint: {key}"
                    )
                dependencies[key] = item
        if any(cfg.backbone == "transformer" for cfg in configs.values()):
            self.log.info(
                "stage=features status=start (40 stored + 3 causal cross-sectional)"
            )
            panel = Market(base.paths).panel(base.training_universe)
            self.log.info(
                "stage=features status=done shape=%s valid_days=%s",
                panel.values.shape,
                int(panel.valid.sum()),
            )
            del panel
            gc.collect()
        for cfg in dependencies.values():
            if cfg.backbone == "cnn":
                # Cache identity deliberately excludes fold years.
                self.step(
                    f"images/{cfg.window}",
                    replace(cfg, years=(2020,)),
                    lambda c=cfg: Cache(c).build(),
                )
        if prepare_only:
            self.log.info("pipeline preparation complete")
            return []
        for cfg in dependencies.values():
            for year in sorted(cfg.years):
                fold = replace(cfg, years=(year,))
                self.step(
                    f"train/{cfg.tag}/{year}", fold, lambda c=fold: Run(c).train()
                )
                if cfg.backbone == "cnn":
                    self.step(
                        f"score/{cfg.tag}/{year}",
                        fold,
                        lambda c=fold, y=year: Run(c).score(y),
                    )
        results = []
        for model, cfg in configs.items():
            scores = []
            for year in sorted(cfg.years):
                fold = replace(cfg, years=(year,))
                name = (
                    f"score/{cfg.tag}/{year}"
                    if model == "cnn"
                    else f"score/{model}/{year}"
                )
                scores.extend(
                    self.step(
                        name,
                        fold,
                        lambda c=fold, y=year: (
                            Mean(c).score(y)
                            if c.model == "cnn_mean"
                            else Run(c).score(y)
                        ),
                    )
                )
            bt = BacktestConfig.load(config_path(self.root, "backtest.json"))
            first = f"{min(cfg.years)}-01-01"
            last = f"{max(cfg.years)}-12-31"
            bt = replace(
                bt,
                model=model,
                data=str(cfg.paths.data),
                out=str(cfg.paths.out),
                scores=None,
                start=max(bt.start, first) if bt.start else first,
                end=min(bt.end, last) if bt.end else last,
            )
            btkey = hashlib.sha256(
                json.dumps(bt.state(), sort_keys=True).encode()
            ).hexdigest()[:12]
            results.extend(
                self.step(
                    f"backtest/{model}/{btkey}",
                    cfg,
                    lambda c=bt, s=scores: Job(c).run(s),
                )
            )
        self.log.info("pipeline status=complete results=%s", results)
        return results
