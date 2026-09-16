"""Run from this folder with `python run.py --help`, or as `python -m stock`."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stock.core.conf import Config
from stock.core.config_path import config_base, default_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="한국 주식 CNN / Transformer / MFD")
    parser.add_argument(
        "command",
        choices=(
            "pipeline",
            "inspect",
            "stage",
            "update",
            "images",
            "train",
            "score",
            "backtest",
        ),
    )
    parser.add_argument(
        "--config", type=Path, help="Model JSON, or backtest JSON for backtest"
    )
    parser.add_argument("--model", choices=("cnn", "cnn_mean", "transformer", "mfd"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--year", type=int, help="Single rolling evaluation year")
    parser.add_argument("--years", help="Pipeline evaluation years, e.g. 2020:2026")
    parser.add_argument(
        "--models", help="Pipeline: cnn,cnn_mean,transformer,mfd or all"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse verified completed pipeline stages"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild/reuse data from input/raw before pipeline validation",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate features and prepare selected CNN images only",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="QW raw folder for update (default input/raw); processed folder for stage/inspect",
    )
    parser.add_argument("--scores", type=Path, help="Wide score parquet for backtest")
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Score the latest date using --year checkpoint",
    )
    args = parser.parse_args(argv)
    if args.command == "pipeline":
        from stock.pipeline import Pipeline, parse_years

        if args.year is not None and args.years is not None:
            parser.error("--year and --years are mutually exclusive")
        root = (
            config_base(args.config)
            if args.config
            else Path(__file__).resolve().parent
        )
        years = (
            (args.year,)
            if args.year is not None
            else parse_years(args.years) if args.years else None
        )
        try:
            Pipeline(
                root,
                years=years,
                device=args.device,
                resume=args.resume,
                refresh=args.refresh,
            ).run(args.models or args.model, prepare_only=args.prepare_only)
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0
    args.config = args.config or default_config(
        __file__, "backtest.json" if args.command == "backtest" else "config.json"
    )
    if args.command == "backtest":
        from stock.backtest.conf import BacktestConfig
        from stock.backtest.job import Job

        backtest_cfg = BacktestConfig.load(args.config)
        if args.model is not None:
            backtest_cfg = replace(backtest_cfg, model=args.model)
        print(Job(backtest_cfg).run(args.scores))
        return 0
    cfg = Config.load(args.config)
    updates = {
        key: value
        for key, value in (("model", args.model), ("device", args.device))
        if value is not None
    }
    if args.year is not None:
        updates["years"] = (args.year,)
    cfg = replace(cfg, **updates)
    if args.command == "update":
        from stock.data.layout import Layout
        from stock.data.update import Refresh

        root = config_base(args.config) / "input"
        job = Refresh(args.source or root / "raw")
        target = job.build(root / "old", current=root / "data")
        target = Layout(root).publish(target)
        job.activate(args.config, target)
        print(target)
        report = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        print(json.dumps({"warnings": report["warnings"]}, ensure_ascii=True, indent=2))
        return 0
    if args.command in {"inspect", "stage"}:
        from stock.data.store import Snapshot

        snapshot = Snapshot(cfg.paths)
        if args.command == "stage":
            if args.source is None:
                parser.error(
                    "stage requires --source pointing to Grads KR/DATA/processed"
                )
            print(snapshot.stage(args.source))
        else:
            print(
                json.dumps(snapshot.inspect(args.source), indent=2, ensure_ascii=False)
            )
        return 0
    if args.command == "images":
        if cfg.model == "cnn_mean":
            from stock.cnn.mean import Mean

            for path in Mean(cfg).images():
                print(path)
            return 0
        from stock.data.cache import Cache

        print(Cache(cfg).build())
        return 0
    if args.command in {"train", "score"}:
        from stock.cnn.mean import Mean
        from stock.train.run import Run

        experiment = Mean(cfg) if cfg.model == "cnn_mean" else Run(cfg)
        if args.command == "train":
            for path in experiment.train():
                print(path)
        else:
            if args.latest and args.year is None:
                parser.error("--latest requires --year to choose the checkpoint")
            for year in cfg.years:
                print(experiment.score(year, latest=args.latest))
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError, PermissionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
