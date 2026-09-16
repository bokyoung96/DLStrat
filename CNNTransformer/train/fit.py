import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..cnn.model import CNN
from ..core.conf import Config
from ..core.progress import Progress
from ..core.device import Device
from ..transformer.model import Transformer


def model_for(cfg):
    if cfg.model == "cnn_mean":
        raise ValueError("cnn_mean combines three CNNs; construct each CNN separately")
    if cfg.backbone == "cnn":
        return CNN(cfg.cnn_window)
    return Transformer(
        n_feat=43,
        d_model=cfg.d_model,
        nhead=cfg.heads,
        n_layers=cfg.layers,
        d_ff=cfg.ff,
        drop=cfg.drop,
        max_len=cfg.lookback + 100,
    )


def _pack(value):
    if isinstance(value, np.ndarray):
        return (
            value.tolist()
            if value.dtype.kind in "USO"
            else torch.from_numpy(value.copy())
        )
    if isinstance(value, dict):
        return {k: _pack(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _unpack(value):
    if isinstance(value, torch.Tensor):
        return value.cpu().numpy()
    if isinstance(value, dict):
        return {k: _unpack(v) for k, v in value.items()}
    return value


def load(path: Path, device: str = "auto"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != 1:
        raise ValueError("Use a checkpoint produced by this stock package")
    cfg = Config.from_checkpoint(payload["config"])
    model = model_for(cfg)
    model.load_state_dict(payload["model"])
    model.to(Device(device).value).eval()
    return model, {**_unpack(payload["meta"]), "config": payload["config"]}


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.device = Device(cfg.device).value
        self.model = model_for(cfg).to(self.device)

    def fit(self, train, valid, path: Path, metadata: dict):
        path = Path(path)
        if path.exists():
            raise FileExistsError(
                f"Checkpoint exists: {path}. Choose another output folder to retrain."
            )
        if not len(train) or not len(valid):
            raise ValueError("Both training and validation samples are required")
        path.parent.mkdir(parents=True, exist_ok=True)
        loader_args = dict(
            batch_size=self.cfg.batch,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )
        loaders = {
            "train": DataLoader(train, shuffle=True, **loader_args),
            "valid": DataLoader(valid, shuffle=False, **loader_args),
        }
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        loss_fn = nn.CrossEntropyLoss()
        best, stale, history = float("inf"), 0, []
        print(
            f"device={self.device}, train={len(train):,}, validation={len(valid):,}",
            flush=True,
        )
        for epoch in range(self.cfg.epochs):
            record: dict[str, float | int] = {"epoch": epoch + 1}
            for phase, loader in loaders.items():
                training = phase == "train"
                self.model.train(training)
                total, count = 0.0, 0
                description = (
                    f"{self.cfg.tag} year={metadata.get('year', '?')} "
                    f"epoch={epoch + 1}/{self.cfg.epochs} {phase}"
                )
                with (
                    Progress(total=len(loader.dataset), desc=description) as progress,
                    torch.set_grad_enabled(training),
                ):
                    for x, y in loader:
                        x = x.to(self.device, dtype=torch.float32)
                        y = y.to(self.device, dtype=torch.long)
                        if training:
                            optimizer.zero_grad(set_to_none=True)
                        loss = loss_fn(self.model(x), y)
                        if not torch.isfinite(loss):
                            raise ValueError(f"Non-finite {phase} loss")
                        if training:
                            loss.backward()
                            optimizer.step()
                        total += loss.item() * len(y)
                        count += len(y)
                        progress.set_postfix(loss=f"{total / count:.6f}", refresh=False)
                        progress.update(len(y))
                record[phase] = total / count
            history.append(record)
            print(
                f"epoch={epoch + 1}/{self.cfg.epochs} "
                f"train_loss={record['train']:.6f} valid_loss={record['valid']:.6f}",
                flush=True,
            )
            if record["valid"] < best:
                best, stale = record["valid"], 0
                payload = {
                    "version": 1,
                    "config": self.cfg.state(),
                    "meta": _pack(metadata),
                    "epoch": epoch + 1,
                    "validation_loss": best,
                    "model": {
                        k: v.detach().cpu().clone()
                        for k, v in self.model.state_dict().items()
                    },
                }
                temporary = path.with_suffix(".tmp")
                torch.save(payload, temporary)
                os.replace(temporary, path)
            else:
                stale += 1
            if stale >= self.cfg.patience:
                break
        path.with_suffix(".json").write_text(json.dumps(history, indent=2))
        self.model, _ = load(path, self.cfg.device)
        return path
