import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..core.progress import Progress
from ..core.device import Device
from ..transformer.groups import group_lists


class Scores:
    def __init__(self, model, device="auto", batch=64):
        self.device = Device(device).value
        self.model = model.to(self.device).eval()
        self.batch = batch

    def predict(self, dataset, *, views=False):
        names = ("full", "pm", "liq", "tech") if views else ("full",)
        pieces: dict[str, list[np.ndarray]] = {name: [] for name in names}
        groups = group_lists()
        pm_end = len(groups[0]) + len(groups[1])
        liq_end = pm_end + len(groups[2]) + len(groups[3])
        masks = {}
        for name, start, stop in (
            ("pm", 0, pm_end),
            ("liq", pm_end, liq_end),
            ("tech", liq_end, 43),
        ):
            mask = torch.zeros(43, device=self.device)
            mask[start:stop] = 1
            masks[name] = mask
        print(f"score samples={len(dataset):,} views={names}", flush=True)
        with (
            Progress(total=len(dataset), desc=f"score views={','.join(names)}") as progress,
            torch.inference_mode(),
        ):
            for x, _ in DataLoader(dataset, batch_size=self.batch, num_workers=0):
                x = x.to(self.device, dtype=torch.float32)
                for name in names:
                    value = x if name == "full" else x * masks[name]
                    logits = self.model(value)
                    if not torch.isfinite(logits).all():
                        raise ValueError(f"Non-finite logits in {name} view")
                    probability = logits.softmax(dim=-1)[:, 1]
                    pieces[name].append(probability.cpu().numpy())
                progress.update(len(x))
        return {
            name: np.concatenate(items) if items else np.empty(0)
            for name, items in pieces.items()
        }

    @staticmethod
    def frame(index, values):
        if len(index) != len(values):
            raise ValueError("Scores and sample index lengths differ")
        return (
            pd.DataFrame(
                {
                    "date": index.dates[index.ends],
                    "asset": index.assets[index.cols],
                    "prob_up": values,
                }
            )
            .pivot(index="date", columns="asset", values="prob_up")
            .sort_index()
        )
