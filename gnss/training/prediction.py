import numpy as np
import pandas as pd
import torch

from gnss.analysis.spatial import edge_frame
from gnss.config import H, Config, Split
from gnss.models.graph import Graph

from .checkpoints import restore
from .engine import forward, infer, seed_all


@torch.inference_mode()
def predict(net, run, folder, *, split=Split.TEST):
    seed_all(run.seed)
    model, _ = restore(net, folder, run.device)
    cfg = model.cfg
    days, predictions, attention = infer(net, model, run, split=split)
    save_predictions(
        net, days, cfg.window, predictions, folder, cfg.datum, getattr(run, split.limit_key), split=split
    )
    if split is Split.VALIDATION:
        return
    if attention is not None:
        table = edge_frame(Graph(net.coords, cfg.k), net.sites)
        table["attention"] = attention
        table.to_csv(folder / "attention.csv", index=False)
    next_day = np.array([len(net.dates)])
    pred, _, _, active = forward(net, next_day, model, run.device, forecast=True)
    forecast = pred[0].cpu().numpy()
    age = net.age[-1]
    valid = active[0].cpu().numpy() & (age <= 30)
    values = np.where(valid[:, None], forecast, np.nan)
    frame = pd.DataFrame(values.reshape(-1, 3), columns=["E_mm", "N_mm", "U_mm"])
    frame.insert(0, "target_date", np.tile(net.dates[-1] + np.arange(1, H + 1), len(net.sites)))
    frame.insert(0, "station", np.repeat(net.sites, H))
    frame.to_csv(folder / "next_week.csv", index=False)


def save_predictions(net, days, window, pred, folder, datum=Config.datum, limit=0, *, split=Split.TEST):
    start, stop = net.bounds[split.index : split.index + 2]
    if (days - window < start).any() or (days + H > stop).any():
        raise ValueError(f"History or targets outside the {split.label} period")
    base, y, active = net.targets(days, window, datum=datum)
    if not np.isfinite(pred).all() or pred.shape != y.shape:
        raise ValueError("Invalid forecast output")
    pred = np.where(active[:, :, None, :], pred, np.nan)
    targets = net.dates[days[:, None] + np.arange(H)]
    np.savez(
        folder / split.filename,
        signature=net.signature,
        datum=datum,
        window=window,
        split=split.label,
        **{split.limit_key: limit},
        prediction_mm=pred,
        observation_mm=y,
        baseline_mm=np.where(active[:, :, None], base, np.nan),
        sites=net.sites,
        origin=net.dates[days - 1],
        target_date=targets,
    )
