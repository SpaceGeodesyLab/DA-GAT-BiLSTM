import json
from dataclasses import asdict

import pandas as pd
import torch

from gnss.config import Config

from .engine import make_model, train


def fit(net, cfg, run, folder, save=True):
    folder.mkdir(parents=True, exist_ok=True)
    history = []

    def record(row):
        history.append(row)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)

    def checkpoint(step, model, criterion):
        temp = folder / "best.pt.tmp"
        with temp.open("wb") as stream:
            torch.save(
                dict(
                    cfg=asdict(cfg),
                    signature=net.signature,
                    sites=net.sites.tolist(),
                    model=model.state_dict(),
                    criterion=criterion.state_dict(),
                    epoch=step,
                ),
                stream,
            )
        temp.replace(folder / "best.pt")

    result = train(net, cfg, run, on_epoch=record, on_best=checkpoint if save else None)
    result["signature"] = net.signature
    (folder / "training.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def restore(net, folder, device):
    with (folder / "best.pt").open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
    manifest = json.loads((folder / "training.json").read_text(encoding="utf8"))
    if state["cfg"] != manifest["config"] or state["epoch"] != manifest["best_epoch"]:
        raise ValueError("Checkpoint and training manifest do not match")
    if state["signature"] != net.signature:
        raise ValueError("Preprocessing differs from the checkpoint")
    if state["sites"] != net.sites.tolist():
        raise ValueError("Checkpoint station order differs from the input network")
    model, criterion = make_model(net, Config(**state["cfg"]), device)
    model.load_state_dict(state["model"])
    criterion.load_state_dict(state["criterion"])
    return model.eval(), criterion.eval()
