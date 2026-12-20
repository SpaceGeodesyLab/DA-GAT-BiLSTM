import json
from dataclasses import asdict
from time import perf_counter

import numpy as np

from gnss.analysis.metrics import summarize
from gnss.config import Split
from gnss.models.varima import forecast
from gnss.training.checkpoints import fit
from gnss.training.prediction import predict, save_predictions


def run_neural(net, cfg, run, folder, *, split=Split.TEST, export=False):
    result = fit(net, cfg, run, folder)
    predict(net, run, folder, split=split)
    scores = summarize(net, folder, split=split, export=export)
    return result, scores


def run_varima(net, cfg, run, folder, lags=3):
    folder.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    days = net.origins(2, cfg.window, run.test_limit)
    prediction, params = forecast(net.obs, net.bounds[1], days, cfg.window, lags)
    np.savez(folder / "varima.npz", **params)
    save_predictions(net, days, cfg.window, prediction, folder, cfg.datum, run.test_limit)
    info = dict(
        parameters=params["coef"].size,
        seconds=perf_counter() - start,
        config=asdict(cfg),
        run=asdict(run),
        signature=net.signature,
        order=[lags, 1, 0],
        ridge=params["ridge"],
    )
    (folder / "training.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return info
