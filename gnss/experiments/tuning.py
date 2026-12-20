import json
from dataclasses import asdict, replace
from time import perf_counter

import optuna
import pandas as pd

from gnss.training.checkpoints import fit

SPACE = dict(
    batch=[8, 16, 32, 64],
    hidden=[32, 64, 128, 256],
    lstm=[64, 128, 256, 512],
    lr=[0.0005, 0.001, 0.002, 0.005, 0.01],
    dropout=[0.1, 0.2, 0.25, 0.3, 0.4],
    depth=[2, 3, 4],
    heads=[4, 8],
    alpha=[0.05, 0.1, 0.2],
    beta=[0.05, 0.1, 0.2],
    gamma=[0.01, 0.05, 0.1],
    delta=[0.005, 0.01, 0.02],
)


def optimize(cfg, run, method, trials, trial_epochs, score_trial, *, loss_study=False):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = SPACE.copy()
    if loss_study:
        keys = {"batch", "lr", "dropout"}
        if cfg.loss == "direction":
            keys.update(("alpha", "beta", "gamma", "delta"))
        space = {key: values for key, values in space.items() if key in keys}
    elif cfg.model == "gcn_lstm":
        space.pop("heads")
    if method == "grid":
        sampler = optuna.samplers.GridSampler(space, seed=run.seed)
    elif method == "random":
        sampler = optuna.samplers.RandomSampler(seed=run.seed)
    elif method == "tpe":
        sampler = optuna.samplers.TPESampler(seed=run.seed, n_startup_trials=min(5, max(1, trials // 3)))
    else:
        raise ValueError(f"Unknown optimizer: {method}")
    optimizer = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial):
        params = {key: trial.suggest_categorical(key, vals) for key, vals in space.items()}
        return score_trial(trial.number, replace(cfg, **params), replace(run, epochs=trial_epochs))

    optimizer.optimize(objective, n_trials=trials)
    return replace(cfg, **optimizer.best_params), optimizer


def search(net, cfg, run, folder, method, trials, trial_epochs, *, loss_study=False):
    folder.mkdir(parents=True, exist_ok=True)

    def score_trial(index, trial_cfg, trial_run):
        print(f"[Search] {method} | {folder.parent.name} | Trial {index + 1}/{trials}", flush=True)
        result = fit(net, trial_cfg, trial_run, folder / f"trial_{index:03}", save=False)
        return result["val_loss"]

    start = perf_counter()
    selected, optimizer = optimize(
        cfg, run, method, trials, trial_epochs, score_trial, loss_study=loss_study
    )
    optimizer.trials_dataframe().to_csv(folder / "trials.csv", index=False)
    seconds = perf_counter() - start
    summary = dict(
        method=method,
        validation_loss=optimizer.best_value,
        seconds=seconds,
        hours=seconds / 3600,
        trials=len(optimizer.trials),
        best_trial=optimizer.best_trial.number,
        **asdict(selected),
    )
    (folder / "selected.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return selected, summary


def compare_samplers(net, cfg, run, folder, trials, trial_epochs):
    rows = []
    for method in ("grid", "random", "tpe"):
        _, row = search(net, cfg, run, folder / method, method, trials, trial_epochs)
        rows.append(row)
        pd.DataFrame(rows).to_csv(folder / "search_summary.csv", index=False)
