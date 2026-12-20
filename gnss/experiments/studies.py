import json
from dataclasses import replace

import numpy as np
import pandas as pd

from gnss.analysis.metrics import common_daily, metrics, summarize
from gnss.config import COMPARISON_WINDOW, K_VALUES, WINDOWS, Config, Split
from gnss.models.graph import Graph

from .forecasting import run_neural, run_varima
from .tuning import compare_samplers, search


def scenarios(name, cfg, comparison_window=COMPARISON_WINDOW):
    comparison = replace(cfg, window=comparison_window)
    if name == "loss":
        return [(loss, replace(comparison, loss=loss)) for loss in ("mse", "direction")]
    if name == "ablation":
        return [(m, replace(comparison, model=m)) for m in ("full", "no_gat", "no_bilstm", "no_da")]
    if name == "compare":
        return [
            (m, replace(comparison, model=m)) for m in ("varima", "gcn_lstm", "gat_transformer", "full")
        ]
    if name == "k":
        return [(f"k_{k}", replace(cfg, k=k)) for k in K_VALUES]
    if name == "window":
        return [(f"window_{w}", replace(cfg, window=w)) for w in WINDOWS]
    raise ValueError(name)


def prepare_cases(name, net, cfg, run, folder, options):
    # Complete both loss searches before evaluating either model on the test period.
    cases = []
    for label, variant in scenarios(name, cfg, options.comparison_window):
        path = folder / label
        micro = max(1, min(run.micro, run.micro * Config.window // variant.window))
        evaluation = replace(run, micro=micro)
        if name == "loss":
            variant, _ = search(
                net, variant, evaluation, path / "tpe", "tpe", options.trials, options.trial_epochs,
                loss_study=True,
            )
        cases.append((label, variant, evaluation, path))
    return cases


def select_setting(name, pooled, folder):
    keys = ("mean_component_mae_mm",) if name == "window" else ("rmse_mm", "mae_mm")
    best = min(pooled, key=lambda row: tuple(row[key] for key in (*keys, name)))
    selected = {key: best[key] for key in ("scenario", "split", "window", "k", *keys)}
    (folder / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf8")
    return best[name]


def relative_changes(name, rows, folder):
    table = pd.concat(rows).set_index("axis")
    reference = table[table.scenario == ("mse" if name == "loss" else "full")]
    for key in ("mae_mm", "rmse_mm", "r2"):
        base = table.index.map(reference[key]).to_numpy()
        table[key + "_change_pct"] = (
            100 * (table[key] - base) / np.where(base != 0, np.abs(base), np.nan)
        )
    table["r2_change_points"] = 100 * (table.r2 - table.index.map(reference.r2).to_numpy())
    table.to_csv(folder / "changes.csv")


def run_experiment(name, net, cfg, run, folder, options):
    folder.mkdir(exist_ok=True, parents=True)
    if name == "hpo":
        compare_samplers(net, cfg, run, folder, options.trials, options.trial_epochs)
        return
    split = Split.VALIDATION if name in ("window", "k") else Split.TEST
    cases = prepare_cases(name, net, cfg, run, folder, options)
    rows, pooled = [], []
    for label, variant, evaluation, path in cases:
        print(f"[Experiment] {name} | {label} | {split.label}", flush=True)
        if variant.model == "varima":
            info = run_varima(net, variant, run, path)
            scores = summarize(net, path)
        else:
            if name == "compare" and options.trials:
                variant, _ = search(
                    net, variant, evaluation, path / "tpe", "tpe", options.trials, options.trial_epochs
                )
            info, scores = run_neural(net, variant, evaluation, path, split=split)
        scores["scenario"], scores["window"], scores["k"] = label, variant.window, variant.k
        scores["parameters"], scores["seconds"] = info["parameters"], info["seconds"]
        with np.load(path / split.filename) as f:
            score = metrics(f["prediction_mm"], f["observation_mm"])
        graph = Graph(net.coords, variant.k).stats()
        if split is Split.VALIDATION:
            scores["split"] = score["split"] = split.label
            if graph["k"] != variant.k:
                graph["effective_k"], graph["k"] = graph["k"], variant.k
            if name == "window":
                score["mean_component_mae_mm"] = float(scores.mae_mm.mean())
        rows.append(scores)
        pooled.append(
            dict(
                scenario=label,
                window=variant.window,
                **graph,
                **score,
                parameters=info["parameters"],
                seconds=info["seconds"],
                hours=info["seconds"] / 3600,
            )
        )
        pd.concat(rows).to_csv(folder / "comparison.csv", index=False)
        pd.DataFrame(pooled).to_csv(folder / "pooled.csv", index=False)
    if split is Split.VALIDATION:
        return select_setting(name, pooled, folder)
    if name == "loss":
        common_daily(folder)
    if name in ("loss", "ablation"):
        relative_changes(name, rows, folder)
