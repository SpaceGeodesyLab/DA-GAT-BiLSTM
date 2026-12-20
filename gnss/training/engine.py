from __future__ import annotations

import random
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from gnss.config import Config, Split
from gnss.models.graph import Graph
from gnss.models.losses import DirectionLoss
from gnss.models.network import Predictor
from gnss.preprocessing.windows import Network


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.__version__.startswith("2.0."):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.set_num_threads(min(torch.get_num_threads(), 6))


def make_model(net, cfg, device):
    graph = Graph(net.coords, cfg.k)
    model = Predictor(net.x.shape[-1], graph, cfg).to(device)
    criterion = DirectionLoss(cfg).to(device)
    return model, criterion


def batches(starts, size):
    for i in range(0, len(starts), size):
        yield starts[i : i + size]


def forward(net, days, model, device, capture=False, forecast=False):
    base, y, active = net.targets(days, model.cfg.window, forecast, model.cfg.datum)
    x = torch.as_tensor(net.inputs(days, model.cfg.window), device=device)
    base = torch.as_tensor(base, device=device)
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda") and torch.cuda.is_bf16_supported()
    ):
        pred, alpha = model(x, capture=capture)
    y = None if forecast else torch.as_tensor(y, device=device)
    if forecast or model.cfg.datum == "harmonic":
        pred = pred + base
    else:
        y = y - base
    return pred, alpha, y, torch.as_tensor(active, device=device)


def epoch(net, days, model, criterion, run, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion.train(training)
    total = torch.zeros((), device=run.device)

    def denominators(ids):
        _, labels, available = net.targets(ids, model.cfg.window, datum=model.cfg.datum)
        return criterion.denominators(
            torch.as_tensor(labels, device=run.device), torch.as_tensor(available, device=run.device)
        )

    if not training:
        totals = denominators(days)
        if not totals[0].all():
            raise ValueError("Missing validation labels in at least one component")
    with torch.set_grad_enabled(training):
        for index, batch in enumerate(batches(days, model.cfg.batch)):
            if index and index % 20 == 0:
                label = "Train" if training else "Validation"
                print(f"[{label}] {index * model.cfg.batch}/{len(days)} origins", flush=True)
            if training:
                totals = denominators(batch)
                optimizer.zero_grad(set_to_none=True)
                errors = torch.zeros(3, device=run.device)
                counts = torch.zeros_like(errors)
            for ids in batches(batch, run.micro):
                pred, _, y, active = forward(net, ids, model, run.device)
                loss, absolute, count = criterion(pred, y, active, totals)
                if training:
                    loss.backward()
                    errors += absolute
                    counts += count
                total += loss.detach() * (len(batch) if training else len(days))
            if training:
                torch.nn.utils.clip_grad_norm_(
                    [*model.parameters(), *criterion.parameters()], 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                criterion.update(errors, counts)
    return total.item() / len(days)


def train(net: Network, cfg, run, *, on_epoch=None, on_best=None):
    seed_all(run.seed)
    train_days = net.origins(0, cfg.window, run.train_limit)
    val = net.origins(Split.VALIDATION.index, cfg.window, run.val_limit)
    model, criterion = make_model(net, cfg, run.device)
    # Keep the validation objective fixed across epochs and candidate loss weights.
    validation = DirectionLoss(Config(loss=cfg.loss)).to(run.device).eval()
    optimizer = torch.optim.AdamW(
        [*model.parameters(), *criterion.parameters()], lr=cfg.lr, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    best, best_epoch = np.inf, 0
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Train] {cfg.model} {cfg.loss} | {params:,} parameters | "
        f"{len(train_days)} train, {len(val)} validation origins",
        flush=True,
    )
    start = perf_counter()
    rng = np.random.default_rng(run.seed)
    for step in range(1, run.epochs + 1):
        loss = epoch(net, rng.permutation(train_days), model, criterion, run, optimizer)
        score = epoch(net, val, model, validation, run)
        if not np.isfinite([loss, score]).all():
            raise FloatingPointError("Non-finite training or validation loss")
        if on_epoch is not None:
            on_epoch(
                dict(
                    epoch=step,
                    train_loss=loss,
                    val_loss=score,
                    lr=optimizer.param_groups[0]["lr"],
                    seconds=perf_counter() - start,
                    **dict(zip("ENU", criterion.weights().detach().cpu().tolist())),
                )
            )
        print(
            f"[Epoch {step}] Train {loss:.5f} | Validation {score:.5f} | {perf_counter() - start:.1f} s",
            flush=True,
        )
        if score < best:
            best, best_epoch = score, step
            if on_best is not None:
                on_best(step, model, criterion)
        elif step - best_epoch >= run.patience:
            break
        scheduler.step()
    return dict(
        config=asdict(cfg),
        run=asdict(run),
        parameters=params,
        best_epoch=best_epoch,
        train_origins=len(train_days),
        val_origins=len(val),
        val_loss=best,
        seconds=perf_counter() - start,
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name() if run.device.startswith("cuda") else "CPU",
    )


@torch.inference_mode()
def infer(net: Network, model, run, *, split=Split.TEST):
    cfg = model.cfg
    days = net.origins(split.index, cfg.window, getattr(run, split.limit_key))
    results, attention = [], None
    print(f"[{split.label.title()}] Evaluating {len(days)} origins", flush=True)
    for ids in batches(days, run.micro):
        pred, alpha, _, _ = forward(
            net, ids, model, run.device, capture=split is Split.TEST, forecast=True
        )
        results.append(pred.cpu().numpy())
        if alpha is not None:
            if attention is None:
                attention = torch.zeros_like(alpha)
            attention += alpha * (len(ids) / len(days))
    weights = None if attention is None else attention.cpu().numpy()
    return days, np.concatenate(results), weights
