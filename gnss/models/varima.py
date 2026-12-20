import numpy as np
from threadpoolctl import threadpool_limits

from gnss.config import H


def forecast(obs, train_end, days, window, lags=3):
    if window < lags + 1:
        raise ValueError("The window must include at least lags + 1 time steps")
    train = obs[:train_end].reshape(train_end, -1).astype("f8")
    diff = np.diff(train, axis=0)
    if not np.isfinite(diff).any(axis=0).all():
        raise ValueError("VARIMA needs adjacent training observations for each station and component")
    mu = np.nanmean(diff, axis=0)
    sd = np.maximum(np.nanstd(diff, axis=0), 1e-6)
    z = np.nan_to_num((diff - mu) / sd)
    x = np.column_stack([z[lags - i : -i] for i in range(1, lags + 1)])
    y = z[lags:]
    penalty = 0.01 * len(x)
    idx = days[:, None] + np.arange(-window, 0)
    history = obs[idx].reshape(len(days), window, -1)
    valid = ~np.isnan(history)
    last = np.maximum.accumulate(np.where(valid, np.arange(window)[None, :, None], 0), axis=1)
    levels = np.take_along_axis(history, last[:, -lags - 1 :], axis=1)
    initial = np.nan_to_num(levels[:, -1]).astype("f8")
    recent = np.nan_to_num((np.diff(history[:, -lags - 1 :], axis=1) - mu) / sd)
    inputs = recent[:, ::-1].reshape(len(days), -1)
    forecasts = []
    with threadpool_limits(limits=4):
        coef = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)
        error = y - x @ coef
        for _ in range(H):
            step = inputs @ coef
            initial = initial + step * sd + mu
            forecasts.append(initial.reshape(len(days), obs.shape[1], 3))
            inputs = np.column_stack([step, inputs[:, : -len(mu)]])
        covariance = np.cov(error.T)
    params = dict(coef=coef, covariance=covariance, mean=mu, std=sd, lags=lags, ridge=penalty)
    return np.stack(forecasts, axis=2).astype("f4"), params
