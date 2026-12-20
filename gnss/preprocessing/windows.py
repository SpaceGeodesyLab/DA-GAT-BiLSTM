import hashlib

import numpy as np

from gnss.config import AXES, GAP, H, TRAIN_END, VAL_END, Config

from .features import design


class Network:
    def __init__(self, folder):
        self.folder = folder
        digest = hashlib.sha256()
        for name in (
            "screening.csv",
            "quality.csv",
            "features.json",
            "transform.npz",
            "daily.npz",
            "features.npy",
        ):
            with (folder / name).open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        self.signature = digest.hexdigest()
        with np.load(folder / "daily.npz") as f:
            self.sites, self.dates, self.coords, self.obs = (
                f[s] for s in ("sites", "dates", "coords", "obs")
            )
        with np.load(folder / "transform.npz") as f:
            self.anchor, self.age, self.coef, self.mean, self.std = (
                f[s] for s in ("anchor", "age", "coef", "mean", "std")
            )
            self.cols = [f["names"].tolist().index(c + "_obs") for c in AXES]
        self.x = np.load(folder / "features.npy", mmap_mode="r")
        self.bounds = [
            0,
            *np.searchsorted(self.dates, [np.datetime64(TRAIN_END), np.datetime64(VAL_END)]),
            len(self.dates),
        ]
        self.basis = design(np.arange(len(self.dates) + H))
        self._prepare_interpolation()

    def _prepare_interpolation(self):
        # Restrict interpolation to gaps bracketed within each input window.
        day = np.arange(len(self.dates), dtype="i4")[:, None, None]
        right = np.minimum.accumulate(np.where(np.isfinite(self.obs), day, len(day))[::-1], axis=0)[::-1]
        left = day - self.age
        valid = (self.age > 0) & (left >= 0) & (right < len(day)) & (right - left <= GAP + 1)
        t, s, c = np.nonzero(valid)
        lo, hi = left[valid], right[valid]
        weight = (t - lo) / (hi - lo)
        y = self.obs[lo, s, c] * (1 - weight) + self.obs[hi, s, c] * weight
        col = np.asarray(self.cols)[c]
        self._values = np.zeros_like(self.obs)
        self._values[valid] = ((y - self.mean[s, col]) / self.std[s, col]).clip(-10, 10)
        self._right = np.where(valid, right, len(day))
        self._left = left

    def origins(self, split, window, limit=None):
        start, end = self.bounds[split : split + 2]
        days = np.arange(start + window, end - H + 1)
        if not len(days):
            raise ValueError("Split is too short for this window")
        if limit and len(days) > limit:
            days = days[np.linspace(0, len(days) - 1, limit, dtype=int)]
        return days

    def inputs(self, starts, window):
        idx = starts[:, None] + np.arange(-window, 0)
        x = self.x[idx]
        valid = (self._left[idx] >= idx[:, :1, None, None]) & (
            self._right[idx] < starts[:, None, None, None]
        )
        b, t, s, c = np.nonzero(valid)
        x[b, t, s, np.asarray(self.cols)[c]] = self._values[idx[b, t], s, c]
        return x.transpose(0, 2, 1, 3)

    def targets(self, starts, window, forecast=False, datum=Config.datum):
        idx = starts[:, None] + np.arange(H)
        origin = starts - 1
        age = self.age[origin]
        active = age < window
        if datum == "harmonic":
            change = self.basis[idx] - self.basis[origin, None]
            base = self.anchor[origin, :, None] + np.einsum("bht,sct->bshc", change, self.coef)
        else:
            last = (origin[:, None, None] - age).clip(min=0)
            level = self.obs[last, np.arange(len(self.sites))[None, :, None], np.arange(3)]
            if datum == "rolling":
                for c, width in enumerate((7, 7, 15)):
                    recent = self.obs[starts[:, None] + np.arange(-min(window, width), 0), :, c]
                    count = np.isfinite(recent).sum(axis=1)
                    np.divide(
                        np.nansum(recent, axis=1, dtype="f8"), count, where=count > 0, out=level[..., c]
                    )
            elif datum == "train":
                level = np.zeros_like(level)
            elif datum != "origin":
                raise ValueError(datum)
            base = np.broadcast_to(level[:, :, None], (len(starts), len(self.sites), H, 3))
        y = None if forecast else self.obs[idx].transpose(0, 2, 1, 3)
        return np.nan_to_num(base).astype("f4"), y, active
