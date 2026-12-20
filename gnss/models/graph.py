import numpy as np
from sklearn.neighbors import NearestNeighbors

from gnss.config import Config


class Graph:
    def __init__(self, coords, k=Config.k):
        self.n = len(coords)
        if k < 1 or self.n < 2:
            raise ValueError("The graph needs at least two sites and a positive k")
        self.k = min(self.n - 1, k)
        model = NearestNeighbors(n_neighbors=self.k, algorithm="ball_tree", metric="haversine")
        distances, indices = model.fit(np.radians(coords[:, :2])).kneighbors()
        km = distances * 6371.0
        target, pos = np.where(km <= 3000.0)
        self.distance = km[target, pos]
        self.source, self.target = indices[target, pos], target
        self.weight = 1.0 / (self.distance + 1e-6)
        self.W = np.zeros((self.n, self.n))
        self.W[self.target, self.source] = self.weight

    def stats(self):
        degree = np.bincount(self.target, minlength=self.n)
        return dict(
            k=self.k,
            nodes=self.n,
            edges=len(self.source),
            mean_neighbors=degree.mean(),
            retention=degree.mean() / self.k,
            mean_km=self.distance.mean() if self.distance.size else np.nan,
            complete=int((degree == self.k).sum()),
            min_degree=degree.min(),
        )

    def moran(self, values):
        x = values - np.mean(values)
        if not self.W.sum() or not x.dot(x):
            return np.nan
        return self.n / self.W.sum() * x.dot(self.W @ x) / x.dot(x)
