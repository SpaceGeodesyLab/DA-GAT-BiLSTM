import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv

from gnss.config import H


class LagProjection(nn.Module):
    def __init__(self, channels, width, window):
        super().__init__()
        # Initialize one projection per lag and share it across all stations.
        initial = nn.Linear(channels, width)
        self.weight = nn.Parameter(initial.weight.detach().repeat(window, 1, 1))
        self.bias = nn.Parameter(initial.bias.detach().repeat(window, 1))

    def forward(self, x):
        if x.size(1) != self.weight.size(0):
            raise ValueError("Input history differs from the configured window")
        y = torch.einsum("btnf,tdf->btnd", x, self.weight)
        return y + self.bias.to(y.dtype)[None, :, None, :]


class DirectionHead(nn.Module):
    dims = (128, 128, 64)

    def __init__(self, size):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.gates = nn.ModuleDict()
        self.transforms = nn.ModuleDict()
        self.heads = nn.ModuleList()
        for d, width in enumerate(self.dims):
            self.encoders.append(nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.LayerNorm(width)))
            for c, source in enumerate(self.dims):
                if c != d:
                    key = f"{d}_{c}"
                    self.gates[key] = nn.Linear(width + source, width)
                    self.transforms[key] = nn.Linear(source, width)
            self.heads.append(
                nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, H))
            )

    def forward(self, z):
        h = [enc(z) for enc in self.encoders]
        outputs = []
        for d, own in enumerate(h):
            fused = own
            for c, other in enumerate(h):
                if c != d:
                    key = f"{d}_{c}"
                    gate = torch.sigmoid(self.gates[key](torch.cat([own, other], -1)))
                    fused = fused + gate * self.transforms[key](other)
            outputs.append(self.heads[d](fused))
        return torch.stack(outputs, -1)


class GraphLayer(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        dim = cfg.graph_dim
        self.gcn = cfg.model == "gcn_lstm"
        if self.gcn:
            self.conv = GCNConv(width, dim, add_self_loops=False)
        else:
            self.conv = GATv2Conv(
                width,
                dim // cfg.heads,
                heads=cfg.heads,
                dropout=cfg.dropout,
                add_self_loops=False,
                concat=True,
            )
        self.skip = nn.Identity() if width == dim else nn.Linear(width, dim)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, edges, weights, capture):
        alpha = None
        if self.gcn:
            y = self.conv(x, edges, weights)
        elif capture:
            y, (_, alpha) = self.conv(x, edges, return_attention_weights=True)
        else:
            y = self.conv(x, edges)
        z = self.norm(self.skip(x) + F.elu(y))
        return self.dropout(z * torch.sigmoid(self.gate(z))), alpha


class Predictor(nn.Module):
    def __init__(self, channels, graph, cfg):
        super().__init__()
        self.cfg = cfg
        if cfg.model not in ("full", "no_gat", "no_bilstm", "no_da", "gcn_lstm", "gat_transformer"):
            raise ValueError(cfg.model)
        if cfg.graph_dim % cfg.heads or cfg.depth < 1:
            raise ValueError("Invalid GAT width, head count or depth")
        self.spatial = cfg.model != "no_gat"
        self.transformer = cfg.model == "gat_transformer"
        # Add self-loops after computing the directed graph statistics.
        w = torch.as_tensor(graph.W, dtype=torch.float32)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        self.register_buffer("prior", w)
        pairs = torch.stack([torch.from_numpy(graph.source), torch.from_numpy(graph.target)]).long()
        loops = torch.arange(graph.n).repeat(2, 1)
        self.register_buffer("pairs", torch.cat([pairs, loops], dim=1))
        self.register_buffer("weights", torch.cat([w[pairs[1], pairs[0]], torch.ones(graph.n)]))
        self.edge_count = pairs.shape[1]
        width = cfg.hidden if self.spatial else cfg.graph_dim
        features = channels * (2 if self.spatial else 1)
        if cfg.model in ("gcn_lstm", "gat_transformer"):
            projection = nn.Linear(features, width)
        else:
            projection = LagProjection(features, width, cfg.window)
        self.input_proj = nn.Sequential(
            projection,
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
        )
        self.layers = nn.ModuleList()
        if self.spatial:
            for _ in range(cfg.depth):
                self.layers.append(GraphLayer(width, cfg))
                width = cfg.graph_dim
        if self.transformer:
            self.position = nn.Parameter(torch.randn(1, cfg.window, width) * 0.02)
            layer = nn.TransformerEncoderLayer(
                width, cfg.heads, cfg.lstm, cfg.dropout, activation="gelu", batch_first=True
            )
            self.temporal = nn.TransformerEncoder(layer, 2)
            size = width
        else:
            bidir = cfg.model not in ("no_bilstm", "gcn_lstm")
            self.temporal = nn.LSTM(
                width, cfg.lstm, num_layers=2, dropout=cfg.dropout, batch_first=True, bidirectional=bidir
            )
            size = cfg.lstm * (2 if bidir else 1)
            if cfg.model != "gcn_lstm":
                self.attn = nn.MultiheadAttention(size, 8, dropout=cfg.dropout, batch_first=True)
                self.norm = nn.LayerNorm(size)
        if cfg.model in ("no_da", "gat_transformer", "gcn_lstm"):
            self.outputs = nn.ModuleList(nn.Linear(size, H) for _ in range(3))
        else:
            self.direction = DirectionHead(size)

    def spatial_sequence(self, x, capture):
        b, t, n, _ = x.shape
        bt = b * t
        if self.spatial:
            x = torch.cat([x, self.prior @ x], dim=-1)
        x = self.input_proj(x).flatten(0, 2)
        alpha = None
        if self.spatial:
            offsets = torch.arange(bt, device=x.device) * n
            edges = (self.pairs[:, None, :] + offsets[None, :, None]).flatten(1)
            weights = self.weights.repeat(bt)
            for i, layer in enumerate(self.layers):
                x, alpha = layer(x, edges, weights, capture and i == len(self.layers) - 1)
            if alpha is not None:
                alpha = alpha.reshape(bt, -1, self.cfg.heads).float().mean((0, 2))[: self.edge_count]
        return x.reshape(b, t, n, -1), alpha

    def forward(self, x, capture=False):
        b, n, t, _ = x.shape
        sequence, alpha = self.spatial_sequence(x.transpose(1, 2), capture)
        h = sequence.transpose(1, 2).reshape(b * n, t, -1)
        if self.transformer:
            z = self.temporal(h + self.position)[:, -1]
        else:
            seq, _ = self.temporal(h)
            z = seq[:, -1]
            if hasattr(self, "attn"):
                attended, _ = self.attn(seq[:, -1:], seq, seq, need_weights=False)
                z = self.norm(z + attended[:, -1])
        z = z.reshape(b, n, -1)
        if hasattr(self, "direction"):
            out = self.direction(z)
        else:
            out = torch.stack([head(z) for head in self.outputs], -1)
        return out.float(), alpha
