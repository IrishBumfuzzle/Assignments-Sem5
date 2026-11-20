import torch
import torch.nn as nn
import torch.nn.functional as F


def add_self_loops(edge_index, n):
    keep = edge_index[0] != edge_index[1]
    loops = torch.arange(n, device=edge_index.device)
    return torch.cat([edge_index[:, keep], torch.stack([loops, loops])], dim=1)


def symmetrize(edge_index, n):
    both = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    key = torch.unique(both[0] * n + both[1])
    return torch.stack([key // n, key % n])


def scatter_sum(src, index, n):
    out = src.new_zeros((n,) + src.shape[1:])
    return out.index_add_(0, index, src)


def scatter_mean(src, index, n):
    count = scatter_sum(torch.ones(index.numel(), dtype=src.dtype, device=src.device), index, n)
    return scatter_sum(src, index, n) / count.clamp(min=1).view(-1, *([1] * (src.dim() - 1)))


def scatter_max(src, index, n):
    out = src.new_zeros((n,) + src.shape[1:])
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    return out.scatter_reduce(0, idx, src, reduce="amax", include_self=False)


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, edge_index):
        n = x.size(0)
        src, dst = add_self_loops(edge_index, n)
        deg = scatter_sum(torch.ones(dst.numel(), dtype=x.dtype, device=x.device), dst, n)
        norm = deg[src].rsqrt() * deg[dst].rsqrt()
        h = x @ self.weight
        return scatter_sum(h[src] * norm.unsqueeze(-1), dst, n) + self.bias


class SAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edge_index):
        src, dst = edge_index
        agg = scatter_mean(x[src], dst, x.size(0))
        return self.lin_self(x) + self.lin_neigh(agg)


class GATLayer(nn.Module):
    def __init__(self, in_dim, head_dim, heads, attn_dropout=0.0):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.attn_dropout = attn_dropout
        self.lin = nn.Linear(in_dim, heads * head_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, head_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, head_dim))
        self.bias = nn.Parameter(torch.zeros(heads * head_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x, edge_index, return_attention=False):
        n = x.size(0)
        src, dst = add_self_loops(edge_index, n)
        h = self.lin(x).view(n, self.heads, self.head_dim)
        score_src = (h * self.att_src).sum(-1)
        score_dst = (h * self.att_dst).sum(-1)
        e = F.leaky_relu(score_src[src] + score_dst[dst], 0.2)
        ex = (e - scatter_max(e, dst, n)[dst]).exp()
        alpha = ex / scatter_sum(ex, dst, n)[dst]
        used = F.dropout(alpha, self.attn_dropout, self.training)
        out = scatter_sum(h[src] * used.unsqueeze(-1), dst, n).reshape(n, -1) + self.bias
        if return_attention:
            return out, (torch.stack([src, dst]), alpha)
        return out


class RootMLP(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 2)
        self.dropout = dropout

    def forward(self, data):
        root = data.x[data.ptr[:-1]]
        h = F.dropout(F.relu(self.fc1(root)), self.dropout, self.training)
        return self.out(F.relu(self.fc2(h)))


class ConvNet(nn.Module):
    def __init__(self, make_layer, in_dim, hidden, dropout, undirected):
        super().__init__()
        self.conv1 = make_layer(in_dim, hidden)
        self.conv2 = make_layer(hidden, hidden)
        self.news = nn.Linear(in_dim, hidden)
        self.out = nn.Linear(2 * hidden, 2)
        self.dropout = dropout
        self.undirected = undirected

    def forward(self, data):
        x, batch = data.x, data.batch
        edge_index = symmetrize(data.edge_index, x.size(0)) if self.undirected else data.edge_index
        h = F.dropout(F.relu(self.conv1(x, edge_index)), self.dropout, self.training)
        h = F.dropout(F.relu(self.conv2(h, edge_index)), self.dropout, self.training)
        pooled = scatter_max(h, batch, data.num_graphs)
        news = F.relu(self.news(x[data.ptr[:-1]]))
        return self.out(torch.cat([pooled, news], dim=-1))


class BiGCNBranch(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        self.conv1 = GCNLayer(in_dim, hidden)
        self.conv2 = GCNLayer(hidden + in_dim, hidden)
        self.dropout = dropout

    def forward(self, x, edge_index, batch, ptr):
        roots = ptr[:-1]
        c1 = self.conv1(x, edge_index)
        h = F.dropout(F.relu(torch.cat([c1, x[roots][batch]], dim=-1)), self.dropout, self.training)
        c2 = self.conv2(h, edge_index)
        h2 = F.relu(torch.cat([c2, c1[roots][batch]], dim=-1))
        return scatter_mean(h2, batch, ptr.numel() - 1)


class BiGCN(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        self.top_down = BiGCNBranch(in_dim, hidden, dropout)
        self.bottom_up = BiGCNBranch(in_dim, hidden, dropout)
        self.out = nn.Linear(4 * hidden, 2)

    def forward(self, data):
        td = self.top_down(data.x, data.edge_index, data.batch, data.ptr)
        bu = self.bottom_up(data.x, data.edge_index.flip(0), data.batch, data.ptr)
        return self.out(torch.cat([td, bu], dim=-1))


MODELS = ("root_mlp", "gcn", "sage", "gat", "bigcn")


def build_model(name, in_dim, cfg):
    t = cfg["train"]
    hidden, dropout = t.get("hidden", 128), t["dropout"]
    undirected = t["undirected"]
    if name == "root_mlp":
        return RootMLP(in_dim, hidden, dropout)
    if name == "gcn":
        return ConvNet(GCNLayer, in_dim, hidden, dropout, undirected)
    if name == "sage":
        return ConvNet(SAGELayer, in_dim, hidden, dropout, undirected)
    if name == "gat":
        heads = t["gat_heads"]
        attn = t.get("attn_dropout", dropout)
        return ConvNet(lambda i, o: GATLayer(i, o // heads, heads, attn), in_dim, hidden, dropout, undirected)
    if name == "bigcn":
        return BiGCN(in_dim, hidden, dropout)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
