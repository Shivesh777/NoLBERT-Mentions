"""The mention head: given a word and the firm's two previous calls, predict how many times the word will be said
(negative binomial count) and hence P(said at least `threshold` times). Identical for every encoder.

Inputs per contract: the word's query embedding q (frozen encoder), the passages of the two previous calls (frozen
encoder, up to 64 each, typed prev1/prev2 x prepared remarks/Q&A), and optionally the 9 word-history features.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_TYPES = 5  # prev1-pres, prev1-qa, prev2-pres, prev2-qa, null slot
N_STATS = 7


class MentionHead(nn.Module):
    def __init__(self, d, n_feats, use_lex, proj=256, hidden=256, dropout=0.1):
        super().__init__()
        self.use_lex = use_lex
        self.pq, self.pp = nn.Linear(d, proj), nn.Linear(d, proj)
        self.type_emb = nn.Embedding(N_TYPES, proj)
        self.ln_q, self.ln_p = nn.LayerNorm(proj), nn.LayerNorm(proj)
        in_dim = 3 * proj + N_STATS + (n_feats if use_lex else 0)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Linear(hidden, 2)
        self.scale = 1 / math.sqrt(proj)

    def forward(self, q, ctx, ctx_type, ctx_mask, call_idx, lex):
        """q (n,d); ctx (B,L,d) unit vectors; ctx_type (B,L) int; ctx_mask (B,L) bool (True = real passage or null slot);
        call_idx (n,) row of ctx for each contract; lex (n,f). Returns log_mu, log_alpha, hidden (n,hidden), extras."""
        P = self.ln_p(self.pp(ctx) + self.type_emb(ctx_type))            # (B,L,proj)
        Q = self.ln_q(self.pq(q))                                         # (n,proj)
        n, L = q.shape[0], ctx.shape[1]
        a = q.new_zeros(n, L)
        raw = q.new_zeros(n, L)
        z = torch.zeros_like(Q)
        for b in torch.unique(call_idx):                                  # contracts of one call share its context
            idx = (call_idx == b).nonzero(as_tuple=True)[0]
            sb = (Q[idx] @ P[b].T * self.scale).masked_fill(~ctx_mask[b], -1e4)
            ab = torch.softmax(sb, dim=-1)
            a[idx] = ab
            z[idx] = ab @ P[b]
            raw[idx] = q[idx] @ ctx[b].T
        m = ctx_mask[call_idx]
        # raw cosine statistics over real passages (types 0-3)
        real = m & (ctx_type[call_idx] < 4)
        has = real.any(-1)
        neg = raw.masked_fill(~real, -2.0)
        top = neg.topk(min(3, neg.shape[1]), dim=-1).values
        cnt = real.sum(-1).clamp(min=1)
        mean = (raw * real).sum(-1) / cnt
        std = (((raw - mean[:, None]) ** 2) * real).sum(-1).div(cnt).sqrt()
        t = ctx_type[call_idx]
        mx1 = raw.masked_fill(~(real & (t < 2)), -2.0).max(-1).values
        mx2 = raw.masked_fill(~(real & (t >= 2)), -2.0).max(-1).values
        stats = torch.stack([neg.max(-1).values, top.clamp(min=-1).mean(-1), mean, std, mx1.clamp(min=-1), mx2.clamp(min=-1), has.float()], -1)
        stats = torch.where(has[:, None], stats, torch.zeros_like(stats))
        feats = [Q, z, Q * z, stats] + ([lex] if self.use_lex else [])
        h = self.mlp(torch.cat(feats, -1))
        o = self.out(h)
        extras = {"attn_prev1": (a * (t < 2)).sum(-1), "attn_pres": (a * ((t == 0) | (t == 2))).sum(-1), "cos_max": stats[:, 0]}
        return o[:, 0], o[:, 1].clamp(-6, 3), h, extras


def nb_logpmf(k, log_mu, log_alpha):
    """log P(N = k) for a negative binomial with mean mu and dispersion alpha (variance mu + alpha mu^2)."""
    r = torch.exp(-log_alpha)
    mu = torch.exp(log_mu)
    return (torch.lgamma(k + r) - torch.lgamma(r) - torch.lgamma(k + 1)
            + r * (torch.log(r) - torch.log(r + mu)) + k * (log_mu - torch.log(r + mu)))


def p_at_least(threshold, log_mu, log_alpha, kmax=10):
    """P(N >= threshold) for integer thresholds 1..kmax."""
    th = threshold.float()
    cdf = torch.zeros_like(log_mu)
    for j in range(kmax):
        jj = torch.full_like(log_mu, float(j))
        cdf = cdf + torch.where(jj < th, torch.exp(nb_logpmf(jj, log_mu, log_alpha)), torch.zeros_like(log_mu))
    return (1 - cdf).clamp(1e-6, 1 - 1e-6)


def loss_fn(log_mu, log_alpha, count, threshold, y, cap=50):
    """NB negative log-likelihood of the count + binary cross-entropy of the event (equal weights)."""
    k = count.float().clamp(max=cap)
    nll = -nb_logpmf(k, log_mu, log_alpha).mean()
    p = p_at_least(threshold, log_mu, log_alpha)
    bce = F.binary_cross_entropy(p, y.float())
    return nll + bce, p


def load_head(path, device="cpu"):
    """A trained head saved by train_head.py (e.g. heads/nolbert_mentions/main_full/head_seed0.pt).

    Returns the model in eval mode and the saved settings: lex_mu and lex_sd (the training means and standard deviations
    of the word-history features, used to standardise them), feats (their names, in order), encoder, run and seed."""
    h = torch.load(path, map_location=device, weights_only=True)
    model = MentionHead(h["d"], h["n_feats"], h["use_lex"], h["proj"], h["hidden"], h["dropout"]).to(device)
    model.load_state_dict(h["state_dict"])
    return model.eval(), h
