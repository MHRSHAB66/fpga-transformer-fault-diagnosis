"""SP03 follow-up model zoo and analytic cost counter.

Every model maps tokens [B, L, 8] (z-scored, mean-aggregated windows; L = window / factor)
to 4 logits. `build(spec)` builds a model from a short spec string; `cost(spec, L)` counts
parameters, MACs, peak activation elements, attention-matrix elements and nonlinear ops
analytically (forward hooks on the actual modules, so the count follows the real model).

Transformer variants use `FlexTransformer`, which keeps the module names of
src.models.transformer_baseline.TransformerBaseline. With the default options it is the same
network: a TransformerBaseline state_dict loads into it and gives identical logits (checked in
tests/test_sp03f_models.py). Options:
  mixer  attn (global multi-head self-attention) | relbias (global attention with a learned
         relative-position bias; used with pe=none) | none (sub-layer removed: x -> LN(x + 0))
         | tokmlp (token-wise MLP d -> 2d -> d in place of attention; 4d^2 weights, the same
         as attention's Q, K, V and output projections) | local<w> (attention restricted to
         |i - j| <= w tokens)
  pe     sin (fixed sinusoidal, as deployed) | none | learned
  amp    0 | 8: 8 standardized ln(sigma) values concatenated to the pooled vector (SP02 head)
  embed  linear (per-token Linear(8, d), as deployed) | conv<k> (Conv1d(8, d, k), same
         length) | stem (Conv k7 s2 -> GELU -> Conv k5 s2: L/4 tokens, CNN front-end)

Spec strings (ID in the follow-up plan in brackets):
  T:d=32,h=4,ff=64,L=1                 deployed T1                                   [T1]
  T:d=32,h=4,ff=64,L=2                 original two-layer baseline (D007)            [T2]
  T:d=64,h=4,ff=128,L=1                wider                                         [T3]
  T:d=32,h=4,ff=64,L=4                 deeper                                        [T4]
  T:...,mixer=none / tokmlp / local8, pe=none / learned, embed=conv7 / stem   ablations
  CNN:N1                               SP03 N1                                       [C1]
  CNN:w=32,48,48                       wider N1 (parameter / MAC matching)           [C2]
  DCNN:c=32,n=6                        dilated CNN, k=3, dilation 1..32              [C3]
  CNNATT:N1                            N1 + one residual 1-head attention block      [H2]
  TOKMLP:d=32                          token-wise MLP + mean pool (no mixing)        [M1]
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

NCH, NCLS = 8, 4


# =========================================================================== transformer
class SinPE(nn.Module):
    def __init__(self, d, max_len, dropout):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class LearnedPE(nn.Module):
    def __init__(self, d, max_len, dropout):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.normal_(self.pe, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class NoPE(nn.Module):
    def __init__(self, d, max_len, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x)


class TokenMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        return self.net(x)


class RelBiasAttention(nn.Module):
    """Multi-head self-attention with a learned per-head bias on the clipped relative distance
    i - j (distances beyond max_dist share the edge bucket). With pe=none the block needs no
    absolute position and is shift-equivariant up to the window edges. Same weights as
    nn.MultiheadAttention plus h (2 max_dist + 1) biases."""

    def __init__(self, d, h, dropout, max_dist=64):
        super().__init__()
        self.num_heads, self.max_dist, self.p = h, max_dist, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.rel_bias = nn.Parameter(torch.zeros(h, 2 * max_dist + 1))

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, d // self.num_heads).permute(
            2, 0, 3, 1, 4)
        i = torch.arange(L, device=x.device)
        rel = (i[None, :] - i[:, None]).clamp(-self.max_dist, self.max_dist) + self.max_dist
        bias = self.rel_bias[:, rel].unsqueeze(0).to(q.dtype)                # [1, h, L, L]
        o = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.p if self.training else 0.0)
        return self.out_proj(o.transpose(1, 2).reshape(B, L, d))


class Block(nn.Module):
    """Post-norm block with the same names as TransformerEncoderBlock."""

    def __init__(self, d, h, ff, dropout, mixer):
        super().__init__()
        self.mixer = mixer
        self.window = int(mixer[5:]) if mixer.startswith("local") else None
        if mixer == "attn" or self.window is not None:
            self.self_attention = nn.MultiheadAttention(d, h, dropout=dropout, batch_first=True)
        elif mixer == "relbias":
            self.rel_attention = RelBiasAttention(d, h, dropout)
        elif mixer == "tokmlp":
            self.token_mlp = TokenMLP(d)
        elif mixer != "none":
            raise ValueError(mixer)
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(d)
        self.feedforward = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(ff, d))
        self.feedforward_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(d)
        self._mask = None

    def _local_mask(self, L, device):
        if self._mask is None or self._mask.shape[0] != L or self._mask.device != device:
            i = torch.arange(L, device=device)
            self._mask = (i[None, :] - i[:, None]).abs() > self.window     # True = blocked
        return self._mask

    def forward(self, x):
        if self.mixer == "none":
            a = torch.zeros_like(x)
        elif self.mixer == "tokmlp":
            a = self.token_mlp(x)
        elif self.mixer == "relbias":
            a = self.rel_attention(x)
        else:
            mask = self._local_mask(x.size(1), x.device) if self.window is not None else None
            a, _ = self.self_attention(x, x, x, attn_mask=mask, need_weights=False)
        x = self.attention_norm(x + self.attention_dropout(a))
        return self.feedforward_norm(x + self.feedforward_dropout(self.feedforward(x)))


class ConvEmbed(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.conv = nn.Conv1d(NCH, d, k, padding=k // 2)

    def forward(self, x):                      # [B, L, 8] -> [B, L, d]
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class StemEmbed(nn.Module):
    """CNN front-end: two strided convolutions, L -> L/4 tokens."""

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(NCH, d, 7, stride=2, padding=3), nn.BatchNorm1d(d),
                                 nn.GELU(), nn.Conv1d(d, d, 5, stride=2, padding=2))

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def amp_linear(fc, n_amp):
    """Linear(in + n_amp, out): the pooled columns copy fc and the amplitude columns start at
    zero, so the amplitude-aware model equals the plain one at initialization (as in SP02)."""
    new = nn.Linear(fc.in_features + n_amp, fc.out_features)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :fc.in_features].copy_(fc.weight)
        new.bias.copy_(fc.bias)
    return new


class FlexTransformer(nn.Module):
    def __init__(self, d=32, h=4, ff=64, L=1, dropout=0.1, max_len=8192, mixer="attn",
                 pe="sin", embed="linear", amp=0):
        super().__init__()
        if embed == "linear":
            self.input_projection = nn.Linear(NCH, d)
        elif embed.startswith("conv"):
            self.input_projection = ConvEmbed(d, int(embed[4:]))
        elif embed == "stem":
            self.input_projection = StemEmbed(d)
        else:
            raise ValueError(embed)
        self.positional_encoding = {"sin": SinPE, "learned": LearnedPE, "none": NoPE}[pe](
            d, max_len, dropout)
        self.encoder_layers = nn.ModuleList([Block(d, h, ff, dropout, mixer) for _ in range(L)])
        self.classifier = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(d // 2, NCLS))
        self.n_amp = amp
        if amp:
            self.classifier[1] = amp_linear(self.classifier[1], amp)

    def pooled(self, x):
        x = self.positional_encoding(self.input_projection(x))
        for layer in self.encoder_layers:
            x = layer(x)
        return x.mean(dim=1)

    def forward(self, x, amp=None):
        h = self.pooled(x)
        if not self.n_amp:
            return self.classifier(h)
        ln, fc1, act, drop, fc2 = self.classifier
        return fc2(drop(act(fc1(torch.cat([ln(h), amp], dim=-1)))))


# =========================================================================== CNN family
def _blk(ci, co, k, s, dil=1):
    return [nn.Conv1d(ci, co, k, stride=s, padding=dil * (k // 2), dilation=dil),
            nn.BatchNorm1d(co), nn.ReLU()]


class CNN(nn.Module):
    """N1 when w=(16, 32, 32): conv k7 s1, k5 s2, k5 s2 (BN + ReLU) -> GAP -> Linear."""

    def __init__(self, w=(16, 32, 32), dropout=0.1, amp=0):
        super().__init__()
        self.f = nn.Sequential(*_blk(NCH, w[0], 7, 1), *_blk(w[0], w[1], 5, 2),
                               *_blk(w[1], w[2], 5, 2))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(w[2], NCLS)
        self.n_amp = amp
        if amp:
            self.head = amp_linear(self.head, amp)

    def features(self, x):
        return self.f(x.transpose(1, 2))       # [B, C, L/4]

    def forward(self, x, amp=None):
        h = self.drop(self.features(x).mean(dim=2))
        return self.head(torch.cat([h, amp], dim=-1) if self.n_amp else h)


class DilatedCNN(nn.Module):
    """Stem conv k7 -> n residual blocks (k=3, dilation 2^i) -> GAP -> Linear.
    Receptive field (tokens) = 7 + 2 * sum(2^i) = 7 + 2 (2^n - 1)."""

    def __init__(self, c=32, n=6, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(*_blk(NCH, c, 7, 1))
        self.blocks = nn.ModuleList([nn.Sequential(*_blk(c, c, 3, 1, dil=2 ** i))
                                     for i in range(n)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(c, NCLS)

    def forward(self, x):
        h = self.stem(x.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)
        return self.head(self.drop(h.mean(dim=2)))


class CNNAttention(nn.Module):
    """N1 features + one residual post-norm 1-head self-attention block (no FFN) -> GAP."""

    def __init__(self, w=(16, 32, 32), heads=1, dropout=0.1, use_attention=True):
        super().__init__()
        self.cnn = CNN(w, dropout)
        self.use_attention = use_attention
        d = w[2]
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = self.cnn.features(x).transpose(1, 2)            # [B, L/4, d]
        if self.use_attention:
            a, _ = self.attn(h, h, h, need_weights=False)
            h = self.norm(h + a)
        return self.cnn.head(self.cnn.drop(h.mean(dim=1)))


class TokMLPPool(nn.Module):
    """Token-wise MLP (no interaction between time steps) + mean pool: the 'no mixing' floor."""

    def __init__(self, d=32, ff=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NCH, d), nn.GELU(), nn.Linear(d, ff), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(ff, d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(),
                                  nn.Linear(d // 2, NCLS))

    def forward(self, x):
        return self.head(self.net(x).mean(dim=1))


# =========================================================================== specs
def parse(spec):
    kind, _, rest = spec.partition(":")
    kw, last = {}, None
    if "=" in rest:
        for item in rest.split(","):      # a value may itself contain commas (w=32,48,48)
            if "=" in item:
                last, v = item.split("=", 1)
                kw[last] = v
            elif last is not None:
                kw[last] += "," + item        # a leading bare name (CNN:N1,amp=8) is kept in rest
    return kind, rest, kw


def _num(v):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def build(spec, max_len=8192):
    kind, rest, kw = parse(spec)
    kw = {k: _num(v) for k, v in kw.items()}
    if kind == "T":
        return FlexTransformer(max_len=max_len, **kw)
    if kind == "CNN":
        w = (16, 32, 32) if rest.startswith("N1") else tuple(int(v) for v in str(kw["w"]).split(","))
        return CNN(w, amp=int(kw.get("amp", 0)))
    if kind == "DCNN":
        return DilatedCNN(**kw)
    if kind == "CNNATT":
        return CNNAttention() if rest == "N1" else CNNAttention(**kw)
    if kind == "CNNNOATT":                 # same module, attention bypassed (matched control)
        return CNNAttention(use_attention=False)
    if kind == "TOKMLP":
        return TokMLPPool(**kw)
    raise ValueError(spec)


# =========================================================================== cost
def cost(spec, L=256, model=None):
    """Analytic per-window cost at sequence length L (batch 1, inference)."""
    m = (model or build(spec, max_len=max(L, 8192))).eval()
    acc = {"mac": 0, "attn_mac": 0, "attn_matrix_elems": 0, "softmax_exp": 0,
           "layernorm_elems": 0, "gelu": 0, "relu": 0, "peak_act_elems": 0}
    hooks = []

    def track(out):
        n = out.numel() if torch.is_tensor(out) else 0
        acc["peak_act_elems"] = max(acc["peak_act_elems"], n)

    def on(mod, inp, out):
        x = inp[0] if inp else None
        if isinstance(mod, nn.Linear) and getattr(mod, "_in_attention", False):
            pass                                  # counted in the attention entry
        elif isinstance(mod, nn.Linear):
            acc["mac"] += x.numel() // x.shape[-1] * mod.in_features * mod.out_features
        elif isinstance(mod, nn.Conv1d):
            acc["mac"] += out.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0]
        elif isinstance(mod, (nn.MultiheadAttention, RelBiasAttention)):
            Lq, d = x.shape[1], x.shape[2]
            blk = getattr(mod, "_window", None)
            keys = Lq if blk is None else min(Lq, 2 * blk + 1)
            acc["mac"] += 4 * Lq * d * d                      # Q, K, V and output projections
            acc["attn_mac"] += 2 * Lq * keys * d              # scores and attention x V
            acc["attn_matrix_elems"] += mod.num_heads * Lq * keys
            acc["softmax_exp"] += mod.num_heads * Lq * keys
        elif isinstance(mod, nn.LayerNorm):
            acc["layernorm_elems"] += x.numel()
        elif isinstance(mod, nn.GELU):
            acc["gelu"] += x.numel()
        elif isinstance(mod, nn.ReLU):
            acc["relu"] += x.numel()
        track(out[0] if isinstance(out, tuple) else out)

    for mod in m.modules():
        if isinstance(mod, RelBiasAttention):
            mod.qkv._in_attention = mod.out_proj._in_attention = True
        if isinstance(mod, Block) and mod.window is not None:
            mod.self_attention._window = mod.window
        if isinstance(mod, (nn.Linear, nn.Conv1d, nn.MultiheadAttention, RelBiasAttention,
                            nn.LayerNorm, nn.GELU, nn.ReLU)):
            hooks.append(mod.register_forward_hook(on))
    n_amp = getattr(m, "n_amp", 0)
    with torch.no_grad():
        m(torch.zeros(1, L, NCH), torch.zeros(1, n_amp)) if n_amp else m(torch.zeros(1, L, NCH))
    for h in hooks:
        h.remove()
    params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    # BatchNorm folds into the preceding convolution for inference: not counted as MACs
    acc["total_mac"] = acc["mac"] + acc["attn_mac"]
    acc["params"] = int(params)
    acc["param_bytes_int8"] = int(params)
    acc["param_bytes_int10_packed16"] = int(2 * params)
    acc["L"] = L
    return acc
