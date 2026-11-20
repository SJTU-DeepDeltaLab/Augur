"""Two-role forward of a frozen Wan2.2-TI2V-5B transformer.

One frozen ``WanTransformer3DModel``; every linear layer of every block carries a
``LoRAPair`` with a physicist adapter (``p``) and a painter adapter (``v``):

* First-frame tokens (latent frame 0) with the physicist adapter: self-attention over the
  first-frame tokens only (``oneway=True``), so the plan depends on the clean first frame and
  the prompt alone; timestep 0, as for the TI2V conditioning frame. The last-layer
  first-frame tokens are read by the physicist heads.
* Video tokens (latent frames 1...): the input is ``patch_embedding(x) + tr_in(map)``
  (``tr_in`` = the zero-initialised map embedding E_m); output = official ``proj_out``.

In the final method the painter pass is run through ``passes.wan_painter``, which routes
*all* tokens through the painter adapter with full attention (``oneway=False``), i.e. the
ordinary image-to-video pass of the base model plus the map. With zero adapters and zero
``tr_in`` it equals the native forward.

RoPE, AdaLN modulation, RMSNorm, FP32LayerNorm, GELU and output normalisation follow the
diffusers ``WanTransformerBlock`` / ``WanTransformer3DModel`` code line by line. Call under
``torch.autocast("cuda", dtype=torch.bfloat16)`` (bf16 base, fp32 adapters).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diffusers.models.attention_dispatch import dispatch_attention_fn

from augur.model.heads import CellHead, TrajectoryHead
from augur.model.lora import LoRAPair, _get

WAN_LORA_LAYERS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
                   "ffn.net.0.proj", "ffn.net.2")


class _InitOnlyTrajHead(nn.Module):
    """Token-level trajectory head of an earlier design.

    It is constructed by ``_WanAdaptersBase`` and immediately replaced by ``TrajectoryHead`` in
    ``WanAdapters``. It is kept only so that the parameter initialisation (random-number
    stream) matches the original training runs; it never runs and is not in checkpoints.
    """

    def __init__(self, dim: int, n_cell: int, hid: int = 1024, nfreq: int = 12, fmin: float = 0.05, fmax: float = 6.0):
        super().__init__()
        self.n_cell = n_cell
        self.ln = nn.LayerNorm(dim)
        self.wh = nn.Linear(dim, hid)
        self.wt = nn.Linear(2 * nfreq + 1, hid, bias=False)
        self.l2 = nn.Linear(hid, hid)
        self.out = nn.Linear(hid, n_cell * 3)
        self.zout = nn.Linear(hid, n_cell)
        for m in (self.out, self.zout):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.register_buffer("freqs", 2 * math.pi * torch.logspace(math.log10(fmin), math.log10(fmax), nfreq), persistent=False)

    def forward(self, h0: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """h0 (B,n0,dim), tau (B,K) seconds -> (B,n0,K,n_cell,3)."""
        a = self.wh(self.ln(h0.float()))                                   # (B,n0,hid)
        ph = tau.float()[..., None] * self.freqs                           # (B,K,nf)
        b = self.wt(torch.cat([torch.sin(ph), torch.cos(ph), tau.float()[..., None]], -1))   # (B,K,hid)
        x = nn.functional.gelu(a[:, :, None] + b[:, None])
        x = nn.functional.gelu(self.l2(x))
        return self.out(x).unflatten(-1, (self.n_cell, 3))

    def depth0(self, h0: torch.Tensor) -> torch.Tensor:
        """h0 (B,n0,dim) -> per-cell first-frame depth / z_ref (B,n0,n_cell)."""
        return 1.0 + self.zout(nn.functional.gelu(self.wh(self.ln(h0.float()))))


class _WanAdaptersBase(nn.Module):
    """LoRA pairs, map embedding ``tr_in`` and an unused ``clock`` (all zero-initialised).

    The base model is not registered as a sub-module (frozen weights stay out of optimisers and
    checkpoints). ``pix_per_token`` = VAE factor x patch (16 x 2 = 32 for Wan2.2); ``cell`` =
    cell size in pixels; ``in_ch`` = map channels x video frames per latent frame (4 x 4).
    ``clock`` is a frozen, zero-initialised layer that neither pass uses; it is kept for
    checkpoint compatibility.
    """

    def __init__(self, tf: nn.Module, rank: int, pix_per_token: int, cell: int, in_ch: int, alpha: float | None = None):
        super().__init__()
        alpha = alpha if alpha is not None else 2.0 * rank
        self.lora = nn.ModuleList([nn.ModuleDict({n.replace(".", "_"): LoRAPair(_get(blk, n), rank, alpha) for n in WAN_LORA_LAYERS})
                                   for blk in tf.blocks])
        dim = tf.config.num_attention_heads * tf.config.attention_head_dim
        g = pix_per_token // cell
        if g * cell != pix_per_token:
            raise ValueError(f"cell size {cell} does not divide the {pix_per_token} pixels of a token")
        self.g, self.cell, self.in_ch = g, cell, in_ch
        self.tr_in = nn.Conv3d(in_ch, dim, kernel_size=(1, g, g), stride=(1, g, g))
        self.clock = nn.Linear(dim, dim)
        for m in (self.tr_in, self.clock):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.head = _InitOnlyTrajHead(dim, g * g)

    def lora_params(self, e: str) -> list:
        return [p for n, p in self.named_parameters() if n.startswith("lora.") and n.rsplit(".", 1)[-1] in (f"A{e}", f"B{e}")]

    def own_params(self) -> list:
        return [p for n, p in self.named_parameters() if not n.startswith("lora.")]


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = cos[..., 0::2], sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out.type_as(x)


def _attn(q, k, v, backend):
    o = dispatch_attention_fn(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, backend=backend)
    return o.flatten(2, 3).type_as(q)


def wan_block(blk, lo: nn.ModuleDict, h0, hv, enc, tp0, tpv, cos0, sin0, cosv, sinv, oneway: bool):
    """One ``WanTransformerBlock`` with role-routed LoRA.

    ``h0`` (B,n0,C) first-frame tokens (adapter key "p"); ``hv`` (B,nv,C) video tokens (key "v")
    or None; ``enc`` (B,L,C) text after ``text_embedder``; ``tp0`` / ``tpv`` (B,1,6,C) modulation;
    RoPE (1,n,1,D). With ``oneway`` the first-frame tokens attend only to themselves.
    """
    groups = [("p", h0, tp0, cos0, sin0)] + ([("v", hv, tpv, cosv, sinv)] if hv is not None else [])

    def L(name, x, e):
        return lo[name.replace(".", "_")](_get(blk, name), x, e)

    mods = []
    for _, _, tp, _, _ in groups:
        mods.append([t.squeeze(2) for t in (blk.scale_shift_table.unsqueeze(0) + tp.float()).chunk(6, dim=2)])
    a1, a2 = blk.attn1, blk.attn2
    Q, K_, V_ = [], [], []
    for (e, h, _, cos, sin), m in zip(groups, mods):
        x = (blk.norm1(h.float()) * (1 + m[1]) + m[0]).type_as(h)
        q = a1.norm_q(L("attn1.to_q", x, e))
        k = a1.norm_k(L("attn1.to_k", x, e))
        v = L("attn1.to_v", x, e)
        q, k, v = (t.unflatten(2, (a1.heads, -1)) for t in (q, k, v))
        Q.append(_rope(q, cos, sin))
        K_.append(_rope(k, cos, sin))
        V_.append(v)
    be = a1.processor._attention_backend
    if len(groups) > 1:
        k_all, v_all = torch.cat(K_, 1), torch.cat(V_, 1)
        outs = [_attn(Q[0], K_[0], V_[0], be) if oneway else _attn(Q[0], k_all, v_all, be), _attn(Q[1], k_all, v_all, be)]
    else:
        outs = [_attn(Q[0], K_[0], V_[0], be)]
    res = []
    for (e, h, _, _, _), m, o in zip(groups, mods, outs):
        ao = a1.to_out[1](L("attn1.to_out.0", o, e))
        h = (h.float() + ao * m[2]).type_as(h)
        x = blk.norm2(h.float()).type_as(h)
        q = a2.norm_q(L("attn2.to_q", x, e))
        k = a2.norm_k(L("attn2.to_k", enc, e))
        v = L("attn2.to_v", enc, e)
        q, k, v = (t.unflatten(2, (a2.heads, -1)) for t in (q, k, v))
        ao = a2.to_out[1](L("attn2.to_out.0", _attn(q, k, v, a2.processor._attention_backend), e))
        h = h + ao
        x = (blk.norm3(h.float()) * (1 + m[4]) + m[3]).type_as(h)
        f = blk.ffn
        y = f.net[0].gelu(L("ffn.net.0.proj", x, e))
        y = f.net[1](y)
        y = L("ffn.net.2", y, e)
        for mod in f.net[3:]:
            y = mod(y)
        h = (h.float() + y.float() * m[5]).type_as(h)
        res.append(h)
    return res[0], (res[1] if hv is not None else None)


def _emb(ce, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Per-sample timestep (B,) on the official 0..1000 scale -> temb (B,1,C), same path as the official time embedder."""
    e = ce.timesteps_proj(t.flatten())
    tdt = next(iter(ce.time_embedder.parameters())).dtype
    if e.dtype != tdt and tdt != torch.int8:
        e = e.to(tdt)
    return ce.time_embedder(e).type_as(like)[:, None]


def wan_forward(tf, ext: _WanAdaptersBase, x_pic: torch.Tensor, iface: torch.Tensor | None, t_p: torch.Tensor | None, t_r: torch.Tensor | None,
                txt: torch.Tensor, oneway: bool = True, want_video: bool = True):
    """Two-role forward.

    ``x_pic`` (B,48,F,h,w) normalised latents, latent frame 0 = first frame; ``iface``
    (B,in_ch,F-1,Hc,Wc) transport map (None = no map); ``t_p`` / ``t_r`` (B,) in [0,1]; ``txt``
    (B,L,4096). With ``want_video=False`` only the first-frame tokens run (``x_pic`` may hold
    latent frame 0 only). Returns (velocity (B,48,F-1,h,w) or None, last-layer first-frame
    tokens (B,n0,C)).
    """
    B, _, F_, Hh, Ww = x_pic.shape
    p_t, p_h, p_w = tf.config.patch_size
    hg, wg = Hh // p_h, Ww // p_w
    n0 = hg * wg
    if not want_video:
        x_pic = x_pic[:, :, :1]
        F_ = 1
    cos, sin = tf.rope(x_pic)
    tok = tf.patch_embedding(x_pic).flatten(2).transpose(1, 2)            # (B,N,C)
    h0 = tok[:, :n0]
    hv = tok[:, n0:] if want_video else None
    if hv is not None and iface is not None:
        hv = hv + ext.tr_in(iface).flatten(2).transpose(1, 2).to(hv.dtype)
    ce = tf.condition_embedder
    enc = ce.text_embedder(txt)
    zero = torch.zeros(B, device=x_pic.device)
    temb0 = _emb(ce, zero, txt)
    tp0 = ce.time_proj(ce.act_fn(temb0)).unflatten(2, (6, -1))
    tembv = tpv = None
    if hv is not None:
        tembv = _emb(ce, t_p.float() * 1000.0, txt)
        if t_r is not None:
            tembv = tembv + ext.clock(_emb(ce, t_r.float() * 1000.0, txt)).type_as(tembv)
        tpv = ce.time_proj(ce.act_fn(tembv)).unflatten(2, (6, -1))
    cos0, sin0, cosv, sinv = cos[:, :n0], sin[:, :n0], cos[:, n0:], sin[:, n0:]
    for blk, lo in zip(tf.blocks, ext.lora):
        if torch.is_grad_enabled():
            h0, hv = checkpoint(wan_block, blk, lo, h0, hv, enc, tp0, tpv, cos0, sin0, cosv, sinv, oneway, use_reentrant=False)
        else:
            h0, hv = wan_block(blk, lo, h0, hv, enc, tp0, tpv, cos0, sin0, cosv, sinv, oneway)
    if hv is None:
        return None, h0
    shift, scale = (tf.scale_shift_table.unsqueeze(0).to(tembv.device) + tembv.unsqueeze(2)).chunk(2, dim=2)
    hn = (tf.norm_out(hv.float()) * (1 + scale.squeeze(2)) + shift.squeeze(2)).type_as(hv)
    o = tf.proj_out(hn)
    o = o.reshape(B, F_ - 1, hg, wg, p_t, p_h, p_w, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return o.flatten(6, 7).flatten(4, 5).flatten(2, 3), h0


class WanAdapters(_WanAdaptersBase):
    """All trainable additions of Augur on Wan2.2: LoRA pairs, ``tr_in``, ``clock`` and the physicist heads.

    ``head`` = ``TrajectoryHead`` (per-cell proposals Delta, J), ``cell_head`` = ``CellHead``
    (identity codes and first-frame depth). Only ``head_kind="cell"`` (the final design) is
    supported. Construction order matches the original training runs, so a fixed seed gives
    the same initial parameters.
    """

    def __init__(self, tf: nn.Module, rank: int, pix_per_token: int, cell: int, in_ch: int, alpha: float | None = None, d_emb: int = 16,
                 head_kind: str = "cell"):
        super().__init__(tf, rank, pix_per_token, cell, in_ch, alpha)
        dim = tf.config.num_attention_heads * tf.config.attention_head_dim
        dev = self.tr_in.weight.device
        if head_kind != "cell":
            raise ValueError(f"only head_kind='cell' is supported, got {head_kind}")
        self.head_kind = head_kind
        self.cell_head = CellHead(dim, self.g, cell, d_emb=d_emb).to(dev)
        self.head = TrajectoryHead(dim, self.g, self.cell_head.emb.in_channels).to(dev)


def token_times(t: torch.Tensor, F_: int, hg: int, wg: int) -> torch.Tensor:
    """Per-sample noise level t (B,) in [0,1] -> per-token timesteps (B, F*hg*wg) x 1000; first-frame tokens get 0."""
    B = t.shape[0]
    tok = t.float()[:, None].expand(B, F_ * hg * wg).clone() * 1000.0
    tok[:, : hg * wg] = 0.0
    return tok
