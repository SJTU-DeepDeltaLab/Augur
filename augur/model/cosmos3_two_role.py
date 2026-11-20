"""Two-role forward of a frozen Cosmos3 transformer (Cosmos3-Edge).

``Cosmos3OmniTransformer`` (diffusers) has two paths per layer: the understanding path (text,
causal attention over text only) and the generation path (visual tokens, attending to all
text and all visual tokens), each with its own projections, MLP and norms. The timestep is
not applied through AdaLN but added to the noisy-frame tokens at the input (the condition
frame gets none). The VAE is the Wan2.2 VAE (z = 48, 16x spatial / 4x temporal) and the
latent patch is 2, so each token covers 32 x 32 pixels x 4 frames, the same token grid as
Wan2.2-TI2V-5B; the same latent cache serves both backbones.

Roles:
* First-frame tokens (latent frame 0, clean, no timestep) = physicist: generation-path
  linear layers use adapter ``p``; with ``oneway`` they attend to the text and the
  first-frame tokens only.
* Video tokens (latent frames 1...) = painter: adapter ``v``; input = ``proj_in(x)`` + time
  embedding + ``tr_in(map)``; output = official ``norm_moe_gen`` + ``proj_out``.
* Text: the understanding path is frozen without LoRA. The generation-path K / V that read
  the text (``to_k`` / ``to_v``) get the adapter of the role that issues the query.

Additions are zero-initialised; with zero adapters and ``oneway=False`` the forward equals
the official one. Call under ``torch.autocast("cuda", dtype=torch.bfloat16)``. Samples are
packed one at a time, as in the official pipeline (except ``cosmos3_first_frames``).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diffusers.models.attention_dispatch import dispatch_attention_fn

from augur.model.heads import CellHead, TrajectoryHead
from augur.model.lora import LoRAPair, _get

# All generation-path linear layers plus the generation-path K / V that read the text;
# gate_proj exists only for silu MLPs (not in the relu2 MLP of Cosmos3-Edge), so adapters
# are created for the layers the base model actually has.
COSMOS3_LORA_LAYERS = ("self_attn.add_q_proj", "self_attn.add_k_proj", "self_attn.add_v_proj", "self_attn.to_add_out",
                       "mlp_moe_gen.gate_proj", "mlp_moe_gen.up_proj", "mlp_moe_gen.down_proj", "self_attn.to_k", "self_attn.to_v")
TPF = 4                                                                   # VAE temporal factor (pipeline vae_scale_factor_temporal)


def _has(mod: nn.Module, name: str) -> bool:
    try:
        return isinstance(_get(mod, name), nn.Linear)
    except AttributeError:
        return False


class Cosmos3Adapters(nn.Module):
    """All trainable additions of Augur on Cosmos3 (the base model is not registered as a sub-module).

    Attribute names match ``WanAdapters`` (lora / tr_in / clock / head / cell_head / head_kind /
    g / cell / in_ch). ``dim`` = base ``hidden_size`` (2048 for Edge). Only ``head_kind="cell"``
    is supported.
    """

    def __init__(self, tf: nn.Module, rank: int, pix_per_token: int, cell: int, in_ch: int, alpha: float | None = None, d_emb: int = 16,
                 head_kind: str = "cell"):
        super().__init__()
        alpha = alpha if alpha is not None else 2.0 * rank
        names = [n for n in COSMOS3_LORA_LAYERS if _has(tf.layers[0], n)]
        self.lora_names = names
        self.lora = nn.ModuleList([nn.ModuleDict({n.replace(".", "_"): LoRAPair(_get(layer, n), rank, alpha) for n in names})
                                   for layer in tf.layers])
        dim = int(tf.config.hidden_size)
        g = pix_per_token // cell
        if g * cell != pix_per_token:
            raise ValueError(f"cell size {cell} does not divide the {pix_per_token} pixels of a token")
        self.g, self.cell, self.in_ch = g, cell, in_ch
        self.head_kind = head_kind
        dev = tf.proj_in.weight.device
        self.tr_in = nn.Conv3d(in_ch, dim, kernel_size=(1, g, g), stride=(1, g, g)).to(dev)
        self.clock = nn.Linear(dim, dim).to(dev)
        for m in (self.tr_in, self.clock):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        if head_kind != "cell":
            raise ValueError(f"only head_kind='cell' is supported, got {head_kind}")
        self.cell_head = CellHead(dim, g, cell, d_emb=d_emb).to(dev)
        self.head = TrajectoryHead(dim, g, self.cell_head.emb.in_channels).to(dev)

    def lora_params(self, e: str) -> list:
        return [p for n, p in self.named_parameters() if n.startswith("lora.") and n.rsplit(".", 1)[-1] in (f"A{e}", f"B{e}")]

    def own_params(self) -> list:
        return [p for n, p in self.named_parameters() if not n.startswith("lora.")]


_POS: dict = {}


def cosmos3_pack(tf: nn.Module, ids, n_frames_lat: int, hg: int, wg: int, fps: float, dev) -> dict:
    """Static packing of one sample, with the same helpers and arguments as
    ``Cosmos3OmniPipeline`` (text segment + vision segment).

    ``ids`` = ``tokenize_prompt`` output (with the trailing eos and <|vision_start|>). Position
    ids are computed for the whole video (``n_frames_lat`` latent frames); a first-frame-only
    pass takes the first ``und_len + hg*wg`` of them, so the physicist sees the same positions
    with or without the video. Positions depend only on the token count and are cached.
    """
    ids = torch.as_tensor(ids, dtype=torch.long)
    und_len = int(ids.numel())
    key = (id(tf), und_len, n_frames_lat, hg, wg, float(fps), str(dev))
    if key not in _POS:
        from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import get_3d_mrope_ids_text_tokens, get_3d_mrope_ids_vae_tokens
        cfg = tf.config
        tpos, nxt = get_3d_mrope_ids_text_tokens(num_tokens=und_len, temporal_offset=0, use_float_positions=cfg.enable_fps_modulation)
        vpos, _ = get_3d_mrope_ids_vae_tokens(grid_t=n_frames_lat, grid_h=hg, grid_w=wg,
                                              temporal_offset=nxt + cfg.unified_3d_mrope_temporal_modality_margin,
                                              reset_spatial_indices=cfg.unified_3d_mrope_reset_spatial_ids,
                                              fps=float(fps) if cfg.enable_fps_modulation else None, base_fps=float(cfg.base_fps),
                                              temporal_compression_factor=TPF)
        _POS[key] = torch.cat([tpos, vpos.to(tpos.dtype)], 1).to(dev)
    return {"ids": ids.to(dev), "und_len": und_len, "pos": _POS[key], "F": n_frames_lat}


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (N,h,D); cos / sin (N,D), as in ``Cosmos3AttnProcessor``: x*cos + rotate_half(x)*sin."""
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos[:, None] + rot * sin[:, None]


def _attn(q, k, v, causal: bool, backend):
    return dispatch_attention_fn(q[None], k[None], v[None], is_causal=causal, enable_gqa=True, backend=backend)[0].flatten(-2, -1)


def cosmos3_layer(layer, lo: nn.ModuleDict, hu, h0, hv, cu, su, c0, s0, cv, sv, oneway: bool, paint: bool):
    """One ``Cosmos3VLTextMoTDecoderLayer``. ``hu`` (L,C) text (understanding path, frozen);
    ``h0`` (n0,C) first-frame tokens; ``hv`` (nv,C) video tokens or None. ``paint=True`` is the
    painter pass (adapter ``v`` on every visual token, first frame included, native attention);
    otherwise the first-frame tokens use the physicist adapter ``p``.

    Follows ``Cosmos3VLTextMoTDecoderLayer.forward`` + ``Cosmos3AttnProcessor`` line by line with
    the generation-path linear layers replaced by role-routed LoRA.
    """
    attn = layer.self_attn
    H, KV, D = attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
    be = attn.processor._attention_backend

    def L(name, x, e):
        k = name.replace(".", "_")
        base = _get(layer, name)
        return lo[k](base, x, e) if k in lo else base(x)


    un = layer.input_layernorm(hu)
    qu = _rope(attn.norm_q(attn.to_q(un).view(-1, H, D)), cu, su)
    ku = _rope(attn.norm_k(attn.to_k(un).view(-1, KV, D)), cu, su)
    vu = attn.to_v(un).view(-1, KV, D)
    hu2 = hu + attn.to_out(_attn(qu, ku, vu, True, be))
    hu2 = hu2 + layer.mlp(layer.post_attention_layernorm(hu2))

    groups = [("v" if paint else "p", h0, c0, s0)] + ([("v", hv, cv, sv)] if hv is not None else [])
    txt = {}
    for e in dict.fromkeys(g[0] for g in groups):
        k = attn.norm_k(L("self_attn.to_k", un, e).view(-1, KV, D))
        if attn.k_norm_und_for_gen is not None:
            k = attn.k_norm_und_for_gen(k)
        txt[e] = (_rope(k, cu, su), L("self_attn.to_v", un, e).view(-1, KV, D))
    Q, K_, V_ = [], [], []
    for e, h, c, s in groups:
        x = layer.input_layernorm_moe_gen(h)
        Q.append(_rope(attn.norm_added_q(L("self_attn.add_q_proj", x, e).view(-1, H, D)), c, s))
        K_.append(_rope(attn.norm_added_k(L("self_attn.add_k_proj", x, e).view(-1, KV, D)), c, s))
        V_.append(L("self_attn.add_v_proj", x, e).view(-1, KV, D))
    res = []
    mlp = layer.mlp_moe_gen
    for i, (e, h, _, _) in enumerate(groups):
        kt, vt = txt[e]
        if i == 0 and oneway and not paint:
            o = _attn(Q[0], torch.cat([kt, K_[0]]), torch.cat([vt, V_[0]]), False, be)
        else:
            o = _attn(Q[i], torch.cat([kt] + K_), torch.cat([vt] + V_), False, be)
        h = h + L("self_attn.to_add_out", o, e)
        y = layer.post_attention_layernorm_moe_gen(h)
        if mlp.hidden_act == "relu2":
            y = L("mlp_moe_gen.down_proj", torch.relu(L("mlp_moe_gen.up_proj", y, e)).square(), e)
        else:
            y = L("mlp_moe_gen.down_proj", mlp.act_fn(L("mlp_moe_gen.gate_proj", y, e)) * L("mlp_moe_gen.up_proj", y, e), e)
        res.append(h + y)
    return hu2, res[0], (res[1] if hv is not None else None)


def _temb(tf, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """t (1,) in [0,1] -> (1,C): official ``time_embedder(time_proj(t * 1000 * timestep_scale))``, the term added to noisy-frame tokens."""
    ted = next(tf.time_embedder.parameters()).dtype
    return tf.time_embedder(tf.time_proj(t.float() * 1000.0 * tf.config.timestep_scale).to(ted)).to(like.dtype)


def _rope_b(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Batched RoPE: x (B,S,h,D); cos / sin (B,S,D)."""
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos[:, :, None] + rot * sin[:, :, None]


def cosmos3_layer_first_frames(layer, lo: nn.ModuleDict, hu, h0, cu, su, c0, s0, mask, e: str):
    """Batched first-frame-only layer (used for the extra first frames in training).

    ``hu`` (B,Lm,C) text padded at the end to the longest prompt; ``h0`` (B,n0,C); ``mask``
    (B,1,1,Lm+n0) True for keys that may be attended (padding is masked). Same algorithm as the
    physicist group of ``cosmos3_layer``.
    """
    attn = layer.self_attn
    H, KV, D = attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
    be = attn.processor._attention_backend

    def L(name, x):
        k = name.replace(".", "_")
        base = _get(layer, name)
        return lo[k](base, x, e) if k in lo else base(x)

    un = layer.input_layernorm(hu)
    qu = _rope_b(attn.norm_q(attn.to_q(un).unflatten(-1, (H, D))), cu, su)
    ku = _rope_b(attn.norm_k(attn.to_k(un).unflatten(-1, (KV, D))), cu, su)
    vu = attn.to_v(un).unflatten(-1, (KV, D))
    hu2 = hu + attn.to_out(dispatch_attention_fn(qu, ku, vu, is_causal=True, enable_gqa=True, backend=be).flatten(-2, -1))
    hu2 = hu2 + layer.mlp(layer.post_attention_layernorm(hu2))
    kt = attn.norm_k(L("self_attn.to_k", un).unflatten(-1, (KV, D)))
    if attn.k_norm_und_for_gen is not None:
        kt = attn.k_norm_und_for_gen(kt)
    kt, vt = _rope_b(kt, cu, su), L("self_attn.to_v", un).unflatten(-1, (KV, D))
    x = layer.input_layernorm_moe_gen(h0)
    q = _rope_b(attn.norm_added_q(L("self_attn.add_q_proj", x).unflatten(-1, (H, D))), c0, s0)
    k = _rope_b(attn.norm_added_k(L("self_attn.add_k_proj", x).unflatten(-1, (KV, D))), c0, s0)
    v = L("self_attn.add_v_proj", x).unflatten(-1, (KV, D))
    o = dispatch_attention_fn(q, torch.cat([kt, k], 1), torch.cat([vt, v], 1), attn_mask=mask, is_causal=False, enable_gqa=True, backend=be)
    h = h0 + L("self_attn.to_add_out", o.flatten(-2, -1))
    y = layer.post_attention_layernorm_moe_gen(h)
    mlp = layer.mlp_moe_gen
    if mlp.hidden_act == "relu2":
        y = L("mlp_moe_gen.down_proj", torch.relu(L("mlp_moe_gen.up_proj", y)).square())
    else:
        y = L("mlp_moe_gen.down_proj", mlp.act_fn(L("mlp_moe_gen.gate_proj", y)) * L("mlp_moe_gen.up_proj", y))
    return hu2, h + y


def cosmos3_first_frames(tf, ext: Cosmos3Adapters, x_pic: torch.Tensor, packs: list) -> torch.Tensor:
    """First-frame tokens only, several samples at once.

    Text is padded at the end (positions continue after the last real token and the padding is
    masked for the physicist); the first-frame positions follow each sample's
    ``cosmos3_pack``. Mathematically identical to the per-sample pass (up to bf16 rounding from
    different matmul shapes). x_pic (B,48,>=1,h,w) -> last-layer first-frame tokens (B,n0,C).
    """
    B = x_pic.shape[0]
    p = int(tf.config.latent_patch_size)
    hg, wg = x_pic.shape[-2] // p, x_pic.shape[-1] // p
    n0, dev = hg * wg, x_pic.device
    Ls = [int(pk["und_len"]) for pk in packs]
    Lm = max(Ls)
    ids = torch.zeros(B, Lm, dtype=torch.long, device=dev)
    pos = torch.zeros(3, B, Lm + n0, dtype=packs[0]["pos"].dtype, device=dev)
    for b, (pk, L_) in enumerate(zip(packs, Ls)):
        ids[b, :L_] = pk["ids"]
        pos[:, b, :L_] = pk["pos"][:, :L_]
        pos[:, b, L_:Lm] = pk["pos"][:, L_ - 1:L_] + torch.arange(1, Lm - L_ + 1, device=dev, dtype=pos.dtype)
        pos[:, b, Lm:] = pk["pos"][:, L_:L_ + n0]
    wdt = tf.proj_in.weight.dtype
    cos, sin = tf.rotary_emb(position_ids=pos, device=dev, dtype=wdt)     # (B,Lm+n0,D)
    hu = tf.embed_tokens(ids)
    tok, _ = tf._patchify_and_pack_latents([x_pic[b:b + 1, :, :1].to(wdt) for b in range(B)])
    h0 = tf.proj_in(tok).to(hu.dtype).view(B, n0, -1)
    keep = torch.arange(Lm, device=dev)[None] < torch.tensor(Ls, device=dev)[:, None]
    mask = torch.cat([keep, torch.ones(B, n0, dtype=torch.bool, device=dev)], 1)[:, None, None, :]
    cu, su, c0, s0 = cos[:, :Lm], sin[:, :Lm], cos[:, Lm:], sin[:, Lm:]
    e = "p"
    for layer, lo in zip(tf.layers, ext.lora):
        if torch.is_grad_enabled():
            hu, h0 = checkpoint(cosmos3_layer_first_frames, layer, lo, hu, h0, cu, su, c0, s0, mask, e, use_reentrant=False)
        else:
            hu, h0 = cosmos3_layer_first_frames(layer, lo, hu, h0, cu, su, c0, s0, mask, e)
    return h0


def cosmos3_forward(tf, ext: Cosmos3Adapters | None, x_pic: torch.Tensor, iface: torch.Tensor | None, t_p: torch.Tensor | None, t_r: torch.Tensor | None,
               packs: list, oneway: bool = True, want_video: bool = True):
    """Two-role forward with the same signature and returns as ``wan_two_role.wan_forward``
    (text replaced by per-sample ``cosmos3_pack`` dicts).

    x_pic (B,48,F,h,w) normalised latents, latent frame 0 = first frame; ``iface``
    (B,in_ch,F-1,Hc,Wc) map (None = none); ``t_p`` / ``t_r`` (B,) in [0,1]. With
    ``want_video=False`` only first-frame tokens run (batched through ``cosmos3_first_frames``
    when B > 1). Returns (velocity (B,48,F-1,h,w) or None, last-layer first-frame tokens (B,n0,C)).
    """
    B, _, F_, Hh, Ww = x_pic.shape
    p = int(tf.config.latent_patch_size)
    hg, wg = Hh // p, Ww // p
    n0 = hg * wg
    if not want_video and B > 1:
        return None, cosmos3_first_frames(tf, ext, x_pic, packs)
    vs, h0s = [], []
    for b in range(B):
        pk = packs[b]
        L_ = pk["und_len"]
        xb = x_pic[b:b + 1] if want_video else x_pic[b:b + 1, :, :1]
        Fb = int(xb.shape[2])
        wdt = tf.proj_in.weight.dtype
        cos, sin = tf.rotary_emb(position_ids=pk["pos"][:, None, : L_ + Fb * n0], device=xb.device, dtype=wdt)
        cos, sin = cos[0], sin[0]                                          # (N,D)
        hu = tf.embed_tokens(pk["ids"])
        tok, _ = tf._patchify_and_pack_latents([xb.to(wdt)])

        h0 = tf.proj_in(tok[:n0]).to(hu.dtype)
        hv = tf.proj_in(tok[n0:]).to(hu.dtype) if want_video else None
        if hv is not None:
            add = _temb(tf, t_p[b:b + 1], hv)
            if t_r is not None:
                add = add + ext.clock(_temb(tf, t_r[b:b + 1], hv)).to(hv.dtype)
            hv = hv + add
            if iface is not None:
                hv = hv + ext.tr_in(iface[b:b + 1]).flatten(2).transpose(1, 2)[0].to(hv.dtype)
        rope = (cos[:L_], sin[:L_], cos[L_:L_ + n0], sin[L_:L_ + n0], cos[L_ + n0:], sin[L_ + n0:])
        for layer, lo in zip(tf.layers, ext.lora):
            if torch.is_grad_enabled():
                hu, h0, hv = checkpoint(cosmos3_layer, layer, lo, hu, h0, hv, *rope, oneway, False, use_reentrant=False)
            else:
                hu, h0, hv = cosmos3_layer(layer, lo, hu, h0, hv, *rope, oneway, False)
        h0s.append(h0)
        if hv is not None:
            o = tf.proj_out(tf.norm_moe_gen(hv))
            o = o.reshape(Fb - 1, hg, wg, p, p, -1)
            vs.append(torch.einsum("thwpqc->cthpwq", o).reshape(1, -1, Fb - 1, hg * p, wg * p))
    return (torch.cat(vs) if vs else None), torch.stack(h0s)


def native_velocity(tf, x_pic: torch.Tensor, t_p: torch.Tensor, pk: dict) -> torch.Tensor:
    """Self-check: one sample (1,48,F,h,w) through the official forward, packed like ``Cosmos3OmniPipeline`` -> velocity of latent frames 1... (1,48,F-1,h,w)."""
    _, _, F_, Hh, Ww = x_pic.shape
    p = int(tf.config.latent_patch_size)
    hg, wg = Hh // p, Ww // p
    n0, L_ = hg * wg, pk["und_len"]
    dev = x_pic.device
    out = tf(input_ids=pk["ids"], text_indexes=torch.arange(L_, device=dev), position_ids=pk["pos"], und_len=L_, sequence_length=L_ + F_ * n0,
             vision_tokens=[x_pic.to(torch.bfloat16)], vision_token_shapes=[(F_, hg, wg)],
             vision_sequence_indexes=torch.arange(L_, L_ + F_ * n0, device=dev),
             vision_mse_loss_indexes=torch.arange(L_ + n0, L_ + F_ * n0, device=dev),
             vision_timesteps=torch.full(((F_ - 1) * n0,), float(t_p.flatten()[0]) * 1000.0, device=dev),
             vision_noisy_frame_indexes=[torch.arange(1, F_, device=dev)], return_dict=False)
    return out[0][0][:, :, 1:]
