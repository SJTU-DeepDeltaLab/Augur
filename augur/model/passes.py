"""The physicist and painter passes for both backbones (role routing is explicit and immutable).

* ``wan_physicist`` / ``cosmos3_physicist``: first-frame tokens only, physicist adapter,
  one-way attention; return the last-layer first-frame tokens.
* ``wan_painter`` / ``cosmos3_painter``: the ordinary image-to-video pass with the painter
  adapter on *all* tokens (first frame included) and native attention, plus the transport
  map added to the video tokens through ``tr_in``.
* ``anchored_proposals``: per-cell Delta / J offset by their value at tau = 0, so the
  first-frame displacement is exactly zero in training and inference.
"""
from types import SimpleNamespace
import torch
from torch.utils.checkpoint import checkpoint

from augur.model.wan_two_role import wan_forward
from augur.model.heads import cell_proposals


class PaintPair:
    """Route any requested role of a ``LoRAPair`` to the painter adapter ``v``."""

    def __init__(self, pair):
        self.pair = pair

    def __call__(self, base, x, role):
        return self.pair(base, x, 'v')


def wan_physicist(tf, ext, first, text):
    """Physicist pass on Wan: last-layer first-frame tokens (B,n0,C) from latent frame 0 and the text embeddings."""
    return wan_forward(tf, ext, first[:, :, :1], None, None, None, text, want_video=False)[1]


def wan_painter(tf, ext, video, interface, timestep, text):
    """Painter pass on Wan: velocity (B,48,F-1,h,w) of the video latents given the transport map ``interface``."""
    # Both the painter's first and future tokens use its private v adapter.
    # Objects are immutable across checkpoint forwards/backwards.
    view = SimpleNamespace(lora=[{name: PaintPair(pair) for name, pair in layer.items()} for layer in ext.lora],
                           tr_in=ext.tr_in, clock=ext.clock)
    return wan_forward(tf, view, video, interface, timestep, None, text, oneway=False)[0]


def cosmos3_physicist(tf, ext, first, packs):
    """Physicist pass on Cosmos3: last-layer first-frame tokens (B,n0,C); ``packs`` are per-sample ``cosmos3_pack`` dicts."""
    from augur.model.cosmos3_two_role import cosmos3_forward
    return cosmos3_forward(tf, ext, first[:, :, :1], None, None, None, packs, want_video=False)[1]


def cosmos3_painter(tf, ext, video, interface, timestep, packs):
    """Native Cosmos text-causal/vision-bidirectional attention, all vision=v."""
    from augur.model.cosmos3_two_role import cosmos3_layer, _temb
    B, _, frames, height, width = video.shape
    patch = int(tf.config.latent_patch_size)
    hg, wg = height // patch, width // patch
    n0 = hg * wg
    velocities = []
    for b in range(B):
        pk, xb = packs[b], video[b:b + 1]
        length = pk['und_len']
        dtype = tf.proj_in.weight.dtype
        cos, sin = tf.rotary_emb(position_ids=pk['pos'][:, None, :length + frames * n0],
                                device=xb.device, dtype=dtype)
        cos, sin = cos[0], sin[0]
        text = tf.embed_tokens(pk['ids'])
        tokens, _ = tf._patchify_and_pack_latents([xb.to(dtype)])
        first = tf.proj_in(tokens[:n0]).to(text.dtype)
        future = tf.proj_in(tokens[n0:]).to(text.dtype)
        future = future + _temb(tf, timestep[b:b + 1], future)
        if interface is not None:
            future = future + ext.tr_in(interface[b:b + 1]).flatten(2).transpose(1, 2)[0].to(future.dtype)
        rope = (cos[:length], sin[:length], cos[length:length + n0], sin[length:length + n0],
                cos[length + n0:], sin[length + n0:])
        for layer, adapters in zip(tf.layers, ext.lora):
            # paint=True selects v on every visual token; it does not remove
            # the interface above, and does not modify adapter parameters.
            args = (layer, adapters, text, first, future, *rope, False, True)
            if torch.is_grad_enabled():
                text, first, future = checkpoint(cosmos3_layer, *args, use_reentrant=False)
            else:
                text, first, future = cosmos3_layer(*args)
        output = tf.proj_out(tf.norm_moe_gen(future)).reshape(frames - 1, hg, wg, patch, patch, -1)
        velocities.append(torch.einsum('thwpqc->cthpwq', output).reshape(1, -1, frames - 1, height, width))
    return torch.cat(velocities)


def anchored_proposals(ext, hidden, times, features, hg, wg):
    """Enforce D(0)=J(0)=0, with the same definition in train and inference."""
    zero = torch.zeros_like(times[:, :1])
    output = cell_proposals(ext, hidden, torch.cat([zero, times], 1), features, hg, wg).float()
    return output[:, 1:] - output[:, :1]
