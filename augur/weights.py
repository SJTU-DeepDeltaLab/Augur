"""Checkpoint I/O: release weight files and training checkpoints.

A training checkpoint (``ckpt_<step>.pt`` / ``ckpt_final.pt`` of ``augur.train``) holds the
trainable additions (``ext``: both LoRA adapters, map embedding, heads; fp32), both AdamW
states, per-rank RNG states and the run contract. A release weight file keeps only what
generation needs::

    {"format": "augur-weights-1", "backbone": "wan" | "cosmos3-edge",
     "step": int, "plan_config": dict, "rank_lora": int, "ext": {name: fp32 tensor}}

``load_weights`` reads either kind and returns the release dictionary.
"""
from __future__ import annotations

from pathlib import Path

import torch

FORMAT = "augur-weights-1"
BACKBONES = ("wan", "cosmos3-edge")


def infer_backbone(ext: dict) -> str:
    """Backbone from the adapter names: Wan blocks carry ``attn1_to_q``, Cosmos3 layers ``self_attn_add_q_proj``."""
    keys = list(ext)
    if any(".attn1_to_q." in k for k in keys):
        return "wan"
    if any(".self_attn_add_q_proj." in k for k in keys):
        return "cosmos3-edge"
    raise ValueError("cannot tell the backbone from the adapter names")


def load_weights(path) -> dict:
    """Load a release weight file or a training checkpoint as a release dictionary (tensors on CPU)."""
    state = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    if state.get("format") == FORMAT:
        return state
    if "ext" not in state or "plan_config" not in state or "step" not in state:
        raise ValueError(f"{path} is neither a release weight file nor a training checkpoint")
    ext = state["ext"]
    backbone = state.get("backbone") or infer_backbone(ext)
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}")
    contract = state.get("contract") or {}
    rank_lora = int(contract.get("args", {}).get("rank_lora", 64))
    return {"format": FORMAT, "backbone": backbone, "step": int(state["step"]),
            "plan_config": dict(state["plan_config"]), "rank_lora": rank_lora, "ext": ext}


def export_weights(src, dst) -> dict:
    """Strip optimiser states, RNG states and the run contract from a training checkpoint; write the release file."""
    weights = load_weights(src)
    weights["ext"] = {k: v.detach().clone().contiguous() for k, v in weights["ext"].items()}
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = dst.with_name("." + dst.name + ".partial")
    torch.save(weights, temporary)
    temporary.replace(dst)
    return weights
