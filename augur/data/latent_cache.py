"""Reader of the three training caches (latents, umT5 text, first-frame cells).

One item = the cached video latents of a clip (latent frame 0 only with ``f0_only``), the
cells cache entry and the preprocessed first frame. The Wan backbone
also reads the umT5 text cache (``text`` given); Cosmos3 does not (its prompt token ids are
computed at train start, ``prompts.prompt_tokens``) and gets the ``sid`` instead.

The first frame is the dataset PNG through diffusers ``VideoProcessor(vae_scale_factor).
preprocess(H, W)``, the same class and arguments the generation pipelines use, so the cell
head sees identical inputs in training and inference.

Cache layouts (written by ``augur.cache.*``):
* latents: ``vid.u16`` (N,48,F,h,w) bf16 bit patterns, ``meta.json`` (``sids``, ``shape``, ``token_grid``, ...);
* text: ``text.u16`` (N,Lmax,4096) bf16 bit patterns, ``text_len.npy``, ``meta.json``
  (``sids``, ``text_shape``);
* cells: ``<sid>.npz`` (``obj``, ``rel0``, ``z0``, ``pos``, ``M``, ``Kc``, ``E``, ``res``,
  ``z_ref``, ...), ``meta.json``.
Rows are looked up by sid, so the three caches need not share a row order.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TXT_LEN = 512                                                             # text padded with zeros to the pipeline's max_sequence_length


class LatentCacheDataset:
    """Map-style dataset over ``sids`` (integer index -> dict of numpy arrays)."""

    def __init__(self, sids, cache: Path, text: Path | None, cells: Path, f0_only: bool = False, data_root: Path | None = None,
                 vae_sf: int = 16, hw: tuple | None = None):
        self.sids, self.cache, self.cells, self.f0 = list(sids), Path(cache), Path(cells), f0_only
        self.text = Path(text) if text is not None else None
        self.data_root, self.vae_sf, self.hw = (Path(data_root) if data_root else None), vae_sf, hw
        self.vid = None

    def _open(self):
        # Opened lazily in each worker process; memmaps are never pickled.
        if self.data_root is not None:
            from diffusers.video_processor import VideoProcessor
            self.vp = VideoProcessor(vae_scale_factor=self.vae_sf)
            self.ff = {}
            with open(self.data_root / "metadata.jsonl", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self.ff[r["sid"]] = r["files"]["first_frame"]
        mc = json.loads((self.cache / "meta.json").read_text(encoding="utf-8"))
        self.nwin = int(mc["window_frames"])
        self.crow = {s: i for i, s in enumerate(mc["sids"])}
        sh = tuple(mc["shape"])
        self.vid = np.memmap(self.cache / "vid.u16", dtype=np.uint16, mode="r", shape=sh)
        if self.text is not None:
            mt = json.loads((self.text / "meta.json").read_text(encoding="utf-8"))
            self.trow = {s: i for i, s in enumerate(mt["sids"])}
            self.tm = np.memmap(self.text / "text.u16", dtype=np.uint16, mode="r", shape=tuple(mt["text_shape"]))
            self.tlen = np.load(self.text / "text_len.npy")

    def __len__(self):
        return len(self.sids)

    def text_of(self, sid: str) -> np.ndarray:
        """Cached umT5 embedding of ``sid`` as bf16 bits (max(TXT_LEN, Lmax), 4096), zero padded like ``encode_prompt``."""
        r = self.trow[sid]
        tl = int(self.tlen[r])
        txt = np.zeros((max(TXT_LEN, self.tm.shape[1]), self.tm.shape[2]), np.uint16)
        txt[:tl] = self.tm[r, :tl]
        return txt

    def __getitem__(self, index):
        i = int(index)
        if self.vid is None:
            self._open()
        sid = self.sids[i]
        k = self.crow[sid]
        z = np.load(self.cells / f"{sid}.npz")
        it = {"vid": np.array(self.vid[k][:, :1] if self.f0 else self.vid[k])}
        if self.text is not None:
            it["txt"] = self.text_of(sid)
        else:
            it["sid"] = sid
        it.update({"idx": i, "obj": z["obj"].astype(np.int64), "rel0": z["rel0"], "z0": z["z0"], "pos": z["pos"], "M": z["M"],
                   "cam": np.concatenate([z["Kc"].ravel(), z["E"][:3].ravel(), z["res"].astype(np.float64), [float(z["z_ref"])]])})
        if self.data_root is not None:
            from PIL import Image
            img = Image.open(self.data_root / self.ff[sid]).convert("RGB")
            it["img"] = self.vp.preprocess(img, height=self.hw[0], width=self.hw[1])[0].numpy().astype(np.float32)   # (3,H,W), [-1,1]
        return it
