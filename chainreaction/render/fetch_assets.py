"""Fetch CC0 HDRIs and PBR textures from Poly Haven for the side-view visual layer.

The renderer looks for assets/textures/{pbr_set}_{diff|rough|nor_gl}_2k.jpg and assets/hdri/{name}.hdr, so files are
saved under those names. Indoor / studio HDRIs only (strong outdoor sun casts hard shadows on table scenes).
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEX = REPO / "assets" / "textures"
HDRI = REPO / "assets" / "hdri"
API = "https://api.polyhaven.com"
CHANNELS = {"diff": "Diffuse", "rough": "Rough", "nor_gl": "nor_gl"}


UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) chainreaction-asset-fetcher"}


def _req(url: str):
    return urllib.request.Request(url, headers=UA)


def _get(url: str):
    with urllib.request.urlopen(_req(url), timeout=60) as r:
        return json.loads(r.read().decode())


def _download(url: str, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(_req(url), timeout=300) as r, open(dst, "wb") as f:
        f.write(r.read())
    return dst.stat().st_size


def fetch_hdris(n: int, want=("indoor", "studio")):
    """Indoor / studio HDRIs only (outdoor sun casts hard shadows that hide the objects)."""
    idx = _get(f"{API}/assets?t=hdris")
    cand = [k for k, v in idx.items()
            if any(c in v.get("categories", []) for c in want)]
    cand.sort()
    got = []
    for name in cand:
        if len(got) >= n:
            break
        if (HDRI / f"{name}_1k.hdr").exists():
            got.append(f"{name}_1k"); continue
        try:
            url = _get(f"{API}/files/{name}")["hdri"]["1k"]["hdr"]["url"]
            sz = _download(url, HDRI / f"{name}_1k.hdr")
            got.append(f"{name}_1k")
            print(f"  HDRI {name:<34} {sz/1e6:.1f}MB", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  skipping HDRI {name}: {type(e).__name__}", flush=True)
    return got


def fetch_textures(n: int, want=("wood", "indoor", "plaster-concrete", "floor")):
    """Sample by category quota and take only one set per name prefix (e.g. asphalt_05/06/07 look the same)."""
    idx = _get(f"{API}/assets?t=textures")
    per = max(1, n // len(want))
    cand, seen_pref = [], set()
    for cat in want:
        picked = 0
        for k in sorted(idx):
            if picked >= per + 2:
                break
            if cat not in idx[k].get("categories", []) or k in cand:
                continue
            pref = k.split("_")[0]          # asphalt_05 / asphalt_06 -> asphalt
            if pref in seen_pref:
                continue
            seen_pref.add(pref); cand.append(k); picked += 1
    got = []
    for name in cand:
        if len(got) >= n:
            break
        if all((TEX / f"{name}_{s}_2k.jpg").exists() for s in CHANNELS):
            got.append(name); continue
        try:
            files = _get(f"{API}/files/{name}")
            if not all(ch in files and "2k" in files[ch] for ch in CHANNELS.values()):
                continue
            tot = 0
            for suf, ch in CHANNELS.items():
                tot += _download(files[ch]["2k"]["jpg"]["url"],
                                 TEX / f"{name}_{suf}_2k.jpg")
            got.append(name)
            print(f"  texture {name:<34} {tot/1e6:.1f}MB", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  skipping texture {name}: {type(e).__name__}", flush=True)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdris", type=int, default=24)
    ap.add_argument("--textures", type=int, default=16)
    a = ap.parse_args()
    print(f"fetching {a.hdris} HDRIs (1k) and {a.textures} texture sets (2k, three channels)")
    h = fetch_hdris(a.hdris)
    t = fetch_textures(a.textures)
    real_t = sorted({f.name.rsplit("_diff_2k.jpg", 1)[0]
                     for f in TEX.glob("*_diff_2k.jpg")
                     if (TEX / f"{f.name.rsplit('_diff_2k.jpg',1)[0]}_rough_2k.jpg").exists()
                     and (TEX / f"{f.name.rsplit('_diff_2k.jpg',1)[0]}_nor_gl_2k.jpg").exists()})
    real_h = sorted(f.stem for f in HDRI.glob("*.hdr"))
    print(f"\n{'='*66}")
    print(f"usable by the renderer: {len(real_t)} texture sets, {len(real_h)} HDRIs")
    print(f"  textures: {real_t}")
    print(f"  HDRI: {real_h}")


if __name__ == "__main__":
    main()
