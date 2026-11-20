"""Training dataset: cached latents + cells + depth targets, and the train / validation lists.

Depth targets (L_z): object cells keep the analytic first-frame depth of the cells cache;
background cells take the mean rendered axial depth (``files.depth0`` of the dataset) of the
pixels that really show background, divided by z_ref (``depth_targets``). Off-centre views
with props (``files.props0``) mark prop pixels as objects first. Background cells without a
reliable rendered depth are excluded from L_z and get a far placeholder depth only for the
transport-map rendering; clips without rendered depth are kept for all other losses.
"""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from augur.data.depth_targets import repair_background_depth
from augur.data.latent_cache import LatentCacheDataset
from augur.geometry import cells as C
from augur.geometry.scene import load_scene

# Sub-directories of a cache root (see ``augur.cache``).
LATENT_DIR, TEXT_DIR, CELLS_DIR = 'latents', 'text', 'cells'
DEFAULT_SPLIT = 'splits/split.json'


class AugurDataset:
    """``LatentCacheDataset`` plus ``sid``, the repaired depth target ``z0`` and its validity mask ``depth_valid``."""

    def __init__(self, sids, rows, cache, text, cells, data, height, width, backend, first_only=False):
        self.original = LatentCacheDataset(sids, Path(cache), Path(text) if backend == 'wan' else None, Path(cells), f0_only=first_only,
                                           data_root=Path(data), vae_sf=16, hw=(height, width))
        self.sids = list(sids)
        self.rows, self.data = {sid: rows[sid] for sid in self.sids}, Path(data)
        self.height, self.width = height, width

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, index):
        item = self.original[index]
        sid = self.sids[index]
        item['sid'] = sid
        z = torch.from_numpy(item['z0'].copy()).float()
        obj = torch.from_numpy(item['obj'])
        valid = (obj >= 0) & torch.isfinite(z) & (z > 0)
        source = self.rows[sid].get('files', {}).get('depth0')
        if source:
            depth = np.load(self.data / source, allow_pickle=False)
            axial = F.interpolate(torch.as_tensor(depth.copy()).float()[None, None],
                                  (self.height, self.width), mode='nearest-exact')[0, 0]
            scene = load_scene(self.data, sid, 1)
            with np.load(self.original.cells / (sid + '.npz'), allow_pickle=False) as cached:
                table_z = float(cached['table_z'])
            who = C.first_frame_cells(scene, self.height, self.width, 'cpu', table_z)['who0']
            prop_source = self.rows[sid]['files'].get('props0')
            if prop_source:
                prop = np.load(self.data / prop_source, allow_pickle=False)
                prop = F.interpolate(torch.as_tensor(prop.copy()).float()[None, None],
                                     (self.height, self.width), mode='nearest-exact')[0, 0].long()
                who = torch.where(prop > 0, prop + len(scene['names']) - 1, who)
            z, valid = repair_background_depth(z, obj, axial, who, float(item['cam'][23]))
        # Missing rendered depth never removes an otherwise usable video.
        # Its background has no reliable surface-depth target. A finite far
        # placeholder is used only to form the appearance condition.
        else:
            z = torch.where(obj < 0, torch.full_like(z, 1e6), z)
        z = torch.where(torch.isfinite(z) & (z > 0), z, torch.full_like(z, 1e6))
        item['z0'] = z.numpy()
        item['depth_valid'] = valid.numpy()
        return item


def collate(items):
    """Stack items into a batch; ``vid`` / ``txt`` become bf16 views, ``pos`` / ``M`` stay per-sample lists."""
    result = {}
    for key in items[0]:
        if key == 'sid':
            result[key] = [row[key] for row in items]
        elif key in ('pos', 'M'):
            result[key] = [torch.from_numpy(np.asarray(row[key])) for row in items]
        else:
            value = torch.from_numpy(np.stack([row[key] for row in items]))
            result[key] = value.view(torch.bfloat16) if key in ('vid', 'txt') else value
    return result


def select_lists(data, cache, train_limit, val_limit, seed, split=DEFAULT_SPLIT):
    """Train / validation sid lists: split file intersected with the completed cache rows.

    Clips flagged in the latent-cache audit (rollout shorter than the video) are excluded. The
    train list is shuffled with ``seed``, the validation list with the fixed seed 1026 (so the
    validation subset is a fixed prefix). Returns (rows, train, val, latent meta, cells meta,
    raw split bytes).
    """
    data, cache = Path(data), Path(cache)
    split_raw = (data / split).read_bytes()
    split = json.loads(split_raw)
    rows = {r['sid']: r for r in (json.loads(line) for line in (data / 'metadata.jsonl').open())}
    latents = json.loads((cache / LATENT_DIR / 'meta.json').read_text())
    cells = json.loads((cache / CELLS_DIR / 'meta.json').read_text())
    done = {latents['sids'][int(i)] for i in np.load(cache / LATENT_DIR / 'done_all.npy')}
    eligible = done & set(cells['sids'])
    bad = {x[0] for x in latents.get('checks', {}).get('npz_len_mismatch', []) if x[1] < x[2]}
    assert latents.get('checks', {}).get('n_npz_len_mismatch', 0) <= len(latents.get('checks', {}).get('npz_len_mismatch', [])), 'Incomplete mismatch audit; refuse unverified cache rows'
    eligible -= bad
    assert (latents['height'], latents['width'], latents['window_frames']) == (cells['height'], cells['width'], cells['window_frames'])
    train = [sid for sid in split['sids']['train'] if sid in eligible]
    val = [sid for sid in split['sids']['val'] if sid in eligible]
    assert not set(train) & set(val)
    assert not set(train) & set(split['sids'].get('test', []))
    rng = np.random.default_rng(seed)
    train = [train[i] for i in rng.permutation(len(train))]
    val = [val[i] for i in np.random.default_rng(1026).permutation(len(val))]
    if train_limit:
        train = train[:train_limit]
    if val_limit:
        val = val[:val_limit]
    assert len(train) >= 8 and len(val) >= 4
    return rows, train, val, latents, cells, split_raw
