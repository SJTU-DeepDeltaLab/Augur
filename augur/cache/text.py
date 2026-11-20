"""Text cache (Wan backbone only): umT5 embeddings of the training prompt of every clip.

    torchrun --nproc_per_node <gpus> -m augur.cache.text --data data --out cache/text --model <Wan2.2-TI2V-5B-Diffusers>

Protocol of the diffusers Wan pipeline (``_get_t5_prompt_embeds``): ``prompt_clean`` ->
tokenizer (max_length 512, padding to max_length, no truncation: a prompt longer than 512
tokens raises) -> umT5 encoder in bf16 -> truncated to the real length; training pads with
zeros to 512, as ``encode_prompt`` does at generation time. Prompts = ``prompts.rich_prompt``
with the frozen camera bins.

Output (``--out``, must be new or empty): ``text.u16`` (N,Lmax,4096) bf16 bit patterns,
``text_len.npy``, ``meta.json`` (sid order = row order) and ``prompts.jsonl``.
Cosmos3 does not use this cache (its token ids are computed when training starts).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def require_empty_output(path):
    """Rank 0 refuses to write into an existing non-empty directory (other ranks wait at the first barrier)."""
    if int(os.environ.get("RANK", "0")) != 0:
        return
    p = Path(path)
    if p.is_symlink() or (p.exists() and (not p.is_dir() or any(p.iterdir()))):
        raise FileExistsError(f"the text cache is written only into a new or empty directory: {p}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="cache/text")
    ap.add_argument("--model", required=True, help="Wan2.2-TI2V-5B diffusers directory (tokenizer + text_encoder)")
    ap.add_argument("--bs-text", type=int, default=32, help="encoder batch size")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true", help="run on CPU (small runs)")
    a = ap.parse_args()
    require_empty_output(a.out)

    import numpy as np
    import torch
    import torch.distributed as dist
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    from transformers import AutoTokenizer, UMT5EncoderModel

    from augur.data.prompts import cuts_from_rows, rich_prompt

    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("gloo" if a.cpu else "nccl")
    if a.cpu:
        dev = "cpu"
    else:
        torch.cuda.set_device(local)
        dev = f"cuda:{local}"
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(data / "metadata.jsonl") as f:
        rows = [json.loads(line) for line in f]
    cuts = cuts_from_rows(rows)
    rows.sort(key=lambda r: r["sid"])
    if a.limit:
        rows = rows[: a.limit]
    N = len(rows)
    t0 = time.time()
    prompts = [prompt_clean(rich_prompt(r, cuts)) for r in rows]
    tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
    lens_all = [int(sum(tok(p, add_special_tokens=True)["attention_mask"])) for p in prompts[rank::world]]
    mx = torch.tensor([max(lens_all) if lens_all else 0], device=dev)
    if world > 1:
        dist.all_reduce(mx, op=dist.ReduceOp.MAX)
    if int(mx.item()) > 512:
        raise RuntimeError(f"a prompt has {int(mx.item())} > 512 tokens; prompts are never truncated")
    lmax = int((int(mx.item()) + 31) // 32 * 32)
    if rank == 0:
        np.memmap(out / "text.u16", dtype=np.uint16, mode="w+", shape=(N, lmax, 4096)).flush()
        with open(out / "prompts.jsonl", "w") as f:
            for r, p in zip(rows, prompts, strict=True):
                f.write(json.dumps({"sid": r["sid"], "prompt": p}, ensure_ascii=False) + "\n")
    if world > 1:
        dist.barrier()
    tm = np.memmap(out / "text.u16", dtype=np.uint16, mode="r+", shape=(N, lmax, 4096))
    te = UMT5EncoderModel.from_pretrained(a.model, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(dev).eval()
    mine = list(range(rank, N, world))
    my_len = {}
    with torch.no_grad():
        for i in range(0, len(mine), a.bs_text):
            idx = mine[i:i + a.bs_text]
            ti = tok([prompts[k] for k in idx], padding="max_length", max_length=512, truncation=False,
                     add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
            ids, mask = ti.input_ids.to(dev), ti.attention_mask.to(dev)
            seq = mask.gt(0).sum(dim=1).long()
            emb = te(ids, mask).last_hidden_state.to(torch.bfloat16)
            for k, e, n in zip(idx, emb, seq, strict=True):
                n = int(n)
                if n > lmax:
                    raise RuntimeError(f"{rows[k]['sid']}: text length {n} > Lmax {lmax}")
                tm[k, :n] = e[:n].view(torch.uint16).cpu().numpy()
                my_len[k] = n
            if (i // a.bs_text) % 100 == 0:
                print(f"[text r{rank}] {i + len(idx)}/{len(mine)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    tm.flush()
    (out / f"part_r{rank}.json").write_text(json.dumps({str(k): v for k, v in my_len.items()}))
    if world > 1:
        dist.barrier()
    if rank == 0:
        tl = np.zeros(N, np.int32)
        for r in range(world):
            for k, v in json.loads((out / f"part_r{r}.json").read_text()).items():
                tl[int(k)] = v
        if (tl == 0).any():
            raise RuntimeError(f"{int((tl == 0).sum())} rows were not written")
        np.save(out / "text_len.npy", tl)
        meta = {"sids": [r["sid"] for r in rows], "N": N, "lmax": lmax, "text_shape": [N, lmax, 4096], "dtype": "bf16 bit patterns stored as uint16",
                "text_len_min": int(tl.min()), "text_len_max": int(tl.max()), "prompt": "augur.data.prompts.rich_prompt (frozen camera bins)",
                "protocol": "diffusers Wan pipeline: prompt_clean + umT5 (512, no truncation, cut to the real length, zero-padded to 512 in training)",
                "minutes": round((time.time() - t0) / 60, 1)}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
        print(f"[text] done: {N} rows, Lmax {lmax}, lengths {tl.min()}..{tl.max()}, {meta['minutes']} min", flush=True)
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
