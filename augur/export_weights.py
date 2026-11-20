"""Export a training checkpoint as a release weight file (no optimiser / RNG states).

    python -m augur.export_weights --ckpt outputs/<run>/ckpt_final.pt --out weights/<name>.pt [--sha256]

The final Augur checkpoints are about 2.0 GB (Cosmos3-Edge) and 4.1 GB (Wan2.2) because they
contain two AdamW states; the exported files hold only the fp32 trainable additions
(about 0.67 GB and 1.39 GB).
"""
import argparse
import hashlib
import json
from pathlib import Path

from augur.weights import export_weights


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sha256", action="store_true", help="print the sha256 of the written file")
    a = ap.parse_args()
    weights = export_weights(a.ckpt, a.out)
    info = {"out": str(a.out), "backbone": weights["backbone"], "step": weights["step"],
            "rank_lora": weights["rank_lora"], "tensors": len(weights["ext"]),
            "parameters": sum(v.numel() for v in weights["ext"].values()), "bytes": a.out.stat().st_size}
    if a.sha256:
        info["sha256"] = sha256(a.out)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
