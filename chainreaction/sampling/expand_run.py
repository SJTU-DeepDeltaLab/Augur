"""Expansion runner (round 1): mechanisms -> configurations that pass all gates, are mutually distinct and balanced over
outcomes.

Per mechanism (only the last step simulates the full clip):
  (1) 9-point coarse scan of the decision axis -> all outcome boundaries (expand.find_all_boundaries);
  (2) decision-axis values = the centre of every outcome segment (Easy) + both sides of every boundary (Near/Boundary);
  (3) the other axes by Latin hypercube; (4) Poisson-disk deduplication in parameter space;
  (5) full simulation + gates + per-outcome quota + look-alike removal.
The closest first-frame surface gap between bodies is stored with every configuration as a distance label.
"""
from __future__ import annotations

import argparse
import json
import zlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import os

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ["CHAINREACTION_EXPAND_OUT"]) if os.environ.get("CHAINREACTION_EXPAND_OUT") else REPO / "outputs" / "expand"

WEIGHT = {4: 2.4, 3: 1.9, 2: 1.5, 1: 0.7}
N_MIN, N_MAX = 8, 120
NOHIT_SHARE = 0.20
VISUAL_MIN_MM, VISUAL_MIN_FRAMES = 30.0, 4
TABLE_MU_R_LEVELS = (0.010, 0.024, 0.038)
if os.environ.get("CHAINREACTION_TABLE_MU_R_LEVELS"):
    TABLE_MU_R_LEVELS = tuple(float(x) for x in os.environ["CHAINREACTION_TABLE_MU_R_LEVELS"].split(","))
MAX_ONE_OUTCOME = 0.75


def _load():
    from chainreaction.sim.spec import load_all
    return load_all()


def one(args):
    """Run one mechanism (or one chunk of it); returns {mid, configs: [...], report: {...}}. `chunk_i/chunk_n`: evaluate only
        chunk i; finalisation (trajectory deduplication, visual gate, quota) is done by the driver after all chunks.
    """
    mid, n_target, seconds = args[:3]
    chunk_i, chunk_n = (args[3], args[4]) if len(args) >= 5 else (1, 1)
    import sys
    sys.path.insert(0, str(REPO))
    from chainreaction.sim import engine
    from chainreaction.sampling import expand
    from chainreaction.sim import observe
    from chainreaction.sim.gates import b1_no_blocking, b2_no_coplanar, b3_visible_cause, b4_initial_gap, b6_solid_hit, b7_no_embedded_start, b8_motion_fills, b9_rod_clearance
    from chainreaction.sim.claims import gate_lives_up_to_name
    from chainreaction.sim.spec import REGISTRY
    from chainreaction.sim.world import World
    _load()
    m = REGISTRY[mid]
    t0 = time.time()
    rep = {"mid": mid, "n_target": n_target, "dropped": {}}
    _caps_p = REPO / "chainreaction/frozen/sampling/axis_caps.json"
    if _caps_p.exists():
        try:
            import dataclasses as _dc
            _caps = json.loads(_caps_p.read_text()).get(mid) or {}
            _new = {}
            for _k, _ax in m.axes.items():
                _lohi = _caps.get(_k)
                if _lohi and len(_lohi) == 2:
                    _new[_k] = _dc.replace(_ax, hi=max(_ax.hi, float(_lohi[1])))
                else:
                    _new[_k] = _ax
            m.axes = _new
            rep["axis_caps"] = "applied"
        except Exception:                                      # noqa: BLE001
            rep["axis_caps"] = "read_failed"

    def run(u):
        """`expand.scan_decision_axis` / `find_boundary` expect the outcome string, not a (tr, ev, label) tuple; configurations
                that cannot be built return a sentinel string that acts as one class in the coarse scan.
        """
        cfg = {k: m.axes[k].at(v) for k, v in u.items()}
        try:
            w = m.build(cfg, World())
            tr = engine.rollout(w, seconds=seconds)
            return m.classify(tr, observe.contact_events(tr))
        except Exception:                                      # noqa: BLE001
            return "__build_failed__"

    _sc_p = OUT / "_single" / f"{mid}__scan.json"
    _scan = None
    if _sc_p.exists():
        try:
            _scan = [(float(u), str(l)) for u, l in json.loads(_sc_p.read_text())]
        except Exception:                                      # noqa: BLE001
            _scan = None
    _pl_p = OUT / "_single" / f"{mid}__plan.json"
    plan = None
    if _pl_p.exists():
        try:
            plan = json.loads(_pl_p.read_text())
        except Exception:                                      # noqa: BLE001
            plan = None
    try:
        if plan is None:
            if _scan is None:
                _scan = expand.scan_decision_axis(m, {k: 0.5 for k in m.axes}, run)
                _sc_p.parent.mkdir(parents=True, exist_ok=True)
                _sc_p.write_text(json.dumps(_scan, ensure_ascii=False))
            plan = expand.plan_configs(m, run, n_target=n_target,
                                       seed=zlib.crc32(mid.encode()) & 0xFFFF, scan=_scan)
            _pl_p.parent.mkdir(parents=True, exist_ok=True)
            _pl_p.write_text(json.dumps(plan, ensure_ascii=False))
    except Exception as exc:                                   # noqa: BLE001
        rep["error"] = f"planning configurations failed {type(exc).__name__}: {exc}"[:160]
        return {"mid": mid, "configs": [], "report": rep}
    rep["boundaries"] = len(plan.get("boundaries", []))
    rep["monotone"] = plan.get("monotone")
    rep["notes"] = plan.get("notes", [])

    _cfgs = []
    for _j, _c in enumerate(plan["configs"]):
        for _mur in TABLE_MU_R_LEVELS:
            _d = dict(_c); _d["__table_mu_r__"] = _mur
            _cfgs.append(_d)
    plan["configs"] = _cfgs

    if chunk_n > 1:
        plan["configs"] = plan["configs"][chunk_i - 1::chunk_n]

    kept, drop = [], {}
    for cfg in plan["configs"]:
        lvl = cfg.pop("_level", ""); exp = cfg.pop("_expect", "")
        _mur = cfg.pop("__table_mu_r__", None)
        try:
            w = m.build(dict(cfg), World())
            if _mur is not None:
                w.table_mu_r = float(_mur)
        except Exception as exc:                               # noqa: BLE001
            drop["build_failed"] = drop.get("build_failed", 0) + 1
            continue
        ok_p, _ = b2_no_coplanar(w)
        if not ok_p:
            drop["coplanar_with_table"] = drop.get("coplanar_with_table", 0) + 1; continue
        from chainreaction.sim.coplanar_faces import check_world
        if check_world(w):
            drop["coplanar_overlapping_faces"] = drop.get("coplanar_overlapping_faces", 0) + 1; continue
        ok_e, _ = b7_no_embedded_start(w)
        if not ok_e:
            drop["start_embedded_in_prop"] = drop.get("start_embedded_in_prop", 0) + 1; continue
        g4 = b4_initial_gap(w)
        if not g4["ok"]:
            drop["initial_gap_too_small"] = drop.get("initial_gap_too_small", 0) + 1; continue
        try:
            tr = engine.rollout(w, seconds=seconds)
        except Exception:
            drop["solver_failed"] = drop.get("solver_failed", 0) + 1; continue
        ev = observe.contact_events(tr)
        g = observe.run_gates(tr, w.props, waive=m.waive_gates,
                              kwargs=getattr(m, "gate_kwargs", None))
        gf = [k for k, v in g.items() if k != "all_pass" and not v["pass"]]
        if gf:
            drop["physics_gate:" + gf[0]] = drop.get("physics_gate:" + gf[0], 0) + 1; continue
        ok_b, _ = b1_no_blocking(tr, w.props)
        if not ok_b:
            drop["blocking"] = drop.get("blocking", 0) + 1; continue
        ok_c, _ = b3_visible_cause(tr, w)
        if not ok_c:
            drop["invisible_cause"] = drop.get("invisible_cause", 0) + 1; continue
        ok_r, _ = b9_rod_clearance(tr, w)
        if not ok_r:
            drop["rod_penetrated"] = drop.get("rod_penetrated", 0) + 1; continue
        mf = b8_motion_fills(tr, min_share=0.30, max_still_s=99.0, trim_tail_s=0.3, min_visible_s=1.0)
        if not mf["ok"]:
            drop["too_little_motion"] = drop.get("too_little_motion", 0) + 1
            continue
        oc = m.classify(tr, ev)
        sh = b6_solid_hit(tr)
        cl = gate_lives_up_to_name(tr, getattr(m, "claims", None))
        _P = np.asarray(tr["positions"], float)
        _nm = [str(x) for x in tr["names"]]
        _dyn = [i for i, x in enumerate(_nm)
                if not x.startswith(("prop", "table", "floor", "pendulum_frame", "_env"))]
        _st = np.linalg.norm(np.diff(_P[:, _dyn], axis=0), axis=-1).max(axis=1) * 660.0 > 1.0 if _dyn else np.zeros(max(len(_P) - 1, 1), bool)
        _cut = (int(np.nonzero(_st)[0][-1]) + 1 + int(round(0.3 * float(tr.get("fps", 24))))) if _st.any() else len(_P) - 1
        _cut = int(min(max(_cut, int(round(1.2 * float(tr.get("fps", 24))))), len(_P) - 1))
        _idx = np.linspace(0, _cut, 24).astype(int)
        kept.append({
            "mid": mid, "cfg": cfg, "table_mu_r": _mur, "level": lvl,
            "expect": exp, "outcome": oc,
            "signature": expand.traj_signature(tr, oc, ev),
            "traj": np.round(_P[np.ix_(_idx, _dyn)], 4).tolist(),
            "solid_ratio": sh["ratio"], "n_contact_frames": sh["n_frames"],
            "motion_share": mf["share"], "visible_s": mf.get("visible_s"),
            "min_gap_mm": g4.get("min_mm"),
            "claims_ok": cl.get("ok"),
            "t_main": (observe.primary_events(tr) or [{}])[0].get("t0"),
        })
    rep["dropped"] = drop

    if chunk_n > 1:
        rep["chunk"] = f"{chunk_i}/{chunk_n}"
        rep["raw"] = len(kept)
        rep["secs"] = round(time.time() - t0, 1)
        return {"mid": mid, "configs": kept, "report": rep}

    kept = expand.dedupe_by_trajectory(kept)
    rep["after_traj_dedup"] = len(kept)
    kept, n_same = expand.visual_distinct(kept, min_mm=VISUAL_MIN_MM,
                                          min_frames=VISUAL_MIN_FRAMES)
    rep["dropped_lookalike"] = n_same
    rep["after_visual"] = len(kept)

    nohit = [k for k in kept if k["n_contact_frames"] == 0]
    hit = [k for k in kept if k["n_contact_frames"] > 0]
    cap = max(1, int(len(kept) * NOHIT_SHARE)) if hit else len(nohit)
    if len(nohit) > cap:
        rep["dropped_over_quota_no_contact"] = len(nohit) - cap
        nohit = nohit[:cap]
    kept = hit + nohit
    from collections import Counter
    c = Counter(k["outcome"] for k in kept)
    if kept and len(c) >= 2 and max(c.values()) / len(kept) > MAX_ONE_OUTCOME:
        top = c.most_common(1)[0][0]
        rest = [k for k in kept if k["outcome"] != top]
        lim = max(1, int(len(rest) * MAX_ONE_OUTCOME / (1.0 - MAX_ONE_OUTCOME)))
        keep_top = [k for k in kept if k["outcome"] == top][:lim]
        kept = rest + keep_top
        rep["dropped_over_quota_single_outcome"] = c[top] - len(keep_top)

    rep["kept"] = len(kept)
    rep["outcome_counts"] = dict(Counter(k["outcome"] for k in kept))
    rep["secs"] = round(time.time() - t0, 1)
    return {"mid": mid, "configs": kept, "report": rep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--only", default="")
    ap.add_argument("--n", type=int, default=0, help="fixed number of configurations per mechanism (debugging)")
    ap.add_argument("--total", type=int, default=5000, help="target total, distributed by the number of outcome classes")
    ap.add_argument("--seconds", type=float, default=3.6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--single", default="", help="run this mechanism only and write --out-json")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--chunk", default="1/1", help="evaluate only chunk i of the configurations, e.g. 2/4")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(REPO))
    from chainreaction.sim.spec import REGISTRY
    _load()
    OUT.mkdir(parents=True, exist_ok=True)

    mids = [x.strip() for x in
            (a.only or (REPO / "chainreaction/frozen/sampling/mids_216.txt").read_text()).split(",")
            if x.strip()]
    ncls = {}
    p = REPO / "chainreaction/frozen/sampling/expandability.json"
    if p.exists():
        D = json.loads(p.read_text())
        for r in (D if isinstance(D, list) else D.values()):
            if r.get("n_outcomes"):
                ncls[r["mid"]] = int(r["n_outcomes"])
    ws = {mid: WEIGHT.get(ncls.get(mid, 2), 1.5) for mid in mids}
    tot_w = sum(ws.values()) or 1.0
    jobs = []
    for mid in mids:
        n = a.n or int(round(max(N_MIN, min(N_MAX, a.total * ws[mid] / tot_w))))
        jobs.append((mid, n, a.seconds))
    from collections import Counter as _C
    if a.single:
        _ci, _cn = (int(x) for x in a.chunk.split("/"))
        j0 = next((x for x in jobs if x[0] == a.single), (a.single, a.n or 21, a.seconds))
        r = one((j0[0], j0[1], j0[2], _ci, _cn))
        Path(a.out_json).write_text(json.dumps(r, ensure_ascii=False))
        rp = r["report"]
        print(f"{a.single} kept {rp.get('kept',0)}/{rp.get('n_target',0)}, {len(rp.get('outcome_counts',{}))} outcome classes", flush=True)
        return

    print(f"expanding {len(jobs)} mechanisms, target {sum(j[1] for j in jobs)} configurations (requested {a.total}), {a.workers} processes", flush=True)
    print(f"  distribution of the number of outcome classes {dict(sorted(_C(ncls.get(m, 'untested') for m in mids).items(), key=str))}",
          flush=True)
    print(f"  distribution of configurations per mechanism {dict(sorted(_C(j[1] for j in jobs).items()))}", flush=True)

    cfg_p, rep_p = OUT / "configs.json", OUT / "report.json"
    allc = json.loads(cfg_p.read_text()) if (a.resume and cfg_p.exists()) else []
    allr = json.loads(rep_p.read_text()) if (a.resume and rep_p.exists()) else []
    done = {r["mid"] for r in allr if not r.get("error")}
    if a.resume:
        allr = [r for r in allr if not r.get("error")]
        allc = [c for c in allc if c.get("mid") in done]
    jobs = [j for j in jobs if j[0] not in done]
    print(f"results exist for {len(done)} mechanisms, running {len(jobs)} now", flush=True)

    t0 = time.time()
    pending = list(jobs)
    for attempt in range(1, 8):
        if not pending:
            break
        if attempt > 1:
            print(f"""
[pool rebuild round {attempt}] {len(pending)} mechanisms left""", flush=True)
        got = []
        try:
            with ProcessPoolExecutor(a.workers) as ex:
                futs = {ex.submit(one, j): j[0] for j in pending}
                for i, f in enumerate(as_completed(futs), 1):
                    mid = futs[f]
                    try:
                        r = f.result()
                    except Exception as exc:                    # noqa: BLE001
                        r = {"mid": mid, "configs": [],
                             "report": {"mid": mid, "error": f"worker crashed: {exc}"[:100]}}
                    if not r["report"].get("error"):
                        got.append(mid)
                        allc.extend(r["configs"]); allr.append(r["report"])
                    rp = r["report"]
                    mark = ("❌" if rp.get("error") else
                            ("⚠️" if rp.get("kept", 0) < rp.get("n_target", 0) * 0.5 else "✅"))
                    print(f"{mark} {mid:26s} kept {rp.get('kept',0):3d}/{rp.get('n_target',0):3d}  {len(rp.get('outcome_counts',{}))} outcome classes  dropped {sum(rp.get('dropped',{}).values())}  {rp.get('error','')}", flush=True)
                    if i % 10 == 0:
                        cfg_p.write_text(json.dumps(allc, ensure_ascii=False))
                        rep_p.write_text(json.dumps(allr, ensure_ascii=False, indent=1))
        except Exception as exc:                                # noqa: BLE001
            print(f"[pool rebuild] the process pool crashed this round: {type(exc).__name__}", flush=True)
        cfg_p.write_text(json.dumps(allc, ensure_ascii=False))
        rep_p.write_text(json.dumps(allr, ensure_ascii=False, indent=1))
        pending = [j for j in pending if j[0] not in set(got)]
        if not got:
            print(f"[pool rebuild] no progress this round; the remaining {len(pending)} mechanisms probably really crash", flush=True)
            break
    for j in pending:
        allr.append({"mid": j[0], "error": "still failing after several rebuilds"})
    cfg_p.write_text(json.dumps(allc, ensure_ascii=False))
    rep_p.write_text(json.dumps(allr, ensure_ascii=False, indent=1))
    print(f"""
{'='*66}
{len(allc)} configurations -> {cfg_p}""")
    print(f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
