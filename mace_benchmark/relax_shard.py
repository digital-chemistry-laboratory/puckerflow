"""
Pipeline step 2 (GPU): MACE-relax one shard. Each array task relaxes
gather/shard_<t>.pkl and writes relaxed/shard_<t>.pkl (records with the relaxed mol +
H, converged flag, n_steps). Usage: relax_shard.py <shard_index>
"""
import os
import pickle
import sys
import time

from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mace_relax import mace_relax  # noqa: E402

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))
# Directories default to the published single-setting pipeline (gather/, relaxed/) but can be
# redirected via env vars so the inference-step sweep relaxes into its own gather_steps/,
# relaxed_steps/ without disturbing the published outputs.
GATHER = os.path.join(HERE, os.environ.get("GATHER_DIR", "gather"))
RELAXED = os.path.join(HERE, os.environ.get("RELAXED_DIR", "relaxed"))
CACHE_PKL = os.path.join(HERE, "relaxed_cache.pkl")
HEAD = os.environ.get("MACE_HEAD", "omol")


def _checkpoint(out, out_path):
    """Atomic write so a crash during dump can't corrupt the checkpoint."""
    tmp = out_path + ".tmp"
    pickle.dump(out, open(tmp, "wb"))
    os.replace(tmp, out_path)


def main():
    t = int(sys.argv[1])
    os.makedirs(RELAXED, exist_ok=True)
    sh = pickle.load(open(os.path.join(GATHER, f"shard_{t}.pkl"), "rb"))
    out_path = os.path.join(RELAXED, f"shard_{t}.pkl")

    # resume: load already-relaxed records and skip them (crash/requeue safe)
    done = {}
    if os.path.exists(out_path):
        try:
            for r in pickle.load(open(out_path, "rb")):
                done[(r["method"], r["split"], r["smi"], r["idx"])] = r
        except Exception:
            done = {}
    if len(done) >= len(sh):
        print(f"shard {t} already complete ({len(done)}/{len(sh)}); nothing to do", flush=True)
        return
    if done:
        print(f"resume shard {t}: {len(done)}/{len(sh)} already done", flush=True)

    # reuse cache: relaxations for unchanged methods (pf/mcf/geodiff/GT) computed before, so
    # only the new RDKit conformers actually hit MACE on the GPU.
    cache = {}
    if os.path.exists(CACHE_PKL):
        cache = pickle.load(open(CACHE_PKL, "rb"))
        print(f"loaded relaxed_cache: {len(cache)} records", flush=True)

    out = []
    ok = fail = skipped = cached = 0
    t0 = time.time()
    for j, r in enumerate(sh):
        key = (r["method"], r["split"], r["smi"], r["idx"])
        if key in done:
            out.append(done[key]); skipped += 1
            continue
        if key in cache:
            out.append(cache[key]); cached += 1
            if (j + 1) % 500 == 0:
                _checkpoint(out, out_path)
            continue
        relaxed, conv, nsteps = mace_relax(r["mol"], head=HEAD)
        ok += (relaxed is not None)
        fail += (relaxed is None)
        out.append(dict(method=r["method"], split=r["split"], smi=r["smi"], idx=r["idx"],
                        mol=relaxed, converged=conv, nsteps=nsteps))
        if (j + 1) % 100 == 0:
            _checkpoint(out, out_path)  # incremental: lose at most ~100 on a crash
            print(f"  shard {t}: {j+1}/{len(sh)} ok={ok} fail={fail} skip={skipped} "
                  f"{(time.time()-t0)/max(1,ok+fail):.2f}s/conf", flush=True)
    _checkpoint(out, out_path)
    print(f"DONE shard {t}: ok={ok} fail={fail} skipped={skipped} cached={cached} "
          f"total={len(sh)} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
