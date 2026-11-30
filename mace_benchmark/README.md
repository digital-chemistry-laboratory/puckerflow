# MACE-MH-1 relaxation benchmark

Reproduces the coverage / AMR tables of the published article (Digital Discovery,
doi:10.1039/d6dd00199h): atomic-position RMSD and ring-pucker RMSE, plus the
relaxation-displacement table. Generated conformers are compared with the CREST ground truth
both as sampled and after relaxation with the MACE-MH-1 foundation potential (`omol` head).

## Environment and model

```bash
conda env create -f environment_mace.yml
conda activate puckerflow-mace
```

This env is separate from `environment.yml` because loading the MACE-MH-1 checkpoint with
mace-torch 0.3.16 requires e3nn 0.4.4.

You only need the MACE model to re-run the relaxation (option B):

```bash
mkdir -p models
wget -O models/mace-mh-1.model \
  https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model
# sha256: a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47
```

Alternatively, set `MACE_MODEL=/path/to/mace-mh-1.model`.

All commands are run from the repository root. They need `data/dictionaries/` from the Zenodo record.

## A. Recompute the tables from the released conformers (CPU only)

`runs.tar.gz` on Zenodo contains `runs/mace_benchmark_conformers.tar.gz`: the exact conformers scored for
the published tables. It holds every method's unrelaxed conformers and their MACE-relaxed counterparts,
including the relaxed CREST reference, as SDF. A companion `.npz` per SDF holds the full-precision
coordinates, which the importer restores, so the tables are reproduced exactly.
`setup_data.sh` extracts it to `runs/mace_benchmark_conformers/`, which the importer reads by default
(it also accepts the `.tar.gz` via `--archive`).

```bash
python mace_benchmark/shards_sdf.py import          # -> gather/, relaxed/ shards
python mace_benchmark/compute_coverage_metrics.py   # -> mace_table*.{csv,pkl}
python mace_benchmark/make_se_table.py              # -> mace_{rmse,rmsd}_sem.{csv,tex}
python mace_benchmark/unrelaxed_vs_relaxed.py       # -> tables/tab_mace_displacement.tex
python mace_benchmark/make_paper_tables.py          # -> tables/tab_mace_*.tex
```

`compute_coverage_metrics.py` is parallelised over CPU cores. It uses `SLURM_CPUS_PER_TASK`
if set, otherwise up to 8 cores.

## B. Re-run the MACE relaxation from scratch (GPU)

```bash
bash setup_data.sh                                   # restore the Zenodo pickles
python mace_benchmark/gather.py                      # -> gather/shard_*.pkl
mkdir -p mace_benchmark/logs && sbatch mace_benchmark/relax_array.sbatch   # -> relaxed/shard_*.pkl
# then the four table scripts from option A
```

Relaxation: explicit H added with `AddHs(addCoords=True)`, then MACE-MH-1 (`omol` head, float64)
with ASE LBFGS, `fmax = 0.02` eV/Å and at most 300 steps. Scoring is heavy-atom only.

## Reference convention

- **Unrelaxed column**: generated conformers as sampled, vs the raw CREST reference.
- **Relaxed column**: MACE-relaxed conformers, vs the MACE-relaxed CREST reference.
  Reference minima whose bonds dissociated during relaxation are dropped.

RMSD uses `GetBestRMS`. Ring-pucker RMSE is the minimum over the reference conformer's
renumberings. The sample count per molecule is capped at `min(50, 2·n_true)`. Splits are 42–46,
reported as mean ± s.e.m.

`test_compute_coverage_metrics.py` is a quick smoke test of the metric core on the shards.
