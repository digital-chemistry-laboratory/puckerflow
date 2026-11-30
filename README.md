# PuckerFlow: Flow Matching in Cremer–Pople Coordinates

**[Paper](https://doi.org/10.1039/d6dd00199h)**: _L. Schaufelberger*, A. Hartgers*, and K. Jorner, “Generating cyclic conformers with flow matching in Cremer–Pople coordinates”, Digital Discovery, 2026._ ([Preprint](https://arxiv.org/abs/2601.12859))


**PuckerFlow** is a generative model for cyclic molecular conformer generation that operates directly in **Cremer–Pople (CP) puckering coordinates**, a low-dimensional internal coordinate system capturing the essential degrees of freedom of ring systems. By learning a **flow-matching** vector field on this manifold, PuckerFlow can efficiently generate **chemically valid, closed rings by design**, without requiring postprocessing or constraint enforcement. Across diverse ring systems, PuckerFlow achieves state-of-the-art results, outperforming GeoDiff, MCF, and RDKit in both precision and coverage across almost all metrics.

<p align="center">
  <img src="figures/Methods_Overview.png" alt="Overview of PuckerFlow ">
</p>


## Setup

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate puckerflow

pip install torch==2.1.0+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install e3nn torch_geometric
```

Download the dataset and pre-trained models from [Zenodo](https://doi.org/10.5281/zenodo.18243479). Place the .tar.gz file in the root directory. To convert the data to the required format, run:
```bash
bash setup_data.sh
```

## Training

To train the model, run:
```bash
python3 train.py --config config/config_<SPLIT_ID>.yaml
```
where <SPLIT_ID> specifies the dataset split to use.

## Sampling
To perform sampling and get metrics, run:
```bash
python3 generate.py --config config/<CONFIG_NAME>.yaml
```

## Evaluate benchmarking algorithms
To get metrics for the other methods evaluated in this work, run:
```bash
python3 eval_comparisons.py --config config/<CONFIG_NAME>.yaml
```
For RDKit, this command generates the conformers, whereas for MCF and GeoDiff it uses samples generated after retraining the models on the puckering data. RDKit baselines are embedded with explicit hydrogens (AddHs → embed → RemoveHs), as in the published article.

## MACE relaxation benchmark
The coverage tables in the published article compare conformers both as generated and after relaxation with the MACE-MH-1 foundation potential. To reproduce them (CPU-only from the released conformers, or re-running MACE on a GPU), see [mace_benchmark/README.md](mace_benchmark/README.md).

## Citation
If you use PuckerFlow in your work, please cite:

```bibtex
@article{schaufelberger2026puckerflow,
title={Generating cyclic conformers with flow matching in {Cremer--Pople} coordinates},
author={Schaufelberger, Luca and Hartgers, Aline and Jorner, Kjell},
journal={Digital Discovery},
year={2026},
doi={10.1039/d6dd00199h}
}
```
## Data availability

All data to reproduce the study can be found on [Zenodo](https://doi.org/10.5281/zenodo.18243479).

## Acknowledgements
This publication was created as part of NCCR Catalysis (grant numbers 180544 and 225147), a National Centre of Competence in Research funded by the Swiss National Science Foundation. The implementation builds on the codebase of [Torsional Diffusion](https://github.com/gcorso/torsional-diffusion), the [RING library](https://github.com/lucianlschan/RING), and [GeoMol](https://github.com/PattanaikL/GeoMol) (refer to [THIRD_PARTY_LICENCES](THIRD_PARTY_LICENSES) for comprehensive licensing details).

