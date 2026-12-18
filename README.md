# Energy-Preserving KKT-ROM for 2D Cylinder Wake

Quadratic POD reduced-order model for 2D incompressible flow past a cylinder, with exact skew-symmetric energy constraints enforced via a KKT saddle-point solver and triad-level bootstrap pruning.

## Files
- `run_cylinder_rom.py` — main script (loads velocity snapshots, computes POD, fits the constrained quadratic ROM, runs held-out validation, Sobol sensitivity, and DMD/stability checks).
- `postprocess.py` — plotting and CSV/JSON export helpers called at the end of `run_cylinder_rom.py`.
- `Notes and Summary/` — technical overview and derivation notes.

## Requirements
- Python 3.9+
- `numpy`, `scipy`, `matplotlib`

## Dataset
Download `cylinder_re100_dataset.npz` from Google Drive:
- [Download cylinder_re100_dataset.npz](https://drive.google.com/file/d/1IR8FQliJmomApF_ZB5hQPforIWaQM30p/view?usp=sharing)

Place the downloaded file inside `cylinder_dataset/` (or pass its path directly as a command-line argument).

## Usage
```bash
python run_cylinder_rom.py
# or specify the dataset path directly:
python run_cylinder_rom.py path/to/cylinder_re100_dataset.npz
