# UTJ_616 Reproducible Simulation Code, ERA5 Routines, and Accepted Parameter Sets

**Manuscript:** *Skin–Electrode Impedance and ECG Signal Quality of Ag/AgCl versus Dry Electrodes Under Extreme Summer Heat (>45 °C) in Southern Iraq*  
**Author:** Mohammed Al-Taqi Haider Fouad (Biomedical Engineering Department, Islamic Azad University, Isfahan, Iran)  
**ORCID:** https://orcid.org/0009-0000-3379-4765  

## Contents
- `fetch_public_data.py` — Automated retrieval and SHA-256 checksum verification of all public datasets:
  - Hourly 2 m air temperature and relative humidity from ERA5 via Open-Meteo (`https://doi.org/10.5281/zenodo.7970649`) for Basra, Nasiriyah (Dhi Qar), and Amarah (Maysan), June–August 2015–2024.
  - Real physiological artefact recordings (`em`, `ma`, `bw`) from the PhysioNet MIT-BIH Noise Stress Test Database (`https://doi.org/10.13026/C2HS3T`).
  - Independent dry-electrode impedance spectra (`https://doi.org/10.5281/zenodo.17691766`, Wang, 2025).
  - Independent SimEMG database metadata (`https://doi.org/10.17632/yx5pb66hwz.1`, Atanasoski et al., 2022).
- `model.py` — Mechanistic implementation of Equations (1)–(15), the 16-parameter Latin Hypercube specification, ABC calibration targets, PRCC calculation, and the non-polarizable dry-electrode variant.
- `nstdb_loader.py` — Pure-NumPy WFDB Format-212 reader and polyphase 360 Hz → 500 Hz resampler for PhysioNet NSTDB files.
- `run_all_analyses.py` — Master reproducible pipeline (`seed = 2026`) executing the primary 30-subject Monte Carlo benchmark, 16-parameter ABC uncertainty and PRCC analysis, reconciled physical-activity benchmark, non-polarizable dry variant, ultra-high input impedance (`10 MΩ`–`10 GΩ`) 50 Hz interference analysis, Monte Carlo convergence sweep (`N = 5–100`), noise-level and microclimate sensitivity sweeps, external validation error metrics, and 300 DPI PNG figure generation.
- `config.json` — Exact nominal parameters, uncertainty bounds, fixed physical constants, and random seed (`2026`).
- `outputs/abc_accepted_parameters.csv` — All 150 ABC-accepted 16-parameter vectors.
- `outputs/prcc_all_16_parameters.csv` — Complete PRCC and two-sided *p*-value table across all 16 parameters for rest and exercise outcomes.
- `outputs/master_results_summary.json` — Complete machine-readable summary of all quantitative results.
- `outputs/figures_300dpi/` — Publication-ready 300 DPI PNG figures (`Figure_1.png`–`Figure_9.png`).

## Reproduction Instructions
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python fetch_public_data.py
python run_all_analyses.py
```
