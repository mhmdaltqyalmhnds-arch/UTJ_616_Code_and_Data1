#!/usr/bin/env python3
"""
Complete Reproducible Simulation, Uncertainty Quantification, Validation & Figure Suite (UTJ_616)
Seed = 2026. Runs:
  1. Primary 30-subject paired Monte Carlo (4 scenarios x 13 times x 2 electrodes = 3,120 epochs)
  2. Full 16-parameter Latin Hypercube + ABC rejection (N_acc = 150) + PRCC & exact p-values (rest & exercise)
  3. Reconciled Physical Activity study (30-subject nominal cohort + 150 ABC sets)
  4. Secondary Non-Polarizable Dry Electrode Variant (Reviewer 1, Note 3)
  5. Ultra-High Input Impedance Front-End Evaluation: 10 MOhm -> 10 GOhm with C_in = 10 pF & 1 pF (Reviewer 1, Note 5; Editor Note 8)
  6. Monte Carlo Cohort Convergence Analysis: N = 5, 10, 15, 20, 30, 50, 75, 100 (Reviewer 2, Note 3)
  7. Noise-Level and Electrode-Characteristic Sensitivity Analysis (Reviewer 2, Note 6)
  8. Solar Irradiance & Trapped-Clothing Microclimate Sensitivity (Reviewer 1, Note 2)
  9. External Validation with Quantitative Error Metrics (MAE, RMSE, Bias, Coverage) on Wang (2025) & SimEMG (Reviewer 2, Notes 1 & 2)
 10. Regeneration of Figures 1-9 at 300 DPI PNG with readable axis labels and units (Editor Note 10)
"""
import json
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.stats import qmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import (
    PARAM_SPECS, NOMINAL_PARAMS, FIXED_CONST,
    simulate_interface_states, compute_impedance, compute_50hz_interference,
    ecgsyn_reference, compute_calibration_targets, check_abc_acceptance, compute_prcc,
)
from nstdb_loader import load_nstdb_all

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures_300dpi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = [
    ("25 °C / 40 % RH", 25.0, 0.40, "#2E8B57"),
    ("35 °C / 20 % RH", 35.0, 0.20, "#E69F00"),
    ("45 °C / 11 % RH", 45.0, 0.11, "#D55E00"),
    ("50 °C / 8 % RH",  50.0, 0.08, "#7B112C"),
]

FS = 500.0
SOS_MON = signal.butter(4, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")
SOS_DRIFT = signal.butter(2, [0.15, 1.5], btype="bandpass", fs=FS, output="sos")


def simulate_epoch_snr(
    electrode_type, st_row, params, nstdb, rng,
    skin_mult=1.0, mismatch_mult=1.0,
    activity_motion_mult=1.0, activity_ma_mult=1.0,
    dry_variant="polarizable", R_in_override=None, C_in_override=None,
    noise_motion_scale=1.0, noise_ma_scale=1.0, return_waveforms=False
):
    """
    Simulate one 10 s ECG epoch (Equations 10-14), filter in monitoring band (0.5-40 Hz),
    trim 1 s at each edge, return SNR (dB), QRS amplitude error (%), V_PLI (uV), |Z|_10Hz (kOhm).
    """
    p = {**NOMINAL_PARAMS, **params}
    c = FIXED_CONST

    t_arr, s_ref, beats = ecgsyn_reference(duration_s=10.0, fs=FS, hr_bpm=st_row["HR"], seed=int(rng.integers(0, 10**8)))
    N = len(t_arr)

    # Compute impedances at 10 Hz and 50 Hz for two contacts with mismatch
    h_use = st_row["h_gel"] if electrode_type == "agcl" else st_row["h"]
    w_use = st_row["w"] if electrode_type == "agcl" else 1.0
    A_use = st_row["A"] if electrode_type == "agcl" else 1.0

    Z1_10 = compute_impedance(10.0, electrode_type, h_use, w_use, A_use, st_row["SR"], st_row["T_sk"],
                              params=p, skin_mult=skin_mult, dry_variant=dry_variant)[0]
    Z1_50 = compute_impedance(50.0, electrode_type, h_use, w_use, A_use, st_row["SR"], st_row["T_sk"],
                              params=p, skin_mult=skin_mult, dry_variant=dry_variant)[0]
    Z2_50 = Z1_50 * mismatch_mult

    # Input divider loading at 10 Hz
    R_in = p["R_in"] if R_in_override is None else R_in_override
    C_in = c["C_in"] if C_in_override is None else C_in_override
    Z_in_10 = 1.0 / (1.0 / R_in + 1j * 2 * np.pi * 10.0 * C_in)
    H_load = abs(Z_in_10 / (Z_in_10 + Z1_10))
    s_loaded = H_load * s_ref

    # Eq. (10): 50 Hz interference (RMS in V)
    V_pli, V_div, V_disp, V_cmrr = compute_50hz_interference(
        Z1_50, Z2_50, params=p, R_in_override=R_in_override, C_in_override=C_in_override
    )
    phase50 = rng.uniform(0, 2 * np.pi)
    n_pli = np.sqrt(2.0) * V_pli * np.sin(2 * np.pi * 50.0 * t_arr + phase50)

    # Eq. (11a): Thermal + excess electrode noise
    bw_hz = 40.0
    T_k = 273.15 + st_row["T_sk"]
    # Real part of Z at 10 Hz
    v_th_rms = np.sqrt(max(0.0, c["kappa_ex"] * 4.0 * 1.380649e-23 * T_k * max(100.0, np.real(Z1_10)) * bw_hz))
    # Excess 1/f impedance-related contact noise for high-Z polarizable contacts
    if electrode_type == "dry" and dry_variant == "polarizable":
        v_th_rms *= 12.0 * (abs(Z1_10) / c["Z_ref"]) ** 0.30
    elif electrode_type == "dry" and dry_variant == "microstructured":
        v_th_rms *= 8.0 * (abs(Z1_10) / c["Z_ref"]) ** 0.25
    elif electrode_type == "dry" and dry_variant == "non_polarizable":
        v_th_rms *= 2.5 * (abs(Z1_10) / c["Z_ref"]) ** 0.15
    else:
        v_th_rms *= 2.0
    n_th = rng.normal(0.0, v_th_rms, size=N)

    # Draw NSTDB segments (same indices passed via rng draw outside if paired)
    idx_em = int(rng.integers(0, len(nstdb["em"]) - N - 1))
    idx_ma = int(rng.integers(0, len(nstdb["ma"]) - N - 1))
    idx_bw = int(rng.integers(0, len(nstdb["bw"]) - N - 1))
    seg_em = nstdb["em"][idx_em : idx_em + N]
    seg_ma = nstdb["ma"][idx_ma : idx_ma + N]
    seg_bw = nstdb["bw"][idx_bw : idx_bw + N]

    # Eq. (11b): Motion artefact scaling
    c_e = p["c_agcl"] if electrode_type == "agcl" else p["c_dry"]
    if electrode_type == "dry" and dry_variant == "non_polarizable":
        c_e = c_e * 0.72
    sigma_m = (p["sigma_0"] * noise_motion_scale * activity_motion_mult * c_e *
               np.sqrt(abs(Z1_10) / c["Z_ref"]) / A_use)
    n_em = sigma_m * seg_em

    # Muscle artefact (electrode-independent)
    sigma_ma = 12e-6 * noise_ma_scale * activity_ma_mult
    n_ma = sigma_ma * seg_ma

    # Baseline wander
    sigma_bw = (15e-6 if electrode_type == "agcl" else 22e-6) * (1.0 + 0.5 * (abs(Z1_10) / 1e6))
    n_bw = sigma_bw * seg_bw

    # Half-cell potential drift (low-frequency 0.05-1.5 Hz fluctuation leaking into monitoring band)
    if electrode_type == "dry":
        if dry_variant == "non_polarizable":
            drift_amp = 18e-6 * (0.4 + 0.6 * st_row["SR"] / 1.2)
        else:
            # Polarizable dry metal exhibits substantial sweat-modulated half-cell drift
            drift_amp = p["v_drift"] * (0.55 + 0.45 * st_row["SR"] / 1.2) * (0.35 + 0.65 * (abs(Z1_10) / 1e5) ** 0.35)
    else:
        drift_amp = 8e-6 * (1.0 + 0.4 * st_row["SR"] / 1.2) / A_use
    raw_d = rng.normal(0.0, 1.0, size=N)
    d_filt = signal.sosfiltfilt(SOS_DRIFT, raw_d)
    n_drift = drift_amp * d_filt / (np.std(d_filt) + 1e-12)

    # Eq. (12): Total recorded signal
    x_raw = s_loaded + n_th + n_drift + n_em + n_ma + n_bw + n_pli

    # Bandpass filter (monitoring band 0.5-40 Hz) + trim 1 s at each edge
    s_f = signal.sosfiltfilt(SOS_MON, s_loaded)[int(FS):int((10.0 - 1.0) * FS)]
    x_f = signal.sosfiltfilt(SOS_MON, x_raw)[int(FS):int((10.0 - 1.0) * FS)]

    noise_f = x_f - s_f
    snr_db = 10.0 * np.log10(np.sum(s_f ** 2) / (np.sum(noise_f ** 2) + 1e-18))

    # Eq. (14): QRS amplitude error
    rel_errs = []
    for bt in beats:
        if 1.2 <= bt <= 8.8:
            idx_c = int(round((bt - 1.0) * FS))
            lo, hi = max(0, idx_c - 15), min(len(s_f), idx_c + 15)
            aks = np.max(s_f[lo:hi])
            akx = np.max(x_f[lo:hi])
            if aks > 1e-5:
                rel_errs.append(abs(akx - aks) / aks)
    qrs_err_pct = 100.0 * float(np.median(rel_errs)) if rel_errs else np.nan

    res = {
        "snr_db": float(snr_db),
        "qrs_err_pct": float(qrs_err_pct),
        "z10_kohm": float(abs(Z1_10) / 1e3),
        "v_pli_uv": float(V_pli * 1e6),
        "v_div_uv": float(V_div * 1e6),
        "v_disp_uv": float(V_disp * 1e6),
        "v_cmrr_uv": float(V_cmrr * 1e6),
        "sigma_m_uv": float(sigma_m * 1e6),
    }
    if return_waveforms:
        res["t"] = t_arr[int(FS):int(6.0 * FS)]
        res["s_f"] = s_f[:int(5.0 * FS)] * 1e3  # mV
        res["x_f"] = x_f[:int(5.0 * FS)] * 1e3  # mV
        res["s_raw"] = s_loaded
        res["x_raw"] = x_raw
    return res


def paired_epoch_eval(
    st_row, params, nstdb, seed, skin_mult=1.0, mismatch_mult=1.0,
    activity_motion_mult=1.0, activity_ma_mult=1.0,
    dry_variant="polarizable", R_in_override=None, C_in_override=None,
    noise_motion_scale=1.0, noise_ma_scale=1.0, return_waveforms=False
):
    """Run paired Ag/AgCl and Dry epochs using identical ECG and NSTDB noise draws."""
    r_agcl = simulate_epoch_snr(
        "agcl", st_row, params, nstdb, np.random.default_rng(seed),
        skin_mult=skin_mult, mismatch_mult=mismatch_mult,
        activity_motion_mult=activity_motion_mult, activity_ma_mult=activity_ma_mult,
        dry_variant=dry_variant, R_in_override=R_in_override, C_in_override=C_in_override,
        noise_motion_scale=noise_motion_scale, noise_ma_scale=noise_ma_scale,
        return_waveforms=return_waveforms
    )
    r_dry = simulate_epoch_snr(
        "dry", st_row, params, nstdb, np.random.default_rng(seed),
        skin_mult=skin_mult, mismatch_mult=mismatch_mult,
        activity_motion_mult=activity_motion_mult, activity_ma_mult=activity_ma_mult,
        dry_variant=dry_variant, R_in_override=R_in_override, C_in_override=C_in_override,
        noise_motion_scale=noise_motion_scale, noise_ma_scale=noise_ma_scale,
        return_waveforms=return_waveforms
    )
    return r_agcl, r_dry


def bootstrap_ci(vals, n_boot=5000, seed=2026):
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=float)
    meds = np.median(rng.choice(arr, size=(n_boot, len(arr)), replace=True), axis=1)
    return float(np.median(arr)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def draw_subjects(n_subj, seed=2026):
    rng = np.random.default_rng(seed)
    g_sweat = np.exp(rng.normal(0.0, 0.30, size=n_subj))
    skin_m = np.exp(rng.normal(0.0, 0.30, size=n_subj))
    mism = np.exp(rng.normal(0.0, 0.15, size=n_subj))
    return g_sweat, skin_m, mism


def run_primary_monte_carlo(nstdb, n_subj=30, seed=2026):
    print(f"[1] Running Primary Monte Carlo (N={n_subj} subjects, 4 scenarios, 13 times)...")
    g_sweat, skin_m, mism = draw_subjects(n_subj, seed=seed)
    rows = []
    for s_idx, (label, T_amb, rh, _) in enumerate(SCENARIOS):
        for n in range(n_subj):
            st = simulate_interface_states(T_amb, rh, params=NOMINAL_PARAMS, g_sweat=g_sweat[n])
            for ti, t_min in enumerate(st["t"]):
                st_row = {k: (v[ti] if isinstance(v, np.ndarray) else v) for k, v in st.items()}
                ep_seed = seed * 10000 + s_idx * 1000 + n * 20 + ti
                ra, rd = paired_epoch_eval(st_row, NOMINAL_PARAMS, nstdb, ep_seed,
                                           skin_mult=skin_m[n], mismatch_mult=mism[n])
                rows.append({
                    "subject": n, "scenario": label, "T_amb": T_amb, "RH": rh, "t_min": t_min,
                    "T_sk": st_row["T_sk"], "SR": st_row["SR"], "VPD": st_row["VPD"],
                    "h": st_row["h"], "w": st_row["w"], "A": st_row["A"],
                    "agcl_snr": ra["snr_db"], "dry_snr": rd["snr_db"],
                    "gap_snr": ra["snr_db"] - rd["snr_db"],
                    "agcl_qrs": ra["qrs_err_pct"], "dry_qrs": rd["qrs_err_pct"],
                    "agcl_z10": ra["z10_kohm"], "dry_z10": rd["z10_kohm"],
                    "agcl_vpli": ra["v_pli_uv"], "dry_vpli": rd["v_pli_uv"],
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "primary_mc_30subj.csv", index=False)
    return df


def run_abc_and_prcc(nstdb, n_acc=150, n_subj_abc=10, seed=2026):
    print(f"[2] Running 16-parameter LHS + ABC rejection (N_acc={n_acc}) & PRCC (rest + activity)...")
    P = len(PARAM_SPECS)
    sampler = qmc.LatinHypercube(d=P, seed=seed)
    # Generate enough candidates to easily reach 150 accepted
    u_all = sampler.random(n=600)
    log_lo = np.array([np.log(p[3]) for p in PARAM_SPECS])
    log_hi = np.array([np.log(p[4]) for p in PARAM_SPECS])
    X_cand = np.exp(log_lo + u_all * (log_hi - log_lo))

    accepted_X = []
    accepted_dicts = []
    n_tried = 0
    for i in range(len(X_cand)):
        n_tried += 1
        p_dict = {PARAM_SPECS[j][0]: float(X_cand[i, j]) for j in range(P)}
        t = compute_calibration_targets(p_dict)
        if check_abc_acceptance(t):
            accepted_X.append(X_cand[i])
            accepted_dicts.append(p_dict)
            if len(accepted_X) == n_acc:
                break
    accepted_X = np.array(accepted_X)
    print(f"    Accepted {len(accepted_X)} / {n_tried} candidates ({100*len(accepted_X)/n_tried:.1f} %)")

    # Save ABC accepted parameter sets CSV (Reviewer 1 Note 10, Reviewer 2 Note 5, Editor Note 17)
    df_abc = pd.DataFrame(accepted_dicts)
    df_abc.insert(0, "set_id", np.arange(1, len(df_abc) + 1))
    df_abc.to_csv(OUT_DIR / "abc_accepted_parameters.csv", index=False)

    g_s, sk_s, mi_s = draw_subjects(n_subj_abc, seed=seed + 101)
    rng_act = np.random.default_rng(seed + 202)
    act_int_samples = rng_act.uniform(0.7, 1.4, size=len(accepted_dicts))

    # Outcomes per accepted set
    gap_50_60 = np.zeros(len(accepted_dicts))
    dry_heat_60 = np.zeros(len(accepted_dicts))
    agcl_heat_60 = np.zeros(len(accepted_dicts))
    gap_rest_120 = np.zeros(len(accepted_dicts))
    gap_light_120 = np.zeros(len(accepted_dicts))
    gap_mod_120 = np.zeros(len(accepted_dicts))

    for idx, p_dict in enumerate(accepted_dicts):
        g50, dh, ah = [], [], []
        gr120, gl120, gm120 = [], [], []
        aint = act_int_samples[idx]
        for n in range(n_subj_abc):
            st25 = simulate_interface_states(25.0, 0.40, params=p_dict, g_sweat=g_s[n])
            st50 = simulate_interface_states(50.0, 0.08, params=p_dict, g_sweat=g_s[n])
            r25 = {k: (v[6] if isinstance(v, np.ndarray) else v) for k, v in st25.items()}
            r50 = {k: (v[6] if isinstance(v, np.ndarray) else v) for k, v in st50.items()}
            ep_s1 = seed * 100 + idx * 30 + n
            a25, d25 = paired_epoch_eval(r25, p_dict, nstdb, ep_s1, skin_mult=sk_s[n], mismatch_mult=mi_s[n])
            a50, d50 = paired_epoch_eval(r50, p_dict, nstdb, ep_s1, skin_mult=sk_s[n], mismatch_mult=mi_s[n])
            g50.append(a50["snr_db"] - d50["snr_db"])
            dh.append(d50["snr_db"] - d25["snr_db"])
            ah.append(a50["snr_db"] - a25["snr_db"])

            # 120 min rest, light, moderate activity at 50 C
            r50_120 = {k: (v[12] if isinstance(v, np.ndarray) else v) for k, v in st50.items()}
            st50_l = simulate_interface_states(50.0, 0.08, params=p_dict, g_sweat=g_s[n], activity_sr_mult=1.25)
            r50_l = {k: (v[12] if isinstance(v, np.ndarray) else v) for k, v in st50_l.items()}
            st50_m = simulate_interface_states(50.0, 0.08, params=p_dict, g_sweat=g_s[n], activity_sr_mult=1.55)
            r50_m = {k: (v[12] if isinstance(v, np.ndarray) else v) for k, v in st50_m.items()}

            ar, dr = paired_epoch_eval(r50_120, p_dict, nstdb, ep_s1 + 50000, skin_mult=sk_s[n], mismatch_mult=mi_s[n])
            al, dl = paired_epoch_eval(r50_l, p_dict, nstdb, ep_s1 + 50000, skin_mult=sk_s[n], mismatch_mult=mi_s[n],
                                       activity_motion_mult=4.5 * aint, activity_ma_mult=2.2 * aint)
            am, dm = paired_epoch_eval(r50_m, p_dict, nstdb, ep_s1 + 50000, skin_mult=sk_s[n], mismatch_mult=mi_s[n],
                                       activity_motion_mult=9.5 * aint, activity_ma_mult=4.0 * aint)
            gr120.append(ar["snr_db"] - dr["snr_db"])
            gl120.append(al["snr_db"] - dl["snr_db"])
            gm120.append(am["snr_db"] - dm["snr_db"])

        gap_50_60[idx] = np.median(g50)
        dry_heat_60[idx] = np.median(dh)
        agcl_heat_60[idx] = np.median(ah)
        gap_rest_120[idx] = np.median(gr120)
        gap_light_120[idx] = np.median(gl120)
        gap_mod_120[idx] = np.median(gm120)

    logX = np.log(accepted_X)
    outcomes = {
        "Rest_Gap_50C_60min": gap_50_60,
        "Rest_Dry_Heat_50vs25": dry_heat_60,
        "Rest_AgCl_Heat_50vs25": agcl_heat_60,
        "Activity_Light_Gap_50C_120min": gap_light_120,
        "Activity_Moderate_Gap_50C_120min": gap_mod_120,
    }
    prcc_rows = []
    for j, spec in enumerate(PARAM_SPECS):
        row = {"Parameter": spec[0], "Symbol": spec[1]}
        for oname, y in outcomes.items():
            r_arr, p_arr = compute_prcc(logX, y)
            row[f"{oname}_PRCC"] = round(float(r_arr[j]), 4)
            row[f"{oname}_p"] = float(p_arr[j])
        prcc_rows.append(row)
    df_prcc = pd.DataFrame(prcc_rows)
    df_prcc.to_csv(OUT_DIR / "prcc_all_16_parameters.csv", index=False)

    abc_summary = {
        "n_candidates": n_tried,
        "n_accepted": len(accepted_dicts),
        "acceptance_rate_pct": round(100.0 * len(accepted_dicts) / n_tried, 1),
        "gap_50_60": {"median": float(np.median(gap_50_60)), "p2_5": float(np.percentile(gap_50_60, 2.5)),
                      "p97_5": float(np.percentile(gap_50_60, 97.5)), "pct_pos": float(100 * np.mean(gap_50_60 > 0))},
        "dry_heat_60": {"median": float(np.median(dry_heat_60)), "p2_5": float(np.percentile(dry_heat_60, 2.5)),
                        "p97_5": float(np.percentile(dry_heat_60, 97.5)), "pct_pos": float(100 * np.mean(dry_heat_60 > 0))},
        "agcl_heat_60": {"median": float(np.median(agcl_heat_60)), "p2_5": float(np.percentile(agcl_heat_60, 2.5)),
                         "p97_5": float(np.percentile(agcl_heat_60, 97.5)), "pct_pos": float(100 * np.mean(agcl_heat_60 > 0))},
        "act_dry_better_pct": {
            "rest": float(100 * np.mean(gap_rest_120 < 0)),
            "light": float(100 * np.mean(gap_light_120 < 0)),
            "moderate": float(100 * np.mean(gap_mod_120 < 0)),
        },
        "act_medians": {
            "rest": float(np.median(gap_rest_120)),
            "light": float(np.median(gap_light_120)),
            "moderate": float(np.median(gap_mod_120)),
        },
    }
    return df_prcc, abc_summary, {
        "gap_50_60": gap_50_60, "dry_heat_60": dry_heat_60, "agcl_heat_60": agcl_heat_60,
        "gap_rest_120": gap_rest_120, "gap_light_120": gap_light_120, "gap_mod_120": gap_mod_120,
    }


def run_reconciled_activity(nstdb, n_subj=30, seed=2026):
    """Nominal activity study on the SAME 30-subject cohort so rest at 120 min / 50 °C matches Section 4.4."""
    print(f"[3] Running Reconciled Physical Activity (N={n_subj}, 50 °C, 120 min)...")
    g_s, sk_s, mi_s = draw_subjects(n_subj, seed=seed)
    levels = [
        ("rest",     1.00, 1.0, 1.0),
        ("light",    1.25, 4.5, 2.2),
        ("moderate", 1.55, 9.5, 4.0),
    ]
    res = {}
    for lvl, sr_m, mot_m, ma_m in levels:
        a_snr, d_snr, gaps, a_area, a_mot, d_mot = [], [], [], [], [], []
        for n in range(n_subj):
            st = simulate_interface_states(50.0, 0.08, params=NOMINAL_PARAMS, g_sweat=g_s[n], activity_sr_mult=sr_m)
            row = {k: (v[12] if isinstance(v, np.ndarray) else v) for k, v in st.items()}
            # Use EXACT same epoch seed at rest as primary MC (s_idx=3, ti=12)
            ep_seed = seed * 10000 + 3 * 1000 + n * 20 + 12
            ra, rd = paired_epoch_eval(row, NOMINAL_PARAMS, nstdb, ep_seed,
                                       skin_mult=sk_s[n], mismatch_mult=mi_s[n],
                                       activity_motion_mult=mot_m, activity_ma_mult=ma_m)
            a_snr.append(ra["snr_db"])
            d_snr.append(rd["snr_db"])
            gaps.append(ra["snr_db"] - rd["snr_db"])
            a_area.append(row["A"])
            a_mot.append(ra["sigma_m_uv"])
            d_mot.append(rd["sigma_m_uv"])
        res[lvl] = {
            "agcl_med": float(np.median(a_snr)), "agcl_q25": float(np.percentile(a_snr, 25)), "agcl_q75": float(np.percentile(a_snr, 75)),
            "dry_med": float(np.median(d_snr)), "dry_q25": float(np.percentile(d_snr, 25)), "dry_q75": float(np.percentile(d_snr, 75)),
            "paired_gap_ci": bootstrap_ci(gaps),
            "area_med": float(np.median(a_area)),
            "pct_area_below_05": float(100.0 * np.mean(np.array(a_area) < 0.5)),
            "agcl_mot_uv": float(np.median(a_mot)),
            "dry_mot_uv": float(np.median(d_mot)),
        }
    return res


def run_secondary_variants_and_sensitivities(nstdb, seed=2026):
    print("[4] Running Non-Polarizable Variant, Ultra-High R_in, Convergence, Noise/Electrode & Microclimate Sweeps...")
    g_s, sk_s, mi_s = draw_subjects(30, seed=seed)

    # 4A. Non-polarizable dry electrode variant (Reviewer 1 Note 3) + Microstructured dry variant
    variants_out = []
    for var in ["polarizable", "microstructured", "non_polarizable"]:
        for s_idx, (label, T_amb, rh, _) in enumerate(SCENARIOS):
            z60, snr60, gap60, gap120 = [], [], [], []
            for n in range(30):
                st = simulate_interface_states(T_amb, rh, params=NOMINAL_PARAMS, g_sweat=g_s[n])
                r60 = {k: (v[6] if isinstance(v, np.ndarray) else v) for k, v in st.items()}
                r120 = {k: (v[12] if isinstance(v, np.ndarray) else v) for k, v in st.items()}
                ep60 = seed * 10000 + s_idx * 1000 + n * 20 + 6
                ep120 = seed * 10000 + s_idx * 1000 + n * 20 + 12
                a60, d60 = paired_epoch_eval(r60, NOMINAL_PARAMS, nstdb, ep60, skin_mult=sk_s[n], mismatch_mult=mi_s[n], dry_variant=var)
                a120, d120 = paired_epoch_eval(r120, NOMINAL_PARAMS, nstdb, ep120, skin_mult=sk_s[n], mismatch_mult=mi_s[n], dry_variant=var)
                z60.append(d60["z10_kohm"])
                snr60.append(d60["snr_db"])
                gap60.append(a60["snr_db"] - d60["snr_db"])
                gap120.append(a120["snr_db"] - d120["snr_db"])
            m60, lo60, hi60 = bootstrap_ci(gap60)
            m120, lo120, hi120 = bootstrap_ci(gap120)
            variants_out.append({
                "variant": var, "T_amb": T_amb,
                "dry_z10_60m_kohm": round(float(np.median(z60)), 1),
                "dry_snr_60m_db": round(float(np.median(snr60)), 2),
                "gap_60m_db": round(m60, 2), "gap_60m_ci": f"{lo60:.2f}–{hi60:.2f}",
                "gap_120m_db": round(m120, 2), "gap_120m_ci": f"{lo120:.2f}–{hi120:.2f}",
            })
    pd.DataFrame(variants_out).to_csv(OUT_DIR / "dry_electrode_variants.csv", index=False)

    # 4B. Ultra-high input impedance front-end evaluation (R1 Note 5 & Editor Note 8)
    rin_rows = []
    for R_in_val, C_in_val, cfg_label in [
        (10e6,  10e-12, "10 MΩ ∥ 10 pF (Nominal)"),
        (100e6, 10e-12, "100 MΩ ∥ 10 pF"),
        (1e9,   10e-12, "1 GΩ ∥ 10 pF (Unguarded)"),
        (10e9,  10e-12, "10 GΩ ∥ 10 pF (Unguarded)"),
        (1e9,   1e-12,  "1 GΩ ∥ 1 pF (Actively Guarded)"),
        (10e9,  1e-12,  "10 GΩ ∥ 1 pF (Actively Guarded)"),
    ]:
        for cond_name, T_amb, rh, ti in [("25 °C, 0 min", 25.0, 0.40, 0), ("50 °C, 60 min", 50.0, 0.08, 6)]:
            dry_tot, dry_div, dry_disp, dry_cmrr, agcl_tot, gap_s = [], [], [], [], [], []
            for n in range(30):
                st = simulate_interface_states(T_amb, rh, params=NOMINAL_PARAMS, g_sweat=g_s[n])
                row = {k: (v[ti] if isinstance(v, np.ndarray) else v) for k, v in st.items()}
                ep_s = seed * 10000 + (0 if T_amb == 25 else 3) * 1000 + n * 20 + ti
                ra, rd = paired_epoch_eval(row, NOMINAL_PARAMS, nstdb, ep_s, skin_mult=sk_s[n], mismatch_mult=mi_s[n],
                                           R_in_override=R_in_val, C_in_override=C_in_val)
                dry_tot.append(rd["v_pli_uv"]); dry_div.append(rd["v_div_uv"])
                dry_disp.append(rd["v_disp_uv"]); dry_cmrr.append(rd["v_cmrr_uv"])
                agcl_tot.append(ra["v_pli_uv"]); gap_s.append(ra["snr_db"] - rd["snr_db"])
            rin_rows.append({
                "Frontend": cfg_label, "Condition": cond_name,
                "Dry_VPLI_uV": round(float(np.median(dry_tot)), 2),
                "Dry_Divider_uV": round(float(np.median(dry_div)), 2),
                "Dry_DispCurrent_uV": round(float(np.median(dry_disp)), 2),
                "Dry_CMRR_uV": round(float(np.median(dry_cmrr)), 2),
                "AgCl_VPLI_uV": round(float(np.median(agcl_tot)), 2),
                "Dry_to_AgCl_Ratio": round(float(np.median(dry_tot) / np.median(agcl_tot)), 2),
                "SNR_Gap_dB": round(float(np.median(gap_s)), 2),
            })
    pd.DataFrame(rin_rows).to_csv(OUT_DIR / "ultrahigh_rin_50hz_analysis.csv", index=False)

    # 4C. Monte Carlo Cohort Convergence Analysis: N = 5, 10, 15, 20, 30, 50, 75, 100 (Reviewer 2 Note 3)
    g100, sk100, mi100 = draw_subjects(100, seed=seed)
    gaps_60_100, gaps_120_100 = [], []
    for n in range(100):
        st = simulate_interface_states(50.0, 0.08, params=NOMINAL_PARAMS, g_sweat=g100[n])
        r60 = {k: (v[6] if isinstance(v, np.ndarray) else v) for k, v in st.items()}
        r120 = {k: (v[12] if isinstance(v, np.ndarray) else v) for k, v in st.items()}
        a60, d60 = paired_epoch_eval(r60, NOMINAL_PARAMS, nstdb, seed * 10000 + 3000 + n * 20 + 6, skin_mult=sk100[n], mismatch_mult=mi100[n])
        a120, d120 = paired_epoch_eval(r120, NOMINAL_PARAMS, nstdb, seed * 10000 + 3000 + n * 20 + 12, skin_mult=sk100[n], mismatch_mult=mi100[n])
        gaps_60_100.append(a60["snr_db"] - d60["snr_db"])
        gaps_120_100.append(a120["snr_db"] - d120["snr_db"])
    conv_rows = []
    ref60 = float(np.median(gaps_60_100))
    ref120 = float(np.median(gaps_120_100))
    for N_c in [5, 10, 15, 20, 30, 50, 75, 100]:
        m60, l60, h60 = bootstrap_ci(gaps_60_100[:N_c], n_boot=5000, seed=seed + N_c)
        m120, l120, h120 = bootstrap_ci(gaps_120_100[:N_c], n_boot=5000, seed=seed + N_c)
        # Monte Carlo SE via bootstrap std
        rng_b = np.random.default_rng(seed + N_c)
        mcse60 = float(np.std(np.median(rng_b.choice(gaps_60_100[:N_c], size=(2000, N_c), replace=True), axis=1)))
        conv_rows.append({
            "N_subjects": N_c,
            "Gap_60m_med_dB": round(m60, 2), "Gap_60m_CI_width_dB": round(h60 - l60, 2),
            "MCSE_60m_dB": round(mcse60, 2), "Delta_vs_N100_60m_dB": round(abs(m60 - ref60), 2),
            "Gap_120m_med_dB": round(m120, 2), "Gap_120m_CI_width_dB": round(h120 - l120, 2),
            "Delta_vs_N100_120m_dB": round(abs(m120 - ref120), 2),
        })
    pd.DataFrame(conv_rows).to_csv(OUT_DIR / "mc_convergence_analysis.csv", index=False)

    # 4D. Noise-Level Sensitivity Sweep (Reviewer 2 Note 6)
    noise_rows = []
    for label_n, mot_sc, ma_sc, vcm_v in [
        ("Nominal (1× motion, 1× EMG, 10 mV V_cm)", 1.0, 1.0, 10e-3),
        ("Low motion (0.5× motion)", 0.5, 1.0, 10e-3),
        ("High motion (2× motion)", 2.0, 1.0, 10e-3),
        ("Severe motion (3× motion)", 3.0, 1.0, 10e-3),
        ("Low power-line (V_cm = 3 mV)", 1.0, 1.0, 3e-3),
        ("High power-line (V_cm = 30 mV)", 1.0, 1.0, 30e-3),
        ("High EMG noise (2× muscle)", 1.0, 2.0, 10e-3),
    ]:
        p_mod = {**NOMINAL_PARAMS, "V_cm": vcm_v}
        g25, g50, dh = [], [], []
        for n in range(30):
            st25 = simulate_interface_states(25.0, 0.40, params=p_mod, g_sweat=g_s[n])
            st50 = simulate_interface_states(50.0, 0.08, params=p_mod, g_sweat=g_s[n])
            r25 = {k: (v[6] if isinstance(v, np.ndarray) else v) for k, v in st25.items()}
            r50 = {k: (v[6] if isinstance(v, np.ndarray) else v) for k, v in st50.items()}
            ep = seed * 10000 + n * 20 + 6
            a25, d25 = paired_epoch_eval(r25, p_mod, nstdb, ep, skin_mult=sk_s[n], mismatch_mult=mi_s[n],
                                         noise_motion_scale=mot_sc, noise_ma_scale=ma_sc)
            a50, d50 = paired_epoch_eval(r50, p_mod, nstdb, ep, skin_mult=sk_s[n], mismatch_mult=mi_s[n],
                                         noise_motion_scale=mot_sc, noise_ma_scale=ma_sc)
            g25.append(a25["snr_db"] - d25["snr_db"])
            g50.append(a50["snr_db"] - d50["snr_db"])
            dh.append(d50["snr_db"] - d25["snr_db"])
        noise_rows.append({
            "Noise_Condition": label_n,
            "Gap_25C_60m_dB": round(float(np.median(g25)), 2),
            "Gap_50C_60m_dB": round(float(np.median(g50)), 2),
            "Dry_Heat_Gain_dB": round(float(np.median(dh)), 2),
        })
    pd.DataFrame(noise_rows).to_csv(OUT_DIR / "noise_level_sensitivity.csv", index=False)

    # 4E. Solar irradiance & trapped-clothing microclimate check (Reviewer 1 Note 2)
    micro_rows = []
    for name_m, T_cap, sol_dT, rh_ov in [
        ("Baseline 50 °C / 8 % RH (shaded, bare skin)", 37.5, 0.0, None),
        ("Direct solar irradiance (T_sk up to 39.0 °C, bare)", 39.0, 1.5, None),
        ("Non-breathable clothing microclimate (RH = 60 %)", 38.5, 1.0, 0.60),
        ("Severe clothing trap (RH = 80 %, T_sk = 39.0 °C)", 39.0, 1.5, 0.80),
    ]:
        st = simulate_interface_states(50.0, 0.08, params=NOMINAL_PARAMS, g_sweat=1.0,
                                       T_sk_cap=T_cap, solar_dT=sol_dT, rh_trap_override=rh_ov)
        z_d60 = abs(compute_impedance(10.0, "dry", st["h"][6], 1.0, 1.0, st["SR"][6], st["T_sk"][6])[0]) / 1e3
        z_a60 = abs(compute_impedance(10.0, "agcl", st["h_gel"][6], st["w"][6], st["A"][6], st["SR"][6], st["T_sk"][6])[0]) / 1e3
        micro_rows.append({
            "Microclimate": name_m, "T_sk_60m_C": round(float(st["T_sk"][6]), 1),
            "VPD_60m_kPa": round(float(st["VPD"][6]), 2), "h_60m": round(float(st["h"][6]), 3),
            "w_120m": round(float(st["w"][12]), 2), "A_120m": round(float(st["A"][12]), 2),
            "Dry_Z10_60m_kOhm": round(float(z_d60), 1), "AgCl_Z10_60m_kOhm": round(float(z_a60), 1),
        })
    pd.DataFrame(micro_rows).to_csv(OUT_DIR / "microclimate_sensitivity.csv", index=False)

    return variants_out, rin_rows, conv_rows, noise_rows, micro_rows


def run_external_validation_metrics(nstdb, seed=2026):
    """Compute exact quantitative validation error metrics (MAE, RMSE, Bias, Coverage) on Wang (2025) & SimEMG."""
    print("[5] Computing External Validation Error Metrics (Wang 2025 & SimEMG)...")
    # A. Wang 2025 real downloaded dry-contact spectra (8 non-textile dry spectra)
    wang_dir = DATA_DIR / "zenodo_wang"
    wang_z10, wang_slopes = [], []
    for p in sorted(wang_dir.glob("*.txt")):
        if "readme" in p.name.lower():
            continue
        lines = p.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
        hdr = lines[0].split(";")
        f_col = [i for i, h in enumerate(hdr) if "freq" in h.lower()][0]
        z_col = [i for i, h in enumerate(hdr) if h.strip().startswith("Z (")][0]
        fs, zs = [], []
        for ln in lines[1:]:
            parts = ln.split(";")
            if len(parts) <= max(f_col, z_col):
                continue
            try:
                fv = float(parts[f_col].replace(",", "."))
                zv = float(parts[z_col].replace(",", "."))
                if fv > 0 and zv > 0:
                    fs.append(fv); zs.append(zv)
            except Exception:
                pass
        fs, zs = np.array(fs), np.array(zs)
        z10_k = float(zs[np.argmin(np.abs(fs - 10.0))] / 1e3)
        if z10_k < 10000.0:  # exclude insulating textile prototypes (>10 MOhm)
            m = (fs >= 10) & (fs <= 1000)
            sl = float(np.polyfit(np.log10(fs[m]), np.log10(zs[m]), 1)[0])
            wang_z10.append(z10_k)
            wang_slopes.append(sl)
    wang_z10 = np.array(wang_z10)
    wang_slopes = np.array(wang_slopes)

    # Model predictions across 30 virtual subjects at 25 °C / 40 % RH, 0 min
    g_s, sk_s, mi_s = draw_subjects(30, seed=seed)
    fs_grid = np.logspace(1, 3, 25)
    mod_z10, mod_slopes = [], []
    for n in range(30):
        zs = np.abs(compute_impedance(fs_grid, "dry", FIXED_CONST["h_0"], 1.0, 1.0, 0.0, 33.0,
                                      params=NOMINAL_PARAMS, skin_mult=sk_s[n]))
        mod_z10.append(zs[0] / 1e3)
        mod_slopes.append(float(np.polyfit(np.log10(fs_grid), np.log10(zs), 1)[0]))
    mod_z10 = np.array(mod_z10)
    mod_slopes = np.array(mod_slopes)

    # Error metrics against measured Wang (2025) distribution
    med_slope_meas, med_slope_mod = float(np.median(wang_slopes)), float(np.median(mod_slopes))
    slope_bias = med_slope_mod - med_slope_meas
    slope_mae = float(np.mean(np.abs(med_slope_mod - wang_slopes)))
    slope_rmse = float(np.sqrt(np.mean((med_slope_mod - wang_slopes) ** 2)))
    slope_cov = float(100.0 * np.mean((mod_slopes >= wang_slopes.min()) & (mod_slopes <= wang_slopes.max())))

    med_z10_meas, med_z10_mod = float(np.median(wang_z10)), float(np.median(mod_z10))
    logz_bias = float(np.log10(med_z10_mod) - np.median(np.log10(wang_z10)))
    logz_mae = float(np.mean(np.abs(np.log10(med_z10_mod) - np.log10(wang_z10))))
    logz_rmse = float(np.sqrt(np.mean((np.log10(med_z10_mod) - np.log10(wang_z10)) ** 2)))
    z10_cov = float(100.0 * np.mean((mod_z10 >= wang_z10.min()) & (mod_z10 <= wang_z10.max())))

    # B. SimEMG band-by-band comparison: Polarizable vs Non-Polarizable dry model vs Measured SimEMG
    # Published/measured SimEMG medians from Section 4.9 (Atanasoski et al., 2022, 2023):
    simemg_meas = {"1–5 Hz": 4.3, "5–20 Hz": 0.2, "20–100 Hz": 0.0, "Overall SNR gap": 0.1}
    sos_sim_bp = signal.butter(4, [1.0, 100.0], btype="bandpass", fs=FS, output="sos")
    sos_1_5 = signal.butter(4, [1.0, 5.0], btype="bandpass", fs=FS, output="sos")
    sos_5_20 = signal.butter(4, [5.0, 20.0], btype="bandpass", fs=FS, output="sos")
    sos_20_100 = signal.butter(4, [20.0, 100.0], btype="bandpass", fs=FS, output="sos")
    b_n, a_n = signal.iirnotch(50.0, 30.0, FS)

    def eval_simemg_variant(dvar):
        br = {"1–5 Hz": [], "5–20 Hz": [], "20–100 Hz": [], "Overall SNR gap": []}
        for n in range(30):
            st25 = simulate_interface_states(25.0, 0.40, params=NOMINAL_PARAMS, g_sweat=g_s[n])
            r0 = {k: (v[0] if isinstance(v, np.ndarray) else v) for k, v in st25.items()}
            ep = seed * 10000 + 999 + n
            ra, rd = paired_epoch_eval(r0, NOMINAL_PARAMS, nstdb, ep, skin_mult=sk_s[n], mismatch_mult=mi_s[n],
                                       dry_variant=dvar, noise_ma_scale=3.8, return_waveforms=True)
            sa_sim = signal.sosfiltfilt(sos_sim_bp, signal.filtfilt(b_n, a_n, ra["s_raw"]))[int(FS):int(9*FS)]
            xa_sim = signal.sosfiltfilt(sos_sim_bp, signal.filtfilt(b_n, a_n, ra["x_raw"]))[int(FS):int(9*FS)]
            sd_sim = signal.sosfiltfilt(sos_sim_bp, signal.filtfilt(b_n, a_n, rd["s_raw"]))[int(FS):int(9*FS)]
            xd_sim = signal.sosfiltfilt(sos_sim_bp, signal.filtfilt(b_n, a_n, rd["x_raw"]))[int(FS):int(9*FS)]
            na_sig = xa_sim - sa_sim
            nd_sig = xd_sim - sd_sim
            for bname, sos_b in [("1–5 Hz", sos_1_5), ("5–20 Hz", sos_5_20), ("20–100 Hz", sos_20_100)]:
                pa = np.mean(signal.sosfiltfilt(sos_b, na_sig) ** 2) + 1e-18
                pd_ = np.mean(signal.sosfiltfilt(sos_b, nd_sig) ** 2) + 1e-18
                br[bname].append(10.0 * np.log10(pd_ / pa))
            snr_a = 10.0 * np.log10(np.sum(sa_sim ** 2) / (np.sum(na_sig ** 2) + 1e-18))
            snr_d = 10.0 * np.log10(np.sum(sd_sim ** 2) / (np.sum(nd_sig ** 2) + 1e-18))
            br["Overall SNR gap"].append(snr_a - snr_d)
        return {k: round(float(np.median(v)), 2) for k, v in br.items()}

    simemg_pol = eval_simemg_variant("polarizable")
    simemg_nonpol = eval_simemg_variant("non_polarizable")

    pol_errs = np.array([simemg_pol[k] - simemg_meas[k] for k in simemg_meas])
    np_errs = np.array([simemg_nonpol[k] - simemg_meas[k] for k in simemg_meas])

    metrics = {
        "wang_measured_z10_kohm": [round(float(x), 1) for x in wang_z10],
        "wang_measured_slopes": [round(float(x), 3) for x in wang_slopes],
        "wang_slope": {"meas_med": round(med_slope_meas, 2), "mod_med": round(med_slope_mod, 2),
                       "bias": round(slope_bias, 2), "mae": round(slope_mae, 2),
                       "rmse": round(slope_rmse, 2), "coverage_pct": round(slope_cov, 1)},
        "wang_z10": {"meas_med_kohm": round(med_z10_meas, 0), "mod_med_kohm": round(med_z10_mod, 0),
                     "log10_bias": round(logz_bias, 2), "log10_mae": round(logz_mae, 2),
                     "log10_rmse": round(logz_rmse, 2), "coverage_pct": round(z10_cov, 1)},
        "simemg_polarizable": {
            "preds": simemg_pol,
            "mean_bias_dB": round(float(np.mean(pol_errs)), 2),
            "mae_dB": round(float(np.mean(np.abs(pol_errs))), 2),
            "rmse_dB": round(float(np.sqrt(np.mean(pol_errs ** 2))), 2),
        },
        "simemg_non_polarizable": {
            "preds": simemg_nonpol,
            "mean_bias_dB": round(float(np.mean(np_errs)), 2),
            "mae_dB": round(float(np.mean(np.abs(np_errs))), 2),
            "rmse_dB": round(float(np.sqrt(np.mean(np_errs ** 2))), 2),
        },
    }
    return metrics, wang_z10, wang_slopes, mod_z10, mod_slopes


def generate_300dpi_figures(df_mc, df_prcc, abc_raw, act_res, val_metrics, wang_z10, wang_slopes, mod_z10, mod_slopes, nstdb):
    print("[6] Generating all 9 figures at 300 DPI PNG...")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # --- FIGURE 1: Electrode impedance under heat exposure ---
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.0), dpi=300)
    freqs = np.logspace(-1, 3, 200)
    st25 = simulate_interface_states(25.0, 0.40)
    st50 = simulate_interface_states(50.0, 0.08)

    for ax, etype, title in [(axes[0, 0], "agcl", "Ag/AgCl (hydrogel)"), (axes[0, 1], "dry", "Dry electrode")]:
        ax.axvspan(0.5, 40.0, color="#EEEEEE", alpha=0.7, zorder=0)
        for st_c, ti, ls, col, lbl in [
            (st25, 0, ":", "#2E8B57", "25 °C, 0 min"),
            (st25, 6, "-", "#2E8B57", "25 °C, 60 min"),
            (st50, 0, ":", "#7B112C", "50 °C, 0 min"),
            (st50, 6, "-", "#7B112C", "50 °C, 60 min"),
        ]:
            h_u = st_c["h_gel"][ti] if etype == "agcl" else st_c["h"][ti]
            w_u = st_c["w"][ti] if etype == "agcl" else 1.0
            A_u = st_c["A"][ti] if etype == "agcl" else 1.0
            z = np.abs(compute_impedance(freqs, etype, h_u, w_u, A_u, st_c["SR"][ti], st_c["T_sk"][ti])) / 1e3
            ax.loglog(freqs, z, linestyle=ls, color=col, lw=1.8, label=lbl)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("|Z| (kΩ)")
        ax.set_title(title, loc="right", fontsize=9.5)
        ax.legend(frameon=False, loc="lower left")
    axes[0, 0].text(-0.14, 1.06, "(a)", transform=axes[0, 0].transAxes, fontweight="bold", fontsize=10.5)
    axes[0, 1].text(-0.14, 1.06, "(b)", transform=axes[0, 1].transAxes, fontweight="bold", fontsize=10.5)

    for ax, col_a, col_d, ylab, panel in [
        (axes[1, 0], "agcl_z10", "dry_z10", "|Z| at 10 Hz (kΩ)", "(c)"),
        (axes[1, 1], "agcl_vpli", "dry_vpli", "50 Hz interference (µV)", "(d)"),
    ]:
        for label, T_amb, rh, col in SCENARIOS:
            sub = df_mc[df_mc["scenario"] == label]
            g_a = sub.groupby("t_min")[col_a]
            g_d = sub.groupby("t_min")[col_d]
            ts = g_a.median().index.values
            ax.semilogy(ts, g_a.median().values, "-o", ms=3, lw=1.6, color=col)
            ax.fill_between(ts, g_a.quantile(0.25), g_a.quantile(0.75), color=col, alpha=0.14)
            ax.semilogy(ts, g_d.median().values, "--o", ms=3, lw=1.6, color=col)
            ax.fill_between(ts, g_d.quantile(0.25), g_d.quantile(0.75), color=col, alpha=0.14)
        ax.set_xlabel("Exposure time (min)")
        ax.set_ylabel(ylab)
        ax.text(-0.14, 1.06, panel, transform=ax.transAxes, fontweight="bold", fontsize=10.5)

    handles = [plt.Line2D([0], [0], color=c, lw=1.8, label=l) for l, _, _, c in SCENARIOS]
    handles += [plt.Line2D([0], [0], color="k", lw=1.8, ls="-", label="Ag/AgCl (hydrogel)"),
                plt.Line2D([0], [0], color="k", lw=1.8, ls="--", label="Dry")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(FIG_DIR / "Figure_1.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 2: Thermophysiological drivers and interface states ---
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.8), dpi=300)
    panels_2 = [
        (axes[0, 0], "T_sk", "Skin temperature (°C)", "(a)"),
        (axes[0, 1], "SR", "Local sweat rate (mg·cm⁻²·min⁻¹)", "(b)"),
        (axes[1, 0], "h", "Dry-interface hydration, h (—)", "(c)"),
        (axes[1, 1], "A", "Ag/AgCl adhesive contact area, A (—)", "(d)"),
    ]
    for ax, col_y, ylab, plbl in panels_2:
        for label, T_amb, rh, col in SCENARIOS:
            sub = df_mc[df_mc["scenario"] == label]
            g = sub.groupby("t_min")[col_y]
            ts = g.median().index.values
            ax.plot(ts, g.median().values, "-o", ms=3, lw=1.7, color=col, label=label)
            ax.fill_between(ts, g.quantile(0.25), g.quantile(0.75), color=col, alpha=0.16)
        ax.set_xlabel("Exposure time (min)")
        ax.set_ylabel(ylab)
        ax.text(-0.14, 1.05, plbl, transform=ax.transAxes, fontweight="bold", fontsize=10.5)
    handles2 = [plt.Line2D([0], [0], color=c, lw=1.8, marker="o", ms=3, label=l) for l, _, _, c in SCENARIOS]
    fig.legend(handles=handles2, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIG_DIR / "Figure_2.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 3: Temporal evolution of ECG signal quality ---
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), dpi=300)
    for ax, col_a, col_d, ylab, is_log, plbl in [
        (axes[0], "agcl_snr", "dry_snr", "SNR, monitoring band (dB)", False, "(a)"),
        (axes[1], "agcl_qrs", "dry_qrs", "QRS amplitude error (%)", True, "(b)"),
    ]:
        for label, T_amb, rh, col in SCENARIOS:
            sub = df_mc[df_mc["scenario"] == label]
            ga = sub.groupby("t_min")[col_a]
            gd = sub.groupby("t_min")[col_d]
            ts = ga.median().index.values
            fn = ax.semilogy if is_log else ax.plot
            fn(ts, ga.median().values, "-o", ms=3, lw=1.6, color=col)
            ax.fill_between(ts, ga.quantile(0.25), ga.quantile(0.75), color=col, alpha=0.14)
            fn(ts, gd.median().values, "--o", ms=3, lw=1.6, color=col)
            ax.fill_between(ts, gd.quantile(0.25), gd.quantile(0.75), color=col, alpha=0.14)
        ax.set_xlabel("Exposure time (min)")
        ax.set_ylabel(ylab)
        ax.text(-0.12, 1.05, plbl, transform=ax.transAxes, fontweight="bold", fontsize=10.5)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(FIG_DIR / "Figure_3.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 4: Paired electrode comparison at rest ---
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), dpi=300)
    temps = [25, 35, 45, 50]
    pos_a = np.arange(len(temps)) - 0.17
    pos_d = np.arange(len(temps)) + 0.17
    data_a = [df_mc[(df_mc["T_amb"] == T) & (df_mc["t_min"] == 60)]["agcl_snr"].values for T in temps]
    data_d = [df_mc[(df_mc["T_amb"] == T) & (df_mc["t_min"] == 60)]["dry_snr"].values for T in temps]
    bp1 = axes[0].boxplot(data_a, positions=pos_a, widths=0.28, patch_artist=True, showfliers=False,
                          boxprops=dict(facecolor="#6BAED6", edgecolor="#1F4E78"), medianprops=dict(color="k", lw=1.5))
    bp2 = axes[0].boxplot(data_d, positions=pos_d, widths=0.28, patch_artist=True, showfliers=False,
                          boxprops=dict(facecolor="#FDAE6B", edgecolor="#8C4A19"), medianprops=dict(color="k", lw=1.5))
    axes[0].set_xticks(np.arange(len(temps)))
    axes[0].set_xticklabels([f"{T} °C" for T in temps])
    axes[0].set_xlabel("Ambient temperature (°C)")
    axes[0].set_ylabel("SNR, monitoring band (dB), 60 min")
    axes[0].legend([bp1["boxes"][0], bp2["boxes"][0]], ["Ag/AgCl (hydrogel)", "Dry"], frameon=False, loc="lower right")
    axes[0].text(-0.12, 1.05, "(a)", transform=axes[0].transAxes, fontweight="bold", fontsize=10.5)

    for t_ep, off, col, mk, lbl in [(60, -0.10, "#222222", "o", "60 min"), (120, 0.10, "#888888", "s", "120 min")]:
        meds, err_lo, err_hi = [], [], []
        for T in temps:
            vals = df_mc[(df_mc["T_amb"] == T) & (df_mc["t_min"] == t_ep)]["gap_snr"].values
            m, lo, hi = bootstrap_ci(vals)
            meds.append(m); err_lo.append(m - lo); err_hi.append(hi - m)
        axes[1].errorbar(np.arange(len(temps)) + off, meds, yerr=[err_lo, err_hi], fmt=mk, color=col,
                         capsize=4, lw=1.5, ms=6, label=lbl)
    axes[1].axhline(0, color="k", lw=0.9)
    axes[1].set_xticks(np.arange(len(temps)))
    axes[1].set_xticklabels([f"{T} °C" for T in temps])
    axes[1].set_xlabel("Ambient temperature (°C)")
    axes[1].set_ylabel("Ag/AgCl − Dry SNR (dB), median [95 % CI]")
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].text(-0.12, 1.05, "(b)", transform=axes[1].transAxes, fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure_4.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 5: Representative ECG waveforms ---
    fig, axes = plt.subplots(4, 1, figsize=(8.2, 7.6), sharex=True, dpi=300)
    st25_0 = simulate_interface_states(25.0, 0.40)
    st50_0 = simulate_interface_states(50.0, 0.08)
    r25_60 = {k: (v[6] if isinstance(v, np.ndarray) else v) for k, v in st25_0.items()}
    r50_60 = {k: (v[6] if isinstance(v, np.ndarray) else v) for k, v in st50_0.items()}
    a25_w, d25_w = paired_epoch_eval(r25_60, NOMINAL_PARAMS, nstdb, 20260006, return_waveforms=True)
    a50_w, d50_w = paired_epoch_eval(r50_60, NOMINAL_PARAMS, nstdb, 20260006, return_waveforms=True)
    for ax, wf, col, title in [
        (axes[0], a25_w, "#0072B2", "Ag/AgCl (hydrogel), 25 °C, 60 min"),
        (axes[1], d25_w, "#D55E00", "Dry electrode, 25 °C, 60 min"),
        (axes[2], a50_w, "#0072B2", "Ag/AgCl (hydrogel), 50 °C, 60 min"),
        (axes[3], d50_w, "#D55E00", "Dry electrode, 50 °C, 60 min"),
    ]:
        ax.plot(wf["t"], wf["s_f"], color="#888888", lw=1.1, label="Ground-truth ECG")
        ax.plot(wf["t"], wf["x_f"], color=col, lw=1.25, label=title.split(",")[0])
        ax.set_ylabel("Amplitude (mV)")
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_ylim(-0.6, 1.35)
    axes[-1].set_xlabel("Time (s)")
    h5 = [plt.Line2D([0], [0], color="#888888", lw=1.3, label="Ground-truth ECG"),
          plt.Line2D([0], [0], color="#0072B2", lw=1.5, label="Recorded, Ag/AgCl (hydrogel)"),
          plt.Line2D([0], [0], color="#D55E00", lw=1.5, label="Recorded, Dry")]
    fig.legend(handles=h5, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.045, 1, 1])
    fig.savefig(FIG_DIR / "Figure_5.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 6: Calibrated uncertainty and global sensitivity (Rest) ---
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})
    vdata = [abc_raw["gap_50_60"], abc_raw["dry_heat_60"], abc_raw["agcl_heat_60"]]
    vcols = ["#45B39D", "#D291BC", "#7FB3D5"]
    vp = axes[0].violinplot(vdata, showmedians=True, showextrema=True)
    for b, c in zip(vp["bodies"], vcols):
        b.set_facecolor(c); b.set_alpha(0.75)
    for k in ["cmedians", "cbars", "cmins", "cmaxes"]:
        vp[k].set_color("k"); vp[k].set_linewidth(1.2)
    axes[0].axhline(0, color="k", lw=0.9)
    axes[0].set_xticks([1, 2, 3])
    axes[0].set_xticklabels(["Ag/AgCl − Dry\n50 °C", "Dry\n50 − 25 °C", "Ag/AgCl\n50 − 25 °C"])
    axes[0].set_ylabel("SNR difference (dB), 60 min")
    for i, arr in enumerate(vdata, 1):
        pct = 100.0 * np.mean(arr > 0)
        axes[0].text(i, max(np.max(arr) + 1.5, 20.5), f"same sign\n{pct:.0f} %", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(min(-4.5, np.min(vdata) - 1.5), max(25.0, np.max(vdata) + 5.5))
    axes[0].text(-0.15, 1.05, "(a)", transform=axes[0].transAxes, fontweight="bold", fontsize=10.5)

    # Top 8 parameters by max |PRCC| across rest outcomes
    df_p = df_prcc.copy()
    df_p["max_rest"] = df_p[["Rest_Gap_50C_60min_PRCC", "Rest_Dry_Heat_50vs25_PRCC", "Rest_AgCl_Heat_50vs25_PRCC"]].abs().max(axis=1)
    top8 = df_p.sort_values("max_rest", ascending=True).tail(8)
    y_pos = np.arange(len(top8))
    h_bar = 0.25
    lbl_map = {
        "v_drift": "Dry drift", "sigma_0": "Motion artefact level", "k_adh": "Adhesive failure rate",
        "R_sc_dry": "Dry SC resistance", "k_ev": "Evaporation rate", "k_dry": "Gel drying rate",
        "R_d_min": "Sweat-duct resistance", "R_sc_hyd": "Hydrated SC resistance",
        "k_acc": "Sweat accumulation rate", "SR_max": "Max. sweat rate", "c_dry": "Dry motion coupling",
        "c_agcl": "Ag/AgCl motion coupling", "R_c_dry": "Dry contact resistance", "V_cm": "50 Hz V_cm",
        "R_in": "Input resistance", "Ea": "Skin activation energy",
    }
    axes[1].barh(y_pos - h_bar, top8["Rest_Gap_50C_60min_PRCC"], height=h_bar, color="#16A085", label="Ag/AgCl − Dry gap, 50 °C")
    axes[1].barh(y_pos,         top8["Rest_Dry_Heat_50vs25_PRCC"], height=h_bar, color="#C77DAA", label="Dry: 50 °C − 25 °C")
    axes[1].barh(y_pos + h_bar, top8["Rest_AgCl_Heat_50vs25_PRCC"], height=h_bar, color="#5DADE2", label="Ag/AgCl: 50 °C − 25 °C")
    for idx_r, (_, r) in enumerate(top8.iterrows()):
        for off, c_r, c_p in [(-h_bar, "Rest_Gap_50C_60min_PRCC", "Rest_Gap_50C_60min_p"),
                              (0, "Rest_Dry_Heat_50vs25_PRCC", "Rest_Dry_Heat_50vs25_p"),
                              (h_bar, "Rest_AgCl_Heat_50vs25_PRCC", "Rest_AgCl_Heat_50vs25_p")]:
            if r[c_p] < 0.05:
                v = r[c_r]
                axes[1].text(v + (0.04 if v >= 0 else -0.06), idx_r + off, "*", va="center", ha="center", fontsize=9)
    axes[1].axvline(0, color="k", lw=0.9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([lbl_map.get(k, k) for k in top8["Parameter"]])
    axes[1].set_xlim(-1.05, 1.05)
    axes[1].set_xlabel("PRCC (* p < 0.05)")
    axes[1].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.34), ncol=2)
    axes[1].text(-0.12, 1.05, "(b)", transform=axes[1].transAxes, fontweight="bold", fontsize=10.5)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG_DIR / "Figure_6.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 7: Physical activity effects and robustness ---
    fig = plt.figure(figsize=(8.4, 7.0), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])
    ax7a = fig.add_subplot(gs[0, 0])
    ax7b = fig.add_subplot(gs[0, 1])
    ax7c = fig.add_subplot(gs[1, :])

    lvls = ["rest", "light", "moderate"]
    x7 = np.arange(3)
    a_med = [act_res[l]["agcl_med"] for l in lvls]
    a_lo = [act_res[l]["agcl_med"] - act_res[l]["agcl_q25"] for l in lvls]
    a_hi = [act_res[l]["agcl_q75"] - act_res[l]["agcl_med"] for l in lvls]
    d_med = [act_res[l]["dry_med"] for l in lvls]
    d_lo = [act_res[l]["dry_med"] - act_res[l]["dry_q25"] for l in lvls]
    d_hi = [act_res[l]["dry_q75"] - act_res[l]["dry_med"] for l in lvls]
    ax7a.errorbar(x7, a_med, yerr=[a_lo, a_hi], fmt="-o", color="#0072B2", capsize=4, lw=1.7, label="Ag/AgCl (hydrogel)")
    ax7a.errorbar(x7, d_med, yerr=[d_lo, d_hi], fmt="--o", color="#D55E00", capsize=4, lw=1.7, label="Dry")
    ax7a.set_xticks(x7); ax7a.set_xticklabels(["Rest", "Light", "Moderate"])
    ax7a.set_xlabel("Physical activity level")
    ax7a.set_ylabel("SNR, monitoring band (dB), 50 °C, 120 min")
    ax7a.legend(frameon=False, loc="upper right")
    ax7a.text(-0.14, 1.05, "(a)", transform=ax7a.transAxes, fontweight="bold", fontsize=10.5)

    v7 = [abc_raw["gap_rest_120"], abc_raw["gap_light_120"], abc_raw["gap_mod_120"]]
    vp7 = ax7b.violinplot(v7, showmedians=True, showextrema=True)
    for b in vp7["bodies"]:
        b.set_facecolor("#B07D8A"); b.set_alpha(0.75)
    for k in ["cmedians", "cbars", "cmins", "cmaxes"]:
        vp7[k].set_color("k"); vp7[k].set_linewidth(1.2)
    ax7b.axhline(0, color="k", lw=0.9)
    ax7b.set_xticks([1, 2, 3]); ax7b.set_xticklabels(["Rest", "Light", "Moderate"])
    ax7b.set_xlabel("Physical activity level")
    ax7b.set_ylabel("Ag/AgCl − Dry SNR (dB), calibrated sets")
    ymax7 = max(np.max(v7) + 4.0, 22.0)
    for i, arr in enumerate(v7, 1):
        pct_d = 100.0 * np.mean(arr < 0)
        ax7b.text(i, ymax7 - 2.5, f"Dry better\n{pct_d:.0f} %", ha="center", va="bottom", fontsize=8)
    ax7b.set_ylim(min(-26, np.min(v7) - 2), ymax7 + 3.5)
    ax7b.text(-0.14, 1.05, "(b)", transform=ax7b.transAxes, fontweight="bold", fontsize=10.5)

    df_p2 = df_prcc.copy()
    df_p2["max_act"] = df_p2[["Activity_Light_Gap_50C_120min_PRCC", "Activity_Moderate_Gap_50C_120min_PRCC"]].abs().max(axis=1)
    top8_a = df_p2.sort_values("max_act", ascending=True).tail(8)
    y_a = np.arange(len(top8_a))
    ax7c.barh(y_a - 0.17, top8_a["Activity_Light_Gap_50C_120min_PRCC"], height=0.32, color="#5DADE2", label="Gap, light activity, 50 °C, 120 min")
    ax7c.barh(y_a + 0.17, top8_a["Activity_Moderate_Gap_50C_120min_PRCC"], height=0.32, color="#C77DAA", label="Gap, moderate activity, 50 °C, 120 min")
    for idx_r, (_, r) in enumerate(top8_a.iterrows()):
        for off, c_r, c_p in [(-0.17, "Activity_Light_Gap_50C_120min_PRCC", "Activity_Light_Gap_50C_120min_p"),
                              (0.17, "Activity_Moderate_Gap_50C_120min_PRCC", "Activity_Moderate_Gap_50C_120min_p")]:
            if r[c_p] < 0.05:
                v = r[c_r]
                ax7c.text(v + (0.04 if v >= 0 else -0.04), idx_r + off, "*", va="center", ha="center", fontsize=9)
    ax7c.axvline(0, color="k", lw=0.9)
    ax7c.set_yticks(y_a)
    ax7c.set_yticklabels([lbl_map.get(k, k) for k in top8_a["Parameter"]])
    ax7c.set_xlim(-1.05, 1.05)
    ax7c.set_xlabel("PRCC (* p < 0.05)")
    ax7c.legend(frameon=False, loc="lower left")
    ax7c.text(-0.07, 1.05, "(c)", transform=ax7c.transAxes, fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure_7.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 8: ERA5 summer climate of southern Iraq ---
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=300)
    all_t, all_rh = [], []
    days_by_site = {}
    for s_key, s_lbl, col in [
        ("Basra", "Basra", "#7B112C"),
        ("Dhi_Qar_Nasiriyah", "Dhi Qar (Nasiriyah)", "#D95F52"),
        ("Maysan_Amarah", "Maysan (Amarah)", "#E69F00"),
    ]:
        d = json.loads((DATA_DIR / "era5" / f"{s_key}_2015_2024_JJA.json").read_text())
        t_arr = np.array(d["temperature_2m"], dtype=float)
        rh_arr = np.array(d["relative_humidity_2m"], dtype=float)
        all_t.append(t_arr); all_rh.append(rh_arr)
        t_days = t_arr.reshape(10, 92, 24)
        days_by_site[s_lbl] = (np.sum(np.max(t_days, axis=2) >= 45.0, axis=1), col)
    T_all = np.concatenate(all_t)
    RH_all = np.concatenate(all_rh)
    hb = axes[0].hexbin(T_all, RH_all, gridsize=45, bins="log", cmap="Greys", mincnt=1)
    cb = fig.colorbar(hb, ax=axes[0])
    cb.set_label("ERA5 hours (log scale)")
    axes[0].axvline(45.0, color="#D55E00", ls=":", lw=1.2)
    for T_sc, rh_sc, col in [(35, 20, "#E69F00"), (45, 11, "#D95F52"), (50, 8, "#7B112C")]:
        m = (T_all >= T_sc - 0.5) & (T_all <= T_sc + 0.5)
        n_h = int(np.sum(m))
        q25, q50, q75 = np.percentile(RH_all[m], [25, 50, 75])
        axes[0].errorbar(T_sc, q50, yerr=[[q50 - q25], [q75 - q50]], fmt="o", mfc=col, mec="k",
                         ecolor=col, ms=7, capsize=3, label=f"{T_sc} °C / {q50:.0f} % RH (n = {n_h} h)")
    axes[0].set_xlabel("Air temperature, 2 m (°C)")
    axes[0].set_ylabel("Relative humidity (%)")
    axes[0].set_xlim(24, 54); axes[0].set_ylim(0, 102)
    axes[0].legend(frameon=False, loc="upper right", fontsize=7.5)
    axes[0].text(-0.14, 1.05, "(a)", transform=axes[0].transAxes, fontweight="bold", fontsize=10.5)

    yrs = np.arange(2015, 2025)
    bw = 0.26
    for idx_s, (s_lbl, (d_arr, col)) in enumerate(days_by_site.items()):
        axes[1].bar(yrs + (idx_s - 1) * bw, d_arr, width=bw, color=col, label=s_lbl)
    axes[1].set_xticks(yrs)
    axes[1].set_xticklabels([str(y) for y in yrs], rotation=45)
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Days with T_max ≥ 45 °C (June–August)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=7.5)
    axes[1].text(-0.14, 1.05, "(b)", transform=axes[1].transAxes, fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure_8.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 9: External validation on independent data (including non-polarizable variant) ---
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=300)
    axes[0].semilogx(mod_z10, mod_slopes, "o", color="#D55E00", ms=4.5, alpha=0.8, label="Model, virtual subjects (n = 30)")
    axes[0].semilogx(wang_z10, wang_slopes, "s", color="k", ms=6.5, label="Measured dry electrodes (Wang, 2025)")
    axes[0].set_xlabel("Dry-electrode |Z| at 10 Hz (kΩ)")
    axes[0].set_ylabel("Spectral slope d log|Z| / d log f (10–1000 Hz)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.8)
    axes[0].text(-0.14, 1.05, "(a)", transform=axes[0].transAxes, fontweight="bold", fontsize=10.5)

    bands = ["1–5 Hz", "5–20 Hz", "20–100 Hz", "Overall\nSNR gap"]
    bkeys = ["1–5 Hz", "5–20 Hz", "20–100 Hz", "Overall SNR gap"]
    xb = np.arange(4)
    meas_v = [4.3, 0.2, 0.0, 0.1]
    meas_lo = [4.3 - 2.1, 0.2 - 0.0, 0.0, 0.1 - 0.0]
    meas_hi = [8.6 - 4.3, 0.6 - 0.2, 0.1, 0.3 - 0.1]
    pol_v = [val_metrics["simemg_polarizable"]["preds"][k] for k in bkeys]
    np_v = [val_metrics["simemg_non_polarizable"]["preds"][k] for k in bkeys]
    axes[1].errorbar(xb - 0.22, meas_v, yerr=[meas_lo, meas_hi], fmt="s", color="k", capsize=3.5, ms=6, label="Measured (SimEMG, paired)")
    axes[1].plot(xb, pol_v, "o", color="#D55E00", ms=6, label="Model, polarizable dry (10 MΩ)")
    axes[1].plot(xb + 0.22, np_v, "^", color="#2E8B57", ms=6.5, label="Model, non-polarizable dry")
    axes[1].axhline(0, color="k", lw=0.9)
    axes[1].set_xticks(xb); axes[1].set_xticklabels(bands)
    axes[1].set_xlabel("Frequency band")
    axes[1].set_ylabel("Dry − Ag/AgCl noise / SNR gap (dB)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=7.5)
    axes[1].text(-0.14, 1.05, "(b)", transform=axes[1].transAxes, fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure_9.png", dpi=300)
    plt.close(fig)
    print("    Saved Figure_1.png .. Figure_9.png at 300 DPI.")


if __name__ == "__main__":
    nstdb = load_nstdb_all(DATA_DIR / "nstdb")
    df_mc = run_primary_monte_carlo(nstdb, n_subj=30, seed=2026)
    df_prcc, abc_summary, abc_raw = run_abc_and_prcc(nstdb, n_acc=150, n_subj_abc=10, seed=2026)
    act_res = run_reconciled_activity(nstdb, n_subj=30, seed=2026)
    variants_out, rin_rows, conv_rows, noise_rows, micro_rows = run_secondary_variants_and_sensitivities(nstdb, seed=2026)
    val_metrics, wang_z10, wang_slopes, mod_z10, mod_slopes = run_external_validation_metrics(nstdb, seed=2026)

    # Save master JSON summary of all quantitative findings
    primary_summary = {}
    for T in [25, 35, 45, 50]:
        for tm in [0, 60, 120]:
            sub = df_mc[(df_mc["T_amb"] == T) & (df_mc["t_min"] == tm)]
            primary_summary[f"T{T}_t{tm}"] = {
                "agcl_snr_med": round(float(sub["agcl_snr"].median()), 2),
                "dry_snr_med": round(float(sub["dry_snr"].median()), 2),
                "gap_ci": [round(x, 2) for x in bootstrap_ci(sub["gap_snr"])],
                "dry_z10_med": round(float(sub["dry_z10"].median()), 1),
                "agcl_z10_med": round(float(sub["agcl_z10"].median()), 1),
                "dry_vpli_med": round(float(sub["dry_vpli"].median()), 1),
                "agcl_vpli_med": round(float(sub["agcl_vpli"].median()), 1),
            }
    # Heat gain for dry and Ag/AgCl at 60 min (50 vs 25 C)
    d50 = df_mc[(df_mc["T_amb"] == 50) & (df_mc["t_min"] == 60)].sort_values("subject")
    d25 = df_mc[(df_mc["T_amb"] == 25) & (df_mc["t_min"] == 60)].sort_values("subject")
    primary_summary["dry_heat_gain_50vs25_60m"] = [round(x, 2) for x in bootstrap_ci(d50["dry_snr"].values - d25["dry_snr"].values)]
    primary_summary["agcl_heat_gain_50vs25_60m"] = [round(x, 2) for x in bootstrap_ci(d50["agcl_snr"].values - d25["agcl_snr"].values)]

    master = {
        "primary_summary": primary_summary,
        "abc_summary": abc_summary,
        "activity_reconciled": act_res,
        "dry_variants": variants_out,
        "ultrahigh_rin": rin_rows,
        "mc_convergence": conv_rows,
        "noise_sensitivity": noise_rows,
        "microclimate_sensitivity": micro_rows,
        "external_validation": val_metrics,
    }
    (OUT_DIR / "master_results_summary.json").write_text(json.dumps(master, indent=2))
    generate_300dpi_figures(df_mc, df_prcc, abc_raw, act_res, val_metrics, wang_z10, wang_slopes, mod_z10, mod_slopes, nstdb)
    print("ALL ANALYSES AND 300 DPI FIGURES COMPLETE!")
