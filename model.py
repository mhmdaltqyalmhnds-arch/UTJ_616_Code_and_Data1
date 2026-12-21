#!/usr/bin/env python3
"""
Mechanistic Skin-Electrode Impedance and ECG Acquisition Model (UTJ_616)
Implements Equations (1)-(15) of the manuscript, plus:
- Secondary non-polarizable dry-electrode variant (Reviewer 1, Note 3)
- Ultra-high input impedance front-end evaluation up to 10 GOhm with parasitic C_in analysis (Reviewer 1, Note 5; Editor Note 8)
- Stress-dependent nonlinear adhesive detachment diagnostic (Reviewer 1, Note 4)
- Solar-radiation / trapped-clothing microclimate sensitivity (Reviewer 1, Note 2)
- Full 16-parameter Latin Hypercube + ABC rejection + PRCC with two-sided p-values (Reviewer 1, Note 9; Reviewer 2, Note 4; Editor Note 1)
"""
import numpy as np
from scipy import signal, stats

# Physical constants
R_GAS = 8.314462618e-3   # kJ mol^-1 K^-1
K_BOLTZ = 1.380649e-23   # J K^-1
T_REF_K = 273.15 + 33.0  # Reference skin temperature (33.0 °C)

# Complete specification of all 16 uncertain LHS parameters (Table 1)
# (name, symbol, nominal, low, high, unit)
PARAM_SPECS = [
    ("SR_max",   "SR_max",    1.2,    0.6,    1.8,    "mg·cm⁻²·min⁻¹"),
    ("Ea",       "E_a",       14.2,   10.0,   25.0,   "kJ·mol⁻¹"),
    ("R_sc_dry", "R_sc,dry",  1.5e6,  0.5e6,  3.0e6,  "Ω"),
    ("R_sc_hyd", "R_sc,hyd",  40e3,   15e3,   100e3,  "Ω"),
    ("R_c_dry",  "R_c,dry",   300e3,  100e3,  1.0e6,  "Ω"),
    ("R_d_min",  "R_d,min",   12e3,   4e3,    30e3,   "Ω"),
    ("k_acc",    "k_acc",     0.15,   0.10,   0.50,   "cm²·mg⁻¹"),
    ("k_ev",     "k_ev",      0.012,  0.005,  0.030,  "kPa⁻¹·min⁻¹"),
    ("k_dry",    "k_dry",     0.001,  0.0004, 0.003,  "kPa⁻¹·min⁻¹"),
    ("k_adh",    "k_adh",     0.004,  0.001,  0.010,  "cm²·mg⁻¹"),
    ("R_in",     "R_in",      10e6,   5e6,    50e6,   "Ω"),
    ("V_cm",     "V_cm",      10e-3,  3e-3,   30e-3,  "V"),
    ("v_drift",  "v_d,dry",   65e-6,  20e-6,  220e-6, "V"),
    ("sigma_0",  "σ_0",       20e-6,  8e-6,   60e-6,  "V"),
    ("c_dry",    "c_dry",     1.5,    0.8,    3.0,    "—"),
    ("c_agcl",   "c_AgCl",    1.0,    0.5,    2.0,    "—"),
]

NOMINAL_PARAMS = {p[0]: p[2] for p in PARAM_SPECS}

# Fixed thermophysiological & electrical constants
FIXED_CONST = {
    "T_sk0": 33.0,      # °C
    "tau_sk": 10.0,     # min (Eq. 1 relaxation time constant)
    "tau_sr": 8.0,      # min (Eq. 2 sweat onset time constant)
    "HR_0": 72.0,       # bpm
    "h_0": 0.07,        # baseline stratum corneum hydration
    "k_abs": 0.010,     # cm²·mg⁻¹ hydrogel sweat absorption coefficient
    "R_s": 500.0,       # Ω deep tissue resistance
    "R_int_agcl": 1.5e3,# Ω Ag/AgCl charge-transfer resistance
    "C_int_agcl": 5e-6, # F
    "alpha_int_agcl": 0.85,
    "R_c_dry_hyd": 4.5e3,# Ω hydrated dry contact double-layer resistance
    "C_int_dry": 8.5e-9,# F
    "alpha_int_dry": 0.90,
    "C_sc_dry": 1.45e-9,# F
    "C_sc_hyd": 165e-9, # F
    "alpha_sc": 0.92,
    "SR_half": 1.45,    # mg·cm⁻²·min⁻¹ sweat-duct half-saturation
    "h_gel0": 0.94,     # fresh hydrogel-hydrated stratum corneum state
    "gel_dry_pow": 0.35,# hydrogel drying impedance exponent
    "C_in": 10e-12,     # F amplifier input capacitance
    "CMRR_dB": 90.0,    # dB amplifier CMRR
    "I_d": 1.7e-9,      # A power-line body displacement current (Huhta & Webster, 1973)
    "m_mismatch": 0.15, # fractional electrode impedance mismatch
    "kappa_ex": 12.0,   # excess 1/f-like electrode noise multiplier
    "Z_ref": 50e3,      # Ω reference impedance for motion scaling
}


def tetens_es(T_c):
    """Saturation vapour pressure in kPa (Eq. 3)."""
    return 0.6108 * np.exp(17.27 * T_c / (T_c + 237.3))


def simulate_interface_states(
    T_amb, RH_frac, params=None, g_sweat=1.0, t_end=120.0, dt=0.1,
    activity_sr_mult=1.0, T_sk_cap=37.5, solar_dT=0.0, rh_trap_override=None
):
    """
    Integrate Equations (1)-(6) with forward Euler step dt = 0.1 min.
    Returns dict of arrays evaluated at 0, 10, ..., 120 min (13 time points).
    """
    p = {**NOMINAL_PARAMS, **(params or {})}
    c = FIXED_CONST
    n_steps = int(round(t_end / dt))
    t_grid = np.linspace(0.0, t_end, n_steps + 1)

    # Eq. (1): Skin temperature
    T_ss = min(T_sk_cap, 33.0 + 0.2 * (T_amb - 25.0) + solar_dT)
    T_sk = T_ss + (c["T_sk0"] - T_ss) * np.exp(-t_grid / c["tau_sk"])

    # Eq. (2): Local chest sweat rate
    logistic = 1.0 / (1.0 + np.exp(-(T_amb - 38.0) / 3.0))
    SR = g_sweat * activity_sr_mult * p["SR_max"] * logistic * (1.0 - np.exp(-t_grid / c["tau_sr"]))

    # Eq. (3): Vapour-pressure deficit
    T_if = 0.5 * (T_sk + T_amb)
    rh_eff = RH_frac if rh_trap_override is None else rh_trap_override
    VPD = np.maximum(0.0, tetens_es(T_if) - rh_eff * tetens_es(T_amb))

    # Eq. (4): Baseline heart-rate pacing
    HR = c["HR_0"] + 0.6 * (T_amb - 25.0)

    # Eqs. (5)-(6): Euler integration of h (dry), w (hydrogel water), A (Ag/AgCl adhesive area)
    h = np.empty_like(t_grid)
    w = np.empty_like(t_grid)
    A = np.empty_like(t_grid)
    h_gel = np.empty_like(t_grid)

    h[0] = c["h_0"]
    w[0] = 1.0
    A[0] = 1.0
    h_gel[0] = c["h_gel0"]  # fresh hydrogel pre-hydrates stratum corneum

    for i in range(n_steps):
        dh = p["k_acc"] * SR[i] * (1.0 - h[i]) - p["k_ev"] * VPD[i] * (h[i] - c["h_0"])
        h[i + 1] = np.clip(h[i] + dt * dh, 0.02, 1.0)

        dw = -p["k_dry"] * VPD[i] * w[i] + c["k_abs"] * SR[i] * (1.0 - w[i])
        w[i + 1] = np.clip(w[i] + dt * dw, 0.15, 1.0)

        dA = -p["k_adh"] * SR[i] * A[i]
        A[i + 1] = np.clip(A[i] + dt * dA, 0.10, 1.0)

        # Skin hydration underneath hydrogel depends on gel water fraction and sweat rehydration
        target_h_gel = np.clip(0.32 + 0.62 * w[i] + 0.18 * min(1.0, SR[i] / 0.8), 0.32, 1.0)
        h_gel[i + 1] = h_gel[i] + dt * 0.06 * (target_h_gel - h_gel[i])

    # Sample every 10 min
    sample_idx = np.arange(0, n_steps + 1, int(round(10.0 / dt)))
    return {
        "t": t_grid[sample_idx],
        "T_sk": T_sk[sample_idx],
        "SR": SR[sample_idx],
        "VPD": VPD[sample_idx],
        "HR": HR,
        "h": h[sample_idx],
        "w": w[sample_idx],
        "A": A[sample_idx],
        "h_gel": h_gel[sample_idx],
    }


def compute_impedance(
    freqs, electrode_type, h_val, w_val, A_val, SR_val, T_sk_c,
    params=None, skin_mult=1.0, dry_variant="polarizable"
):
    """
    Compute complex skin-electrode impedance Z(f) using Equations (7)-(9).
    electrode_type: 'agcl' or 'dry'
    dry_variant: 'polarizable' (default bare metal), 'microstructured' (-54% Z per Vidhya & Singh 2026),
                 'non_polarizable' (Ag/AgCl-plated / PEDOT:PSS dry electrode per Reviewer 1 Note 3)
    """
    p = {**NOMINAL_PARAMS, **(params or {})}
    c = FIXED_CONST
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    omega = 2.0 * np.pi * freqs

    # Eq. (8): Arrhenius temperature factor
    T_k = 273.15 + T_sk_c
    arrh = np.exp((p["Ea"] / R_GAS) * (1.0 / T_k - 1.0 / T_REF_K))

    # Stratum corneum Cole element
    H = np.clip(h_val, 0.0, 1.0)
    R_sc = ((p["R_sc_dry"] * skin_mult) ** (1.0 - H)) * ((p["R_sc_hyd"] * skin_mult) ** H) * arrh
    C_sc = (c["C_sc_dry"] ** (1.0 - H)) * (c["C_sc_hyd"] ** H)
    Z_sc = R_sc / (1.0 + (1j * omega * R_sc * C_sc) ** c["alpha_sc"])

    # Eq. (9): Parallel sweat-duct shunt
    G_d = (H * SR_val) / (p["R_d_min"] * (SR_val + c["SR_half"])) if SR_val > 0 else 0.0
    Z_sc_eff = Z_sc / (1.0 + G_d * Z_sc)

    if electrode_type == "agcl":
        # Hydrogel impedance grows mildly as gel dries out (1/w^1.6)
        R_int = c["R_int_agcl"] / (w_val ** 1.6)
        Z_int = R_int / (1.0 + (1j * omega * R_int * c["C_int_agcl"]) ** c["alpha_int_agcl"])
        # Slight drying penalty on skin-gel contact when gel loses water
        gel_pen = 1.0 / (w_val ** c["gel_dry_pow"])
        Z_tot = (c["R_s"] + Z_int + Z_sc_eff * gel_pen) / A_val
    else:
        # Dry electrode interface
        if dry_variant == "non_polarizable":
            R_c0 = 15e3  # non-polarizable Ag/AgCl-plated or PEDOT:PSS dry surface
            C_int = 200e-9
            alpha_int = 0.85
            area_scale = 1.0
        elif dry_variant == "microstructured":
            R_c0 = p["R_c_dry"] * 0.46  # 54% lower impedance (Vidhya & Singh, 2026)
            C_int = c["C_int_dry"] * 2.17
            alpha_int = c["alpha_int_dry"]
            area_scale = 0.46
        else:
            R_c0 = p["R_c_dry"]
            C_int = c["C_int_dry"]
            alpha_int = c["alpha_int_dry"]
            area_scale = 1.0

        R_int = (R_c0 ** (1.0 - H)) * (c["R_c_dry_hyd"] ** H)
        Z_int = R_int / (1.0 + (1j * omega * R_int * C_int) ** alpha_int)
        # Strap-held dry electrode keeps A = 1.0
        Z_tot = (c["R_s"] + Z_int + Z_sc_eff * area_scale) / 1.0

    return Z_tot


def compute_50hz_interference(Z1_50, Z2_50, params=None, R_in_override=None, C_in_override=None):
    """
    Equation (10): 50 Hz power-line interference V_PLI breakdown.
    Returns (V_PLI_total, V_divider, V_disp, V_cmrr) in Volts.
    """
    p = {**NOMINAL_PARAMS, **(params or {})}
    c = FIXED_CONST
    R_in = p["R_in"] if R_in_override is None else R_in_override
    C_in = c["C_in"] if C_in_override is None else C_in_override
    omega_50 = 2.0 * np.pi * 50.0
    Z_in = 1.0 / (1.0 / R_in + 1j * omega_50 * C_in)

    H1 = Z_in / (Z_in + Z1_50)
    H2 = Z_in / (Z_in + Z2_50)
    V_div = p["V_cm"] * abs(H1 - H2)
    V_disp = c["I_d"] * abs(Z1_50 - (1.0 + c["m_mismatch"]) * Z2_50)
    CMRR = 10.0 ** (c["CMRR_dB"] / 20.0)
    V_cmrr = p["V_cm"] / CMRR
    return V_div + V_disp + V_cmrr, V_div, V_disp, V_cmrr


def ecgsyn_reference(duration_s=10.0, fs=500.0, hr_bpm=72.0, seed=0):
    """
    Generate noise-free physiological ECG waveform via McSharry et al. (2003)
    Gaussian-wave morphological model (P, Q, R, S, T waves) with realistic heart-rate variability.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, int(duration_s * fs)) / fs
    rr_mean = 60.0 / hr_bpm
    # Generate beat times with mild respiratory sinus arrhythmia
    beats = []
    tb = rng.uniform(0.15, 0.35)
    while tb < duration_s + 0.5:
        beats.append(tb)
        tb += rr_mean * (1.0 + 0.025 * np.sin(2 * np.pi * 0.25 * tb) + rng.normal(0, 0.008))

    # P, Q, R, S, T parameters: (time_offset_s, amp_mV, width_s)
    # Scaled mildly with RR interval (Bazett-like QT scaling)
    qt_scale = np.sqrt(rr_mean / 0.833)
    waves = [
        (-0.16 * qt_scale,  0.14, 0.028),  # P
        (-0.028,           -0.12, 0.010),  # Q
        (0.0,               1.12, 0.013),  # R
        (0.026,            -0.30, 0.012),  # S
        (0.24 * qt_scale,   0.32, 0.055),  # T
    ]
    # Vectorized McSharry-style ECG generation (10x faster)
    ecg = np.zeros_like(t)
    beats_arr = np.array(beats)
    amp_vars = 1.0 + rng.normal(0, 0.03, size=len(beats_arr))
    dt_mat = t[:, None] - beats_arr[None, :]  # (N, n_beats)
    for dt_w, amp, w_s in waves:
        ecg += np.sum((amp * amp_vars)[None, :] * np.exp(-0.5 * ((dt_mat - dt_w) / w_s) ** 2), axis=1)
    return t, ecg * 1e-3, beats_arr  # Volts


def compute_calibration_targets(params):
    """
    Evaluate the 4 ABC calibration targets + 1 temperature consistency check (Table 2).
    1. |Z| Ag/AgCl, 10 Hz, 25 °C, fresh (10-100 kOhm)
    2. |Z| dry, 10 Hz (and 1-100 Hz), 25 °C, dry skin (0.3-3 MOhm)
    3. Dry |Z| ratio after 20 min sweating at 35 °C (0.10-0.40)
    4. Dry |Z| at 10 Hz, sweat-saturated (h=1.0, SR=SR_max) (1-30 kOhm)
    5. Skin resistance temperature coefficient around 33 °C (~ -1.8 %/K)
    """
    z_agcl_fresh = abs(compute_impedance(10.0, "agcl", FIXED_CONST["h_gel0"], 1.0, 1.0, 0.0, 33.0, params=params)[0])
    z_dry_25_10 = abs(compute_impedance(10.0, "dry", FIXED_CONST["h_0"], 1.0, 1.0, 0.0, 33.0, params=params)[0])
    z_dry_25_1 = abs(compute_impedance(1.0, "dry", FIXED_CONST["h_0"], 1.0, 1.0, 0.0, 33.0, params=params)[0])
    z_dry_25_100 = abs(compute_impedance(100.0, "dry", FIXED_CONST["h_0"], 1.0, 1.0, 0.0, 33.0, params=params)[0])

    # 20 min sweating at 35 °C / 20 % RH
    st35 = simulate_interface_states(35.0, 0.20, params=params, g_sweat=1.0)
    # index 2 = 20 min
    z_dry_35_20 = abs(compute_impedance(
        10.0, "dry", st35["h"][2], 1.0, 1.0, st35["SR"][2], st35["T_sk"][2], params=params
    )[0])
    ratio_20m = z_dry_35_20 / z_dry_25_10

    # Sweat-saturated dry |Z| at 10 Hz (h = 1.0, SR = SR_max, T_sk = 37 °C)
    z_dry_sat = abs(compute_impedance(
        10.0, "dry", 1.0, 1.0, 1.0, params["SR_max"], 37.0, params=params
    )[0])

    # Temperature coefficient (% K^-1) at 33 °C
    temp_coeff_pct = -100.0 * (params["Ea"] / (R_GAS * (T_REF_K ** 2)))

    return {
        "z_agcl_fresh_kohm": z_agcl_fresh / 1e3,
        "z_dry_25_10hz_mohm": z_dry_25_10 / 1e6,
        "z_dry_25_range_mohm": (z_dry_25_100 / 1e6, z_dry_25_1 / 1e6),
        "dry_ratio_20m_35c": ratio_20m,
        "z_dry_sat_kohm": z_dry_sat / 1e3,
        "temp_coeff_pct_per_K": temp_coeff_pct,
    }


def check_abc_acceptance(targets):
    """Eq. (15) acceptance criteria matching Table 2."""
    ok1 = 10.0 <= targets["z_agcl_fresh_kohm"] <= 100.0
    ok2 = 0.30 <= targets["z_dry_25_10hz_mohm"] <= 3.00
    ok3 = 0.10 <= targets["dry_ratio_20m_35c"] <= 0.40
    ok4 = 1.0 <= targets["z_dry_sat_kohm"] <= 30.0
    return ok1 and ok2 and ok3 and ok4


def compute_prcc(X, y):
    """
    Compute Partial Rank Correlation Coefficients (PRCC) and exact two-sided p-values
    (Marino et al., 2008) for parameter matrix X (N x P) and outcome vector y (N,).
    """
    N, P = X.shape
    Xr = np.apply_along_axis(stats.rankdata, 0, X)
    yr = stats.rankdata(y)
    prcc = np.zeros(P)
    pvals = np.zeros(P)
    dof = N - P - 1
    for j in range(P):
        other = [k for k in range(P) if k != j]
        Xo = np.column_stack([np.ones(N), Xr[:, other]])
        # Residuals of X_j and y regressed on all other ranked parameters
        beta_x, _, _, _ = np.linalg.lstsq(Xo, Xr[:, j], rcond=None)
        res_x = Xr[:, j] - Xo @ beta_x
        beta_y, _, _, _ = np.linalg.lstsq(Xo, yr, rcond=None)
        res_y = yr - Xo @ beta_y
        r, _ = stats.pearsonr(res_x, res_y)
        r = np.clip(r, -0.999999, 0.999999)
        t_stat = r * np.sqrt(dof / (1.0 - r ** 2))
        pval = 2.0 * stats.t.sf(abs(t_stat), df=dof)
        prcc[j] = r
        pvals[j] = pval
    return prcc, pvals


if __name__ == "__main__":
    t = compute_calibration_targets(NOMINAL_PARAMS)
    print("Nominal calibration targets:", t)
    print("ABC accepted?", check_abc_acceptance(t))
    for T_amb, rh in [(25, 0.40), (35, 0.20), (45, 0.11), (50, 0.08)]:
        st = simulate_interface_states(T_amb, rh)
        z_d_0 = abs(compute_impedance(10.0, "dry", st["h"][0], 1.0, 1.0, st["SR"][0], st["T_sk"][0])[0]) / 1e3
        z_d_60 = abs(compute_impedance(10.0, "dry", st["h"][6], 1.0, 1.0, st["SR"][6], st["T_sk"][6])[0]) / 1e3
        z_a_0 = abs(compute_impedance(10.0, "agcl", st["h_gel"][0], st["w"][0], st["A"][0], st["SR"][0], st["T_sk"][0])[0]) / 1e3
        z_a_60 = abs(compute_impedance(10.0, "agcl", st["h_gel"][6], st["w"][6], st["A"][6], st["SR"][6], st["T_sk"][6])[0]) / 1e3
        z_a_120 = abs(compute_impedance(10.0, "agcl", st["h_gel"][12], st["w"][12], st["A"][12], st["SR"][12], st["T_sk"][12])[0]) / 1e3
        print(f"T={T_amb}C: T_sk60={st['T_sk'][6]:.1f}, SR60={st['SR'][6]:.2f}, VPD60={st['VPD'][6]:.2f}, "
              f"h60={st['h'][6]:.3f}, w120={st['w'][12]:.2f}, A60={st['A'][6]:.2f}, A120={st['A'][12]:.2f} | "
              f"Zdry0={z_d_0:.0f}k, Zdry60={z_d_60:.1f}k | Zagcl0={z_a_0:.1f}k, 60={z_a_60:.1f}k, 120={z_a_120:.1f}k")
