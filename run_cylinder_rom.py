import os
import sys
import time
import numpy as np
from scipy.linalg import eigh, eig, block_diag
from scipy.signal import savgol_filter
from scipy.integrate import solve_ivp
from scipy.stats import qmc

from postprocess import save_all_outputs

# Default paths and hyperparams
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "cylinder_dataset/cylinder_re100_dataset.npz"
OUT_DIR = "results"

TRAIN_RATIO = 0.70
POD_ENERGY_TARGET = 0.999
MAX_POD_MODES = 10

# Savitzky-Golay smoothing params (window must be odd)
SG_WINDOW = 11
SG_ORDER = 3

N_BOOTSTRAP = 30
TRIAD_SNR_CUTOFF = 1.2
SOBOL_SAMPLES = 128
TIMING_RUNS = 20


def make_quad_library(A):
    """Build [1, a, a_j*a_k] feature matrix (upper-triangular quadratic pairs)."""
    r, nt = A.shape
    pairs = []
    for j in range(r):
        for k in range(j, r):
            pairs.append((j, k))
    idx_i = np.array([p[0] for p in pairs])
    idx_j = np.array([p[1] for p in pairs])

    quad_terms = (A[idx_i] * A[idx_j]).T
    Theta = np.hstack([np.ones((nt, 1)), A.T, quad_terms])
    return Theta, pairs, idx_i, idx_j


def build_skew_constraints(r, n_feat, pairs):
    """
    Linear equality constraints C_eq @ w = 0 enforcing a^T Q(a, a) = 0
    so nonlinear advection only transfers energy between modes.
    """
    n_vars = r * n_feat
    quad_offset = 1 + r
    pair_map = {pair: i for i, pair in enumerate(pairs)}

    def col_idx(mode, pair):
        return mode * n_feat + quad_offset + pair_map[pair]

    rows = []

    # 1) self-interaction: Q_{p,p,p} = 0
    for p in range(r):
        row = np.zeros(n_vars)
        row[col_idx(p, (p, p))] = 1.0
        rows.append(row)

    # 2) pairwise exchange: Q_{q,p,p} + Q_{p,p,q} = 0
    for p in range(r):
        for q in range(r):
            if p == q:
                continue
            row = np.zeros(n_vars)
            row[col_idx(q, (p, p))] = 1.0
            row[col_idx(p, (min(p, q), max(p, q)))] = 1.0
            rows.append(row)

    # 3) three-mode triads: Q_{p,q,s} + Q_{q,p,s} + Q_{s,p,q} = 0
    for p in range(r):
        for q in range(p + 1, r):
            for s in range(q + 1, r):
                row = np.zeros(n_vars)
                row[col_idx(p, (q, s))] = 1.0
                row[col_idx(q, (p, s))] = 1.0
                row[col_idx(s, (p, q))] = 1.0
                rows.append(row)

    return np.array(rows)


def fit_kkt_ridge(Theta, dA_T, C_eq, alpha, active_mask=None):
    """Solve ridge-regularized least squares subject to C_eq w = 0 (and optional zero mask)."""
    n_feat, r = Theta.shape[1], dA_T.shape[1]
    n_vars = r * n_feat

    H_block = Theta.T @ Theta + alpha * np.eye(n_feat)
    rhs = (Theta.T @ dA_T).T.ravel()

    if active_mask is not None and not np.all(active_mask):
        zero_idx = np.where(~active_mask)[0]
        Z = np.zeros((len(zero_idx), n_vars))
        Z[np.arange(len(zero_idx)), zero_idx] = 1.0
        C_full = np.vstack([C_eq, Z])
    else:
        C_full = C_eq

    # SVD drops redundant rows when pruning overlaps with skew constraints
    # (otherwise the KKT matrix goes singular)
    _, svals, Vt = np.linalg.svd(C_full, full_matrices=False)
    rank = int(np.sum(svals > 1e-12 * max(svals[0], 1.0)))
    C_indep = Vt[:rank]

    H_big = block_diag(*([H_block] * r))
    KKT = np.block([
        [H_big, C_indep.T],
        [C_indep, np.zeros((rank, rank))]
    ])
    b = np.concatenate([rhs, np.zeros(rank)])
    sol = np.linalg.solve(KKT, b)
    return sol[:n_vars].reshape(r, n_feat).T


def quad_ode_rhs(t, a, W, idx_i, idx_j):
    feat = np.concatenate(([1.0], a, a[idx_i] * a[idx_j]))
    return feat @ W


def run_ivp_checked(rhs_fn, t_eval, y0, blowup_norm, rtol=1e-6, atol=1e-8):
    # stop early if a trajectory blows up (mainly needed for linear/unconstrained tests)
    def blowup_event(t, y):
        return blowup_norm - float(np.linalg.norm(y))
    blowup_event.terminal = True
    blowup_event.direction = -1

    sol = solve_ivp(
        rhs_fn,
        (t_eval[0], t_eval[-1]),
        y0,
        t_eval=t_eval,
        method="RK45",
        rtol=rtol,
        atol=atol,
        events=blowup_event,
    )
    if sol.success and sol.y.shape[1] == len(t_eval):
        return sol.y, True

    out = np.full((len(y0), len(t_eval)), np.nan)
    if sol.y.shape[1] > 0:
        out[:, :sol.y.shape[1]] = sol.y
    return out, False


def compute_dmd(X, dt, rank):
    X1, X2 = X[:, :-1], X[:, 1:]
    U, s, Vt = np.linalg.svd(X1, full_matrices=False)
    k = min(rank, len(s))
    Ur, sr, Vr = U[:, :k], s[:k], Vt[:k].T

    A_tilde = Ur.T @ X2 @ Vr @ np.diag(1.0 / sr)
    mu, W_eig = eig(A_tilde)
    modes = X2 @ Vr @ np.diag(1.0 / sr) @ W_eig

    omega = np.log(mu.astype(complex) + 1e-15) / dt
    freqs = np.abs(np.imag(omega)) / (2.0 * np.pi)
    growths = np.real(omega)
    amps = np.abs(np.linalg.pinv(modes) @ X1[:, 0])

    # pick dominant oscillatory mode (ignore static mean mode at f ~ 0)
    osc_idx = np.where(freqs > 1e-6)[0]
    dom = osc_idx[int(np.argmax(amps[osc_idx]))] if len(osc_idx) > 0 else 0
    return mu, freqs, growths, amps, float(freqs[dom]), float(growths[dom])


def compute_bispectrum(sig, dt, nperseg=64, overlap=32):
    nperseg = min(nperseg, len(sig))
    step = max(1, nperseg - min(overlap, nperseg // 2))
    win = np.hanning(nperseg)

    blocks = []
    for start in range(0, len(sig) - nperseg + 1, step):
        blocks.append(sig[start:start + nperseg] * win)

    Xf = np.array([np.fft.rfft(b) for b in blocks])
    freqs = np.fft.rfftfreq(nperseg, d=dt)
    nf = len(freqs) // 2

    B = np.zeros((nf, nf), dtype=complex)
    for i in range(nf):
        for j in range(nf):
            B[i, j] = np.mean(Xf[:, i] * Xf[:, j] * np.conj(Xf[:, i + j]))
    return freqs[:nf], np.abs(B)


def main():
    # --- 1. Load snapshots & chronological train/val split ---
    npz_file = DATA_PATH if os.path.isfile(DATA_PATH) else os.path.basename(DATA_PATH)
    data = np.load(npz_file)

    U = data["U"].astype(float)
    V = data["V"].astype(float)
    nx, ny, nt = U.shape
    n_pts = nx * ny
    dt = float(data["dt"])

    D = float(data["D"]) if "D" in data else 1.0
    u_inf = float(data["u_inlet"]) if "u_inlet" in data else 1.0
    Re = float(data["Re"]) if "Re" in data else 100.0
    Ma = float(data["Ma"]) if "Ma" in data else np.nan
    x_coords = data["x_coords"].astype(float) if "x_coords" in data else np.arange(nx, dtype=float)
    y_coords = data["y_coords"].astype(float) if "y_coords" in data else np.arange(ny, dtype=float)
    dx = float(x_coords[1] - x_coords[0]) if len(x_coords) > 1 else 1.0
    dy = float(y_coords[1] - y_coords[0]) if len(y_coords) > 1 else 1.0
    extent = [x_coords[0], x_coords[-1], y_coords[0], y_coords[-1]]
    fom_sec_per_step = float(data["fom_time_per_step_sec"]) if "fom_time_per_step_sec" in data else np.nan
    st_scale = D / u_inf

    t_offline_start = time.perf_counter()

    # Keep chronological order (random split leaks future wake phases into training)
    n_train = int(round(TRAIN_RATIO * nt))
    n_val = nt - n_train

    U_mean = np.mean(U[:, :, :n_train], axis=2)
    V_mean = np.mean(V[:, :, :n_train], axis=2)

    Up_train = U[:, :, :n_train] - U_mean[..., None]
    Vp_train = V[:, :, :n_train] - V_mean[..., None]
    X_train = np.vstack([Up_train.reshape(n_pts, n_train), Vp_train.reshape(n_pts, n_train)])

    Up_val = U[:, :, n_train:] - U_mean[..., None]
    Vp_val = V[:, :, n_train:] - V_mean[..., None]
    X_val = np.vstack([Up_val.reshape(n_pts, n_val), Vp_val.reshape(n_pts, n_val)])

    # --- 2. Snapshot POD (Sirovich) ---
    C_time = (X_train.T @ X_train) / (n_train - 1.0)
    evals, evecs = eigh(C_time)
    order = np.argsort(evals)[::-1]
    lam = np.maximum(evals[order], 0.0)
    svals = np.sqrt(lam * (n_train - 1.0))

    energy_frac = lam / (np.sum(lam) + 1e-15)
    cum_energy = np.cumsum(energy_frac)
    hits = np.where(cum_energy >= POD_ENERGY_TARGET)[0]
    r = max(2, min(int(hits[0] + 1) if len(hits) else len(lam), MAX_POD_MODES, n_train - 2))

    Phi = (X_train @ evecs[:, order[:r]]) / np.sqrt(np.maximum(lam[:r], 1e-15) * (n_train - 1.0))[None, :]
    ortho_mat = np.abs(Phi.T @ Phi - np.eye(r))
    ortho_err = float(np.linalg.norm(ortho_mat))

    A_train = Phi.T @ X_train
    A_val = Phi.T @ X_val
    t_train = np.arange(n_train, dtype=float) * dt

    # --- 3. Denoising & time derivatives ---
    win = min(SG_WINDOW, n_train if n_train % 2 == 1 else n_train - 1)
    A_smooth = savgol_filter(A_train, win, SG_ORDER, deriv=0, axis=1, mode="interp")
    dA_dt = savgol_filter(A_train, win, SG_ORDER, deriv=1, delta=dt, axis=1, mode="interp")
    dA_fd = np.gradient(A_train, dt, axis=1)  # just for plotting comparison

    # --- 4. KKT quadratic regression, CV, and bootstrap triad pruning ---
    Theta, pairs, idx_i, idx_j = make_quad_library(A_smooth)
    n_feat = Theta.shape[1]
    C_eq = build_skew_constraints(r, n_feat, pairs)

    # time-blocked 80/20 split inside training window to pick ridge alpha
    alpha_grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3]
    split_idx = max(int(0.8 * n_train), 6)
    cv_errors = []
    for a in alpha_grid:
        W_tmp = fit_kkt_ridge(Theta[:split_idx], dA_dt[:, :split_idx].T, C_eq, a)
        pred_inner = Theta[split_idx:] @ W_tmp
        err = np.linalg.norm(dA_dt[:, split_idx:].T - pred_inner) / (np.linalg.norm(dA_dt[:, split_idx:].T) + 1e-12)
        cv_errors.append(float(err))
    alpha_best = alpha_grid[int(np.argmin(cv_errors))]

    # bootstrap ensemble before pruning to measure triad SNR
    rng = np.random.default_rng(42)
    W_boot_raw = []
    for _ in range(N_BOOTSTRAP):
        samp = rng.integers(0, n_train, size=n_train)
        W_boot_raw.append(fit_kkt_ridge(Theta[samp], dA_dt[:, samp].T, C_eq, alpha_best))
    W_boot_raw = np.array(W_boot_raw)

    mu_w = np.mean(W_boot_raw, axis=0)
    sd_w = np.std(W_boot_raw, axis=0, ddof=1) + 1e-12

    # prune whole coupled triads so we don't break skew-symmetry
    active_mask = np.ones(r * n_feat, dtype=bool)
    triad_snrs = []
    for row in C_eq:
        grp = np.where(np.abs(row) > 0.5)[0]
        if len(grp) == 0:
            continue
        max_snr = max(abs(mu_w[v % n_feat, v // n_feat]) / sd_w[v % n_feat, v // n_feat] for v in grp)
        triad_snrs.append(float(max_snr))
        if max_snr < TRIAD_SNR_CUTOFF:
            active_mask[grp] = False

    # final refit with pruned mask + post-pruning bootstrap ensemble for UQ
    W = fit_kkt_ridge(Theta, dA_dt.T, C_eq, alpha_best, active_mask)
    W_boot = []
    for _ in range(N_BOOTSTRAP):
        samp = rng.integers(0, n_train, size=n_train)
        W_boot.append(fit_kkt_ridge(Theta[samp], dA_dt[:, samp].T, C_eq, alpha_best, active_mask))
    W_boot = np.array(W_boot)

    # quick sanity check on skew-symmetry residual (should be ~1e-15)
    kkt_res = float(np.max(np.abs(C_eq @ W.T.ravel())))
    dA_pred = (Theta @ W).T
    r2_deriv = float(1.0 - np.sum((dA_dt - dA_pred) ** 2) / (np.sum((dA_dt - np.mean(dA_dt)) ** 2) + 1e-12))
    active_q = int(np.sum(np.abs(W[1 + r:]) > 1e-14))
    total_q = r * len(pairs)
    L_mat = W[1:1 + r].T

    # linear ROM baseline for comparison
    Theta_lin = np.hstack([np.ones((n_train, 1)), A_smooth.T])
    W_lin = np.linalg.solve(Theta_lin.T @ Theta_lin + alpha_best * np.eye(1 + r), Theta_lin.T @ dA_dt.T)

    t_offline = time.perf_counter() - t_offline_start

    # --- 5. Held-out autonomous validation ---
    t_val = np.arange(n_val, dtype=float) * dt
    blowup_lim = 50.0 * max(float(np.max(np.linalg.norm(A_smooth, axis=0))), 1.0)

    run_times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        a_rom, _ = run_ivp_checked(lambda t, a: quad_ode_rhs(t, a, W, idx_i, idx_j), t_val, A_val[:, 0], blowup_lim)
        run_times.append(time.perf_counter() - t0)
    t_online = float(np.median(run_times))

    # integrate bootstrap ensemble for +/- 2 sigma bands
    A_ens = []
    for Wb in W_boot:
        traj, _ = run_ivp_checked(lambda t, a, Wb=Wb: quad_ode_rhs(t, a, Wb, idx_i, idx_j), t_val, A_val[:, 0], blowup_lim)
        A_ens.append(traj)
    A_ens = np.array(A_ens)

    mu_a = np.nanmean(A_ens, axis=0)
    sd_a = np.nanstd(A_ens, axis=0, ddof=1)
    cov_per_mode = 100.0 * np.mean(np.abs(A_val - mu_a) <= 2.0 * sd_a, axis=1)
    cov_2sigma = float(np.mean(cov_per_mode))

    c_lin, L_lin = W_lin[0], W_lin[1:].T
    a_lin, _ = run_ivp_checked(lambda t, a: c_lin + L_lin @ a, t_val, A_val[:, 0], blowup_lim)

    nrmse_rom = float(np.linalg.norm(A_val - a_rom) / (np.linalg.norm(A_val) + 1e-12))
    nrmse_lin = float(np.linalg.norm(A_val - a_lin) / (np.linalg.norm(A_val) + 1e-12)) if np.all(np.isfinite(a_lin)) else np.nan

    mode_metrics = []
    for k in range(r):
        yt, yp, yl = A_val[k], a_rom[k], a_lin[k]
        denom = float(np.linalg.norm(yt) + 1e-12)
        nr = float(np.linalg.norm(yt - yp) / denom)
        rm = float(np.sqrt(np.mean((yt - yp) ** 2)))
        r2 = float(1.0 - np.sum((yt - yp) ** 2) / (np.sum((yt - np.mean(yt)) ** 2) + 1e-12))
        corr = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else 0.0
        nl = float(np.linalg.norm(yt - yl) / denom) if np.all(np.isfinite(yl)) else np.nan
        mode_metrics.append([k + 1, nr, rm, r2, corr, float(cov_per_mode[k]), nl])

    # reconstruct 2D velocity fields and compare against POD projection floor
    U_val, V_val = U[:, :, n_train:], V[:, :, n_train:]
    X_rec = Phi @ a_rom
    U_rom = X_rec[:n_pts].reshape(nx, ny, n_val) + U_mean[..., None]
    V_rom = X_rec[n_pts:].reshape(nx, ny, n_val) + V_mean[..., None]
    U_proj = (Phi @ A_val)[:n_pts].reshape(nx, ny, n_val) + U_mean[..., None]

    u_l2_err = float(np.linalg.norm(U_val - U_rom) / (np.linalg.norm(U_val) + 1e-12))
    v_l2_err = float(np.linalg.norm(V_val - V_rom) / (np.linalg.norm(V_val) + 1e-12))
    u_pod_floor = float(np.linalg.norm(U_val - U_proj) / (np.linalg.norm(U_val) + 1e-12))

    tke_fom = 0.5 * np.sum(A_val ** 2, axis=0)
    tke_rom = 0.5 * np.sum(a_rom ** 2, axis=0)
    tke_err = float(np.linalg.norm(tke_fom - tke_rom) / (np.linalg.norm(tke_fom) + 1e-12))

    fom_val_sec = fom_sec_per_step * int(round((n_val - 1) * dt))
    speedup = fom_val_sec / max(t_online, 1e-12) if np.isfinite(fom_val_sec) else np.nan

    # --- 6. Sobol sensitivity analysis on initial modal perturbations ---
    # 128 samples runs fast; bump SOBOL_SAMPLES to 256+ if smoother estimates are needed
    half_width = 0.10 * (np.std(A_smooth, axis=1) + 1e-6)
    lb = A_val[:, 0] - half_width
    ub = A_val[:, 0] + half_width
    t_qoi = np.arange(min(30, n_val), dtype=float) * dt

    def eval_mean_tke(a0):
        y, ok = run_ivp_checked(lambda t, a: quad_ode_rhs(t, a, W, idx_i, idx_j), t_qoi, a0, blowup_lim, 1e-4, 1e-6)
        return float(np.mean(0.5 * np.sum(y ** 2, axis=0))) if ok else np.nan

    lhs_A = qmc.scale(qmc.LatinHypercube(r, seed=7).random(SOBOL_SAMPLES), lb, ub)
    lhs_B = qmc.scale(qmc.LatinHypercube(r, seed=1007).random(SOBOL_SAMPLES), lb, ub)
    yA = np.array([eval_mean_tke(row) for row in lhs_A])
    yB = np.array([eval_mean_tke(row) for row in lhs_B])
    var_y = float(np.nanvar(yA, ddof=1)) + 1e-15

    S1 = np.zeros(r)
    ST = np.zeros(r)
    for j in range(r):
        AB = lhs_A.copy()
        AB[:, j] = lhs_B[:, j]
        yAB = np.array([eval_mean_tke(row) for row in AB])
        S1[j] = float(np.nanmean(yB * (yAB - yA)) / var_y)
        ST[j] = float(0.5 * np.nanmean((yA - yAB) ** 2) / var_y)

    # --- 7. Long-horizon stability, trapping region, DMD, and bispectrum ---
    t_long = np.arange(0.0, max(5.0 * t_val[-1], 5000.0) + 1e-8, dt)
    a_long, _ = run_ivp_checked(lambda t, a: quad_ode_rhs(t, a, W, idx_i, idx_j), t_long, A_val[:, 0], blowup_lim, 1e-7, 1e-9)
    valid_steps = np.all(np.isfinite(a_long), axis=0)
    a_lv, t_lv = a_long[:, valid_steps], t_long[valid_steps]

    E_long = 0.5 * np.sum(a_lv ** 2, axis=0)
    conv_power = np.zeros(a_lv.shape[1])
    W_quad = W[1 + r:]
    for k in range(a_lv.shape[1]):
        ak = a_lv[:, k]
        conv_power[k] = float(np.dot(ak, (ak[idx_i] * ak[idx_j]) @ W_quad))

    # Jacobian at mean state for Schlegel-Noack trapping check
    a_bar = np.mean(A_smooth, axis=1)
    J_mat = L_mat.copy()
    Q_mat = W_quad.T
    for p_idx, (j, k) in enumerate(pairs):
        J_mat[:, j] += Q_mat[:, p_idx] * a_bar[k]
        J_mat[:, k] += Q_mat[:, p_idx] * a_bar[j]

    eigs_Ls = np.linalg.eigvalsh(0.5 * (L_mat + L_mat.T))
    eigs_As = np.linalg.eigvalsh(0.5 * (J_mat + J_mat.T))
    lam_max_Ls = float(np.max(eigs_Ls))
    lam_max_As = float(np.max(eigs_As))

    mu_fom, f_fom_all, g_fom_all, _, f_fom, g_fom = compute_dmd(X_train, dt, min(r + 2, 12))
    a_tr_sim, ok_tr = run_ivp_checked(lambda t, a: quad_ode_rhs(t, a, W, idx_i, idx_j), t_train, A_smooth[:, 0], blowup_lim)
    mu_rom, f_rom_all, g_rom_all, _, f_rom, g_rom = compute_dmd(a_tr_sim if ok_tr else A_smooth, dt, r)

    j_eigs = np.linalg.eigvals(J_mat)
    j_freqs = np.abs(np.imag(j_eigs)) / (2.0 * np.pi)
    j_growths = np.real(j_eigs)

    st_fom = f_fom * st_scale
    st_rom = f_rom * st_scale
    st_err_pct = float(100.0 * abs(st_rom - st_fom) / (st_fom + 1e-15))
    b_freqs, B_mag = compute_bispectrum(A_smooth[0], dt)

    bundle = {
        "nx": nx, "ny": ny, "nt": nt, "n_train": n_train, "n_val": n_val,
        "dt": dt, "dx": dx, "dy": dy, "extent": extent, "D": D, "u_inf": u_inf,
        "Re": Re, "Ma": Ma, "st_scale": st_scale, "r": r,
        "pod_energy_target": POD_ENERGY_TARGET, "sg_win": win, "sg_order": SG_ORDER,
        "snr_cutoff": TRIAD_SNR_CUTOFF, "n_sobol": SOBOL_SAMPLES,
        "U_mean": U_mean, "V_mean": V_mean, "Up_train": Up_train, "Vp_train": Vp_train,
        "lam": lam, "svals": svals, "energy_frac": energy_frac, "cum_energy": cum_energy,
        "Phi": Phi, "ortho_mat": ortho_mat, "ortho_err": ortho_err,
        "A_train": A_train, "A_val": A_val, "t_train": t_train,
        "A_smooth": A_smooth, "dA_dt": dA_dt, "dA_fd": dA_fd,
        "pairs": pairs, "idx_i": idx_i, "idx_j": idx_j, "n_feat": n_feat,
        "alpha_grid": alpha_grid, "cv_errors": cv_errors, "alpha_best": alpha_best,
        "W": W, "W_boot": W_boot, "W_lin": W_lin, "mu_w": mu_w, "sd_w": sd_w,
        "active_mask": active_mask, "triad_snrs": triad_snrs, "kkt_res": kkt_res,
        "dA_pred": dA_pred, "r2_deriv": r2_deriv, "active_q": active_q,
        "total_q": total_q, "L_mat": L_mat,
        "t_val": t_val, "a_rom": a_rom, "a_lin": a_lin, "mu_a": mu_a, "sd_a": sd_a,
        "cov_2sigma": cov_2sigma, "mode_metrics": mode_metrics, "nrmse_rom": nrmse_rom,
        "nrmse_lin": nrmse_lin, "U_val": U_val, "V_val": V_val, "U_rom": U_rom,
        "V_rom": V_rom, "u_l2_err": u_l2_err, "v_l2_err": v_l2_err, "u_pod_floor": u_pod_floor,
        "tke_fom": tke_fom, "tke_rom": tke_rom, "tke_err": tke_err,
        "fom_val_sec": fom_val_sec, "t_offline": t_offline, "t_online": t_online, "speedup": speedup,
        "S1": S1, "ST": ST, "yA": yA,
        "t_lv": t_lv, "E_long": E_long, "conv_power": conv_power,
        "eigs_Ls": eigs_Ls, "eigs_As": eigs_As, "lam_max_Ls": lam_max_Ls, "lam_max_As": lam_max_As,
        "mu_fom": mu_fom, "f_fom_all": f_fom_all, "g_fom_all": g_fom_all, "g_fom": g_fom,
        "mu_rom": mu_rom, "f_rom_all": f_rom_all, "g_rom_all": g_rom_all, "g_rom": g_rom,
        "j_eigs": j_eigs, "j_freqs": j_freqs, "j_growths": j_growths,
        "st_fom": st_fom, "st_rom": st_rom, "st_err_pct": st_err_pct,
        "b_freqs": b_freqs, "B_mag": B_mag,
    }

    summary, n_png, n_csv = save_all_outputs(OUT_DIR, bundle)
    print(
        f"Finished: r={r} ({summary['pod_energy_pct']:.2f}% TKE), "
        f"KKT res={kkt_res:.1e}, NRMSE={nrmse_rom:.4f}, "
        f"U L2={u_l2_err*100:.2f}% (POD floor {u_pod_floor*100:.2f}%). "
        f"Wrote {n_png} figs and {n_csv} csvs to {OUT_DIR}/"
    )


if __name__ == "__main__":
    main()
