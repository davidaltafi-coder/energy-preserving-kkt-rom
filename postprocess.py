import os
import csv
import json
import numpy as np
from scipy.signal import welch

import matplotlib
matplotlib.use("Agg")  # headless backend so this runs fine without a display
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def write_csv(filepath, header, rows):
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def plot_2d_field(filepath, field, title, extent, cmap="viridis", vmin=None, vmax=None, draw_cyl=True):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    im = ax.imshow(field, cmap=cmap, origin="lower", extent=extent, aspect="equal", vmin=vmin, vmax=vmax)
    if draw_cyl:
        # cylinder centered at (0, 0) with diameter D = 1 -> radius 0.5
        ax.add_patch(Circle((0.0, 0.0), 0.5, facecolor="black", edgecolor="white", lw=0.9))
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("(x - xc) / D")
    ax.set_ylabel("(y - yc) / D")
    fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    fig.tight_layout()
    fig.savefig(filepath, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_table(filepath, title, headers, rows):
    col_lens = [max(len(str(headers[i])), *(len(str(r[i])) for r in rows)) + 2 for i in range(len(headers))]
    fig_w = max(7.5, min(14.5, 0.115 * sum(col_lens)))
    fig_h = max(2.4, 0.44 * (len(rows) + 2))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=[c / sum(col_lens) for c in col_lens],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.35)

    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor("navy")
            cell.set_text_props(color="white", fontweight="bold")
        elif ri % 2 == 0:
            cell.set_facecolor("whitesmoke")

    ax.set_title(title, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(filepath, dpi=170, bbox_inches="tight")
    plt.close(fig)


def calc_vorticity(U2d, V2d, dx, dy, u_inf):
    return np.gradient(V2d, dx, axis=1) / u_inf - np.gradient(U2d, dy, axis=0) / u_inf


def save_all_outputs(out_dir, res):
    os.makedirs(out_dir, exist_ok=True)
    p = lambda name: os.path.join(out_dir, name)

    nx, ny, nt = res["nx"], res["ny"], res["nt"]
    n_train, n_val = res["n_train"], res["n_val"]
    n_pts = nx * ny
    dt, dx, dy, extent = res["dt"], res["dx"], res["dy"], res["extent"]
    D, u_inf, Re, Ma, st_scale = res["D"], res["u_inf"], res["Re"], res["Ma"], res["st_scale"]
    r = res["r"]

    # --- Mean flow & fluctuations ---
    U_mean, V_mean = res["U_mean"], res["V_mean"]
    Up_train, Vp_train = res["Up_train"], res["Vp_train"]
    tke_field = 0.5 * np.mean(Up_train ** 2 + Vp_train ** 2, axis=2) / (u_inf ** 2)

    write_csv(
        p("dataset_info.csv"),
        ["parameter", "value"],
        [
            ["nx", nx], ["ny", ny], ["nt_total", nt], ["n_train", n_train], ["n_val", n_val],
            ["dt", dt], ["Re", Re], ["D", D], ["u_inlet", u_inf], ["Ma", Ma],
            ["mean_U_over_Uinf", f"{np.mean(U_mean)/u_inf:.6f}"],
            ["max_TKE_over_Uinf2", f"{np.max(tke_field):.6f}"],
        ],
    )
    plot_2d_field(p("01_mean_u.png"), U_mean.T / u_inf, "Mean Streamwise Velocity u_bar / U_inf", extent, "viridis")
    plot_2d_field(p("01_mean_v.png"), V_mean.T / u_inf, "Mean Transverse Velocity v_bar / U_inf", extent, "coolwarm")
    plot_2d_field(p("01_mean_speed.png"), np.hypot(U_mean, V_mean).T / u_inf, "Mean Speed |u_bar| / U_inf", extent, "plasma")
    plot_2d_field(p("01_fluct_u_t0.png"), Up_train[:, :, 0].T / u_inf, "Fluctuation u' / U_inf (t = 0)", extent, "RdBu_r")
    plot_2d_field(p("01_fluct_v_t0.png"), Vp_train[:, :, 0].T / u_inf, "Fluctuation v' / U_inf (t = 0)", extent, "RdBu_r")
    plot_2d_field(p("01_mean_tke.png"), tke_field.T, "Mean Turbulent Kinetic Energy (TKE / U_inf^2)", extent, "inferno")

    # --- POD modes & spectrum ---
    lam, svals = res["lam"], res["svals"]
    energy_frac, cum_energy = res["energy_frac"], res["cum_energy"]
    Phi, ortho_mat, ortho_err = res["Phi"], res["ortho_mat"], res["ortho_err"]
    A_train, A_val, t_train = res["A_train"], res["A_val"], res["t_train"]

    write_csv(
        p("pod_spectrum.csv"),
        ["mode", "singular_value", "eigenvalue", "energy_pct", "cum_energy_pct"],
        [[k + 1, f"{svals[k]:.6e}", f"{lam[k]:.6e}", f"{energy_frac[k]*100:.6f}", f"{cum_energy[k]*100:.6f}"]
         for k in range(len(lam))],
    )
    write_csv(
        p("pod_coeffs_train.csv"),
        ["t_step"] + [f"a{k+1}" for k in range(r)],
        [[f"{t_train[ti]:.2f}"] + [f"{A_train[k, ti]:.6e}" for k in range(r)] for ti in range(n_train)],
    )

    n_show = min(25, len(energy_frac))
    ks = np.arange(1, n_show + 1)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.semilogy(ks, energy_frac[:n_show] * 100.0, "o-", color="navy")
    ax.axvline(r, color="crimson", ls="--", label=f"r = {r}")
    ax.set_title("POD Modal Energy Decay", fontweight="bold")
    ax.set_xlabel("Mode Index")
    ax.set_ylabel("Energy Share (%)")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("02_pod_energy_decay.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(ks, cum_energy[:n_show] * 100.0, "s-", color="teal")
    ax.axhline(res["pod_energy_target"] * 100.0, color="gray", ls=":", label=f"{res['pod_energy_target']*100:.1f}% cutoff")
    ax.axvline(r, color="crimson", ls="--", label=f"r = {r} ({cum_energy[r-1]*100:.3f}%)")
    ax.set_title("Cumulative POD Energy", fontweight="bold")
    ax.set_xlabel("Mode Index")
    ax.set_ylabel("Cumulative Energy (%)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("02_pod_cum_energy.png"), dpi=170)
    plt.close(fig)

    for m in range(min(4, r)):
        vort_m = calc_vorticity(Phi[:n_pts, m].reshape(nx, ny).T, Phi[n_pts:, m].reshape(nx, ny).T, dx, dy, 1.0)
        clim = max(float(np.percentile(np.abs(vort_m), 99.0)), 1e-6)
        plot_2d_field(
            p(f"02_pod_mode{m+1}_vort.png"),
            vort_m,
            f"POD Mode {m+1} Vorticity ({energy_frac[m]*100:.2f}% Energy)",
            extent, "RdBu_r", -clim, clim,
        )

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(np.log10(ortho_mat + 1e-18), cmap="viridis")
    ax.set_title(f"Orthonormality log10|Phi^T Phi - I| (err={ortho_err:.1e})", fontweight="bold")
    ax.set_xlabel("Mode j")
    ax.set_ylabel("Mode i")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(p("02_pod_ortho_check.png"), dpi=170)
    plt.close(fig)

    # --- Savitzky-Golay smoothing & derivatives ---
    A_smooth, dA_dt, dA_fd = res["A_smooth"], res["dA_dt"], res["dA_fd"]
    write_csv(
        p("denoised_derivatives.csv"),
        ["t_step"] + [f"a{k+1}_raw" for k in range(r)] + [f"a{k+1}_sg" for k in range(r)] + [f"da{k+1}_dt" for k in range(r)],
        [[f"{t_train[ti]:.2f}"]
         + [f"{A_train[k, ti]:.6e}" for k in range(r)]
         + [f"{A_smooth[k, ti]:.6e}" for k in range(r)]
         + [f"{dA_dt[k, ti]:.6e}" for k in range(r)]
         for ti in range(n_train)],
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t_train, A_train[0], color="gray", lw=1.2, alpha=0.7, label="Raw a1(t)")
    ax.plot(t_train, A_smooth[0], color="navy", lw=1.5, label="Savitzky-Golay")
    ax.set_title("Mode 1: Raw vs Savitzky-Golay Smoothed", fontweight="bold")
    ax.set_xlabel("Time (LBM steps)")
    ax.set_ylabel("a1(t)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("03_sg_smooth_a1.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t_train, A_train[0] - A_smooth[0], color="crimson", lw=1.1)
    ax.set_title("Removed High-Freq Residual (a1 - a1_smooth)", fontweight="bold")
    ax.set_xlabel("Time (LBM steps)")
    ax.set_ylabel("Residual")
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(p("03_sg_residual_a1.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t_train, dA_fd[0], color="gray", lw=1.1, alpha=0.7, label="Finite Diff")
    ax.plot(t_train, dA_dt[0], color="teal", lw=1.5, label="Savitzky-Golay Deriv")
    ax.set_title("Time Derivative Check: da1/dt", fontweight="bold")
    ax.set_xlabel("Time (LBM steps)")
    ax.set_ylabel("da1/dt")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("03_deriv_check_a1.png"), dpi=170)
    plt.close(fig)

    # --- KKT regression, CV, and pruning ---
    pairs, n_feat = res["pairs"], res["n_feat"]
    alpha_grid, cv_errors, alpha_best = res["alpha_grid"], res["cv_errors"], res["alpha_best"]
    W, mu_w, sd_w, active_mask = res["W"], res["mu_w"], res["sd_w"], res["active_mask"]
    triad_snrs, kkt_res, dA_pred, r2_deriv = res["triad_snrs"], res["kkt_res"], res["dA_pred"], res["r2_deriv"]
    active_q, total_q, L_mat = res["active_q"], res["total_q"], res["L_mat"]

    feat_names = ["1"] + [f"a{i+1}" for i in range(r)] + [f"a{i+1}*a{j+1}" for i, j in pairs]
    write_csv(p("cv_alpha_path.csv"), ["alpha", "val_deriv_nrmse"], [[f"{a:.1e}", f"{e:.6f}"] for a, e in zip(alpha_grid, cv_errors)])
    write_csv(
        p("bootstrap_coeff_stats.csv"),
        ["mode", "feature", "weight", "boot_mean", "boot_std", "snr", "active"],
        [[m + 1, feat_names[fi], f"{W[fi, m]:.6e}", f"{mu_w[fi, m]:.6e}", f"{sd_w[fi, m]:.6e}",
          f"{abs(mu_w[fi, m])/sd_w[fi, m]:.3f}", int(active_mask[m * n_feat + fi])]
         for m in range(r) for fi in range(n_feat)],
    )
    write_csv(
        p("linear_operator_L.csv"),
        ["row_mode"] + [f"col_a{j+1}" for j in range(r)],
        [[i + 1] + [f"{L_mat[i, j]:.6e}" for j in range(r)] for i in range(r)],
    )

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.semilogx(alpha_grid, cv_errors, "o-", color="navy")
    ax.axvline(alpha_best, color="crimson", ls="--", label=f"alpha* = {alpha_best:.1e}")
    ax.set_title("Time-Blocked CV Regularization Path", fontweight="bold")
    ax.set_xlabel("Ridge Penalty alpha")
    ax.set_ylabel("Inner Val Derivative NRMSE")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("04_cv_path.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    lmax = max(float(np.max(np.abs(L_mat))), 1e-9)
    im = ax.imshow(L_mat, cmap="RdBu_r", vmin=-lmax, vmax=lmax)
    ax.set_title("Learned Linear Operator L", fontweight="bold")
    ax.set_xlabel("Column Mode j")
    ax.set_ylabel("Row Mode i")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(p("04_linear_L.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.hist(np.clip(triad_snrs, 0, 15), bins=20, color="teal", edgecolor="white")
    ax.axvline(res["snr_cutoff"], color="crimson", ls="--", label=f"Cutoff = {res['snr_cutoff']}")
    ax.set_title(f"Bootstrap Triad SNR (Active Q = {active_q}/{total_q})", fontweight="bold")
    ax.set_xlabel("Max Triad Group SNR (clipped at 15)")
    ax.set_ylabel("Count")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("04_triad_snr_hist.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    yt_flat, yp_flat = dA_dt.ravel(), dA_pred.ravel()
    lim = max(float(np.max(np.abs(yt_flat))), 1e-6)
    ax.scatter(yt_flat, yp_flat, s=10, alpha=0.45, color="navy")
    ax.plot([-lim, lim], [-lim, lim], "r--", label=f"R^2 = {r2_deriv:.4f}")
    ax.set_title("Derivative Regression Parity", fontweight="bold")
    ax.set_xlabel("True da/dt")
    ax.set_ylabel("Predicted da/dt")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("04_deriv_parity.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow((np.abs(W) > 1e-14).astype(float), cmap="Greys", aspect="auto")
    ax.set_title(f"Sparsity Pattern (KKT res={kkt_res:.1e})", fontweight="bold")
    ax.set_xlabel("Mode i")
    ax.set_ylabel("Feature Index")
    fig.tight_layout()
    fig.savefig(p("04_sparsity_pattern.png"), dpi=170)
    plt.close(fig)

    # --- Held-out validation ---
    t_val, a_rom, a_lin = res["t_val"], res["a_rom"], res["a_lin"]
    mu_a, sd_a, cov_2sigma = res["mu_a"], res["sd_a"], res["cov_2sigma"]
    mode_metrics, nrmse_rom, nrmse_lin = res["mode_metrics"], res["nrmse_rom"], res["nrmse_lin"]
    U_val, V_val, U_rom, V_rom = res["U_val"], res["V_val"], res["U_rom"], res["V_rom"]
    u_l2_err, v_l2_err, u_pod_floor = res["u_l2_err"], res["v_l2_err"], res["u_pod_floor"]
    tke_fom, tke_rom, tke_err = res["tke_fom"], res["tke_rom"], res["tke_err"]
    fom_val_sec, t_offline, t_online, speedup = res["fom_val_sec"], res["t_offline"], res["t_online"], res["speedup"]

    err_u_t = np.zeros(n_val)
    err_v_t = np.zeros(n_val)
    err_w_t = np.zeros(n_val)
    for k in range(n_val):
        err_u_t[k] = 100.0 * np.linalg.norm(U_val[:, :, k] - U_rom[:, :, k]) / (np.linalg.norm(U_val[:, :, k]) + 1e-12)
        err_v_t[k] = 100.0 * np.linalg.norm(V_val[:, :, k] - V_rom[:, :, k]) / (np.linalg.norm(V_val[:, :, k]) + 1e-12)
        wt = calc_vorticity(U_val[:, :, k].T, V_val[:, :, k].T, dx, dy, u_inf)
        wr = calc_vorticity(U_rom[:, :, k].T, V_rom[:, :, k].T, dx, dy, u_inf)
        err_w_t[k] = 100.0 * np.linalg.norm(wt - wr) / (np.linalg.norm(wt) + 1e-12)

    write_csv(
        p("val_mode_metrics.csv"),
        ["mode", "nrmse_rom", "rmse_rom", "r2_rom", "corr", "cov_2sigma_pct", "nrmse_lin"],
        [[m[0], f"{m[1]:.6f}", f"{m[2]:.6e}", f"{m[3]:.6f}", f"{m[4]:.6f}", f"{m[5]:.2f}", f"{m[6]:.6f}"] for m in mode_metrics],
    )
    write_csv(
        p("val_field_errors.csv"),
        ["t_step", "u_rel_l2_pct", "v_rel_l2_pct", "vort_rel_l2_pct"],
        [[f"{t_val[k]:.2f}", f"{err_u_t[k]:.4f}", f"{err_v_t[k]:.4f}", f"{err_w_t[k]:.4f}"] for k in range(n_val)],
    )
    write_csv(
        p("val_trajectories.csv"),
        ["t_step", "E_fom", "E_rom"] + [f"a{k+1}_{s}" for k in range(r) for s in ("fom", "rom", "mu", "std", "lin")],
        [[f"{t_val[ti]:.2f}", f"{tke_fom[ti]:.6e}", f"{tke_rom[ti]:.6e}"]
         + [f"{val:.6e}" for k in range(r) for val in (A_val[k, ti], a_rom[k, ti], mu_a[k, ti], sd_a[k, ti], a_lin[k, ti])]
         for ti in range(n_val)],
    )

    for k in range(r):
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.fill_between(t_val, mu_a[k] - 2 * sd_a[k], mu_a[k] + 2 * sd_a[k], color="teal", alpha=0.22, label="+/-2sigma UQ")
        ax.plot(t_val, A_val[k], "k-", lw=1.6, label="FOM")
        ax.plot(t_val, a_rom[k], "r--", lw=1.4, label="KKT-ROM")
        if np.all(np.isfinite(a_lin[k])):
            ax.plot(t_val, a_lin[k], "b:", lw=1.1, alpha=0.75, label="Linear")
        ax.set_title(f"Held-Out Forecast: Mode {k+1} (NRMSE={mode_metrics[k][1]:.4f}, R^2={mode_metrics[k][3]:.4f})", fontweight="bold")
        ax.set_xlabel("Held-Out Time (LBM steps)")
        ax.set_ylabel(f"a{k+1}(t)")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(p(f"05_val_mode_{k+1}.png"), dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t_val, tke_fom, "k-", lw=1.6, label="FOM TKE")
    ax.plot(t_val, tke_rom, "r--", lw=1.5, label="ROM TKE")
    ax.set_title(f"Held-Out Modal TKE Tracking (Rel Err={tke_err*100:.3f}%)", fontweight="bold")
    ax.set_xlabel("Held-Out Time (LBM steps)")
    ax.set_ylabel("E(t) = 0.5 ||a(t)||^2")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("05_val_tke.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xm = np.arange(1, r + 1)
    ax.bar(xm - 0.18, [m[1] for m in mode_metrics], 0.35, color="crimson", label="KKT Quad ROM")
    ax.bar(xm + 0.18, [min(m[6], 5.0) if np.isfinite(m[6]) else 0.0 for m in mode_metrics], 0.35, color="navy", alpha=0.8, label="Linear Baseline")
    ax.set_title("Per-Mode Held-Out NRMSE (Quad vs Linear)", fontweight="bold")
    ax.set_xlabel("POD Mode Index")
    ax.set_ylabel("NRMSE")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("05_val_mode_nrmse.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t_val, err_u_t, color="navy", lw=1.5, label="U Rel L2 (%)")
    ax.plot(t_val, err_v_t, color="teal", lw=1.4, ls="--", label="V Rel L2 (%)")
    ax.plot(t_val, err_w_t, color="crimson", lw=1.3, ls=":", label="Vorticity Rel L2 (%)")
    ax.set_title("Time-Resolved Held-Out Field Error", fontweight="bold")
    ax.set_xlabel("Held-Out Time (LBM steps)")
    ax.set_ylabel("Relative L2 Error (%)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("05_val_field_err_time.png"), dpi=170)
    plt.close(fig)

    mid = n_val // 2
    spd_fom = np.hypot(U_val[:, :, mid], V_val[:, :, mid]).T / u_inf
    spd_rom = np.hypot(U_rom[:, :, mid], V_rom[:, :, mid]).T / u_inf
    vort_fom = calc_vorticity(U_val[:, :, mid].T, V_val[:, :, mid].T, dx, dy, u_inf)
    vort_rom = calc_vorticity(U_rom[:, :, mid].T, V_rom[:, :, mid].T, dx, dy, u_inf)
    smax = max(float(np.percentile(spd_fom, 99.5)), 1.4)
    vlim = max(float(np.percentile(np.abs(vort_fom), 99.0)), 2.5)

    plot_2d_field(p("05_fom_speed_mid.png"), spd_fom, "FOM Speed |u| / U_inf (Val Midpoint)", extent, "plasma", 0.0, smax)
    plot_2d_field(p("05_rom_speed_mid.png"), spd_rom, "ROM Speed |u| / U_inf (Val Midpoint)", extent, "plasma", 0.0, smax)
    plot_2d_field(p("05_speed_err_mid.png"), np.abs(spd_fom - spd_rom), f"Abs Speed Error (U L2={u_l2_err*100:.2f}%)", extent, "inferno", 0.0)
    plot_2d_field(p("05_fom_vort_mid.png"), vort_fom, "FOM Vorticity omega*D / U_inf (Val Midpoint)", extent, "RdBu_r", -vlim, vlim)
    plot_2d_field(p("05_rom_vort_mid.png"), vort_rom, "ROM Vorticity omega*D / U_inf (Val Midpoint)", extent, "RdBu_r", -vlim, vlim)
    plot_2d_field(p("05_vort_err_mid.png"), np.abs(vort_fom - vort_rom), "Abs Vorticity Error |omega_FOM - omega_ROM|", extent, "inferno", 0.0)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = ["FOM Val Horizon", "ROM Offline Fit", "ROM Online RK45"]
    vals = [max(fom_val_sec, 1e-6) if np.isfinite(fom_val_sec) else 1.0, max(t_offline, 1e-6), max(t_online, 1e-6)]
    bars = ax.bar(labels, vals, color=["navy", "slateblue", "teal"])
    ax.set_yscale("log")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.4f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title(f"Wall-Clock Cost (Speedup = {speedup:,.1f}x)", fontweight="bold")
    ax.set_ylabel("Time (s, log scale)")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(p("05_speedup.png"), dpi=170)
    plt.close(fig)

    plot_table(
        p("05_val_metrics_table.png"),
        "Per-Mode Held-Out Validation Metrics",
        ["Mode", "NRMSE (ROM)", "RMSE", "R^2", "Corr", "+/-2sig Cov %", "NRMSE (Lin)"],
        [[m[0], f"{m[1]:.4f}", f"{m[2]:.3e}", f"{m[3]:.4f}", f"{m[4]:.4f}", f"{m[5]:.1f}%", f"{m[6]:.4f}"] for m in mode_metrics],
    )

    # --- Sobol sensitivity ---
    S1, ST, yA = res["S1"], res["ST"], res["yA"]
    pnames = [f"a{i+1}(0)" for i in range(r)]
    write_csv(
        p("sobol_indices.csv"),
        ["parameter", "S_first", "S_total", "interaction"],
        [[pnames[i], f"{S1[i]:.6f}", f"{ST[i]:.6f}", f"{ST[i]-S1[i]:.6f}"] for i in range(r)],
    )

    xg = np.arange(r)
    for fname, arr, col, ttl in [
        ("06_sobol_first.png", S1, "navy", "First-Order Sobol Indices S_j (Mean Wake TKE)"),
        ("06_sobol_total.png", ST, "teal", "Total-Effect Sobol Indices S_Tj (Mean Wake TKE)"),
        ("06_sobol_interact.png", ST - S1, "darkorange", "Interaction Share (S_Tj - S_j)"),
    ]:
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        ax.bar(xg, arr, color=col)
        ax.set_xticks(xg)
        ax.set_xticklabels(pnames, fontsize=8.5)
        ax.set_title(ttl, fontweight="bold")
        ax.set_ylabel("Sobol Index")
        ax.grid(True, ls=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(p(fname), dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.hist(yA[np.isfinite(yA)], bins=20, color="steelblue", edgecolor="white")
    ax.set_title("LHS Mean Wake TKE Distribution", fontweight="bold")
    ax.set_xlabel("Mean Modal TKE")
    ax.set_ylabel("Count")
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(p("06_sobol_qoi_hist.png"), dpi=170)
    plt.close(fig)

    plot_table(
        p("06_sobol_table.png"),
        "Global Sensitivity Analysis (Sobol Indices)",
        ["Parameter", "First-Order S_j", "Total-Effect S_Tj", "Interaction (S_Tj - S_j)"],
        [[pnames[i], f"{S1[i]:.4f}", f"{ST[i]:.4f}", f"{ST[i]-S1[i]:.4f}"] for i in range(r)],
    )

    # --- Stability, DMD, and spectral checks ---
    t_lv, E_long, conv_power = res["t_lv"], res["E_long"], res["conv_power"]
    eigs_Ls, eigs_As, lam_max_Ls, lam_max_As = res["eigs_Ls"], res["eigs_As"], res["lam_max_Ls"], res["lam_max_As"]
    mu_fom, f_fom_all, g_fom_all, g_fom = res["mu_fom"], res["f_fom_all"], res["g_fom_all"], res["g_fom"]
    mu_rom, f_rom_all, g_rom_all, g_rom = res["mu_rom"], res["f_rom_all"], res["g_rom_all"], res["g_rom"]
    j_eigs, j_freqs, j_growths = res["j_eigs"], res["j_freqs"], res["j_growths"]
    st_fom, st_rom, st_err_pct = res["st_fom"], res["st_rom"], res["st_err_pct"]
    b_freqs, B_mag = res["b_freqs"], res["B_mag"]

    eig_rows = (
        [["FOM_DMD", k + 1, f"{f_fom_all[k]:.6e}", f"{f_fom_all[k]*st_scale:.4f}", f"{g_fom_all[k]:+.6e}", f"{np.real(mu_fom[k]):.5f}", f"{np.imag(mu_fom[k]):.5f}"] for k in range(len(mu_fom))]
        + [["ROM_DMD", k + 1, f"{f_rom_all[k]:.6e}", f"{f_rom_all[k]*st_scale:.4f}", f"{g_rom_all[k]:+.6e}", f"{np.real(mu_rom[k]):.5f}", f"{np.imag(mu_rom[k]):.5f}"] for k in range(len(mu_rom))]
        + [["ROM_Jacobian", k + 1, f"{j_freqs[k]:.6e}", f"{j_freqs[k]*st_scale:.4f}", f"{j_growths[k]:+.6e}", "", ""] for k in range(len(j_eigs))]
    )
    write_csv(p("dmd_jacobian_eigs.csv"), ["source", "idx", "freq", "St", "growth_sigma", "Re_mu", "Im_mu"], eig_rows)
    write_csv(
        p("long_horizon_energy.csv"),
        ["t_step", "E_long", "aT_Q_a"],
        [[f"{t_lv[k]:.2f}", f"{E_long[k]:.6e}", f"{conv_power[k]:.6e}"] for k in range(len(t_lv))],
    )

    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot(A_val[0], A_val[1], "k-", lw=1.6, label="FOM")
    ax.plot(a_rom[0], a_rom[1], "r--", lw=1.4, label="KKT-ROM")
    ax.set_title("Limit-Cycle Phase Portrait (a1 vs a2)", fontweight="bold")
    ax.set_xlabel("a1")
    ax.set_ylabel("a2")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("07_phase_a1_a2.png"), dpi=170)
    plt.close(fig)

    if r >= 3:
        fig, ax = plt.subplots(figsize=(5.8, 5.2))
        ax.plot(A_val[0], A_val[2], "k-", lw=1.6, label="FOM")
        ax.plot(a_rom[0], a_rom[2], "r--", lw=1.4, label="KKT-ROM")
        ax.set_title("Harmonic Phase Portrait (a1 vs a3)", fontweight="bold")
        ax.set_xlabel("a1")
        ax.set_ylabel("a3")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(p("07_phase_a1_a3.png"), dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t_lv, E_long, color="teal", lw=1.4)
    ax.set_title(f"Long-Horizon Energy Boundedness (T = {t_lv[-1]:.0f})", fontweight="bold")
    ax.set_xlabel("Time (LBM steps)")
    ax.set_ylabel("E(t) = 0.5 ||a(t)||^2")
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(p("07_long_energy.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t_lv, np.abs(conv_power), color="darkorange", lw=1.1)
    ax.set_title(f"Convective Energy Neutrality |a^T Q(a,a)| (max={np.max(np.abs(conv_power)):.1e})", fontweight="bold")
    ax.set_xlabel("Time (LBM steps)")
    ax.set_ylabel("|a^T Q(a,a)|")
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(p("07_conv_neutrality.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), "k--", alpha=0.5, label="|mu| = 1")
    ax.scatter(np.real(mu_fom), np.imag(mu_fom), c="black", s=50, label="FOM DMD")
    ax.scatter(np.real(mu_rom), np.imag(mu_rom), c="crimson", marker="x", s=60, lw=1.8, label="ROM DMD")
    ax.set_aspect("equal", "box")
    ax.set_title("Discrete DMD Eigenvalues", fontweight="bold")
    ax.set_xlabel("Re(mu)")
    ax.set_ylabel("Im(mu)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("07_dmd_unit_circle.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.scatter(f_fom_all * st_scale, g_fom_all, c="black", s=55, label="FOM Exact DMD")
    ax.scatter(f_rom_all * st_scale, g_rom_all, c="crimson", marker="x", s=65, lw=1.8, label="ROM Exact DMD")
    ax.scatter(j_freqs * st_scale, j_growths, c="royalblue", marker="^", s=50, label="ROM Jacobian")
    ax.axhline(0.0, color="gray", ls="--")
    ax.set_title(f"Growth Rate vs Strouhal Number (St err={st_err_pct:.2f}%)", fontweight="bold")
    ax.set_xlabel("Strouhal Number St")
    ax.set_ylabel("Growth Rate sigma")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("07_growth_vs_st.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ie = np.arange(1, r + 1)
    ax.bar(ie - 0.18, eigs_Ls, 0.35, color="navy", label="eig(L_sym)")
    ax.bar(ie + 0.18, eigs_As, 0.35, color="teal", label="eig(A_sym)")
    ax.axhline(0.0, color="crimson", ls="--")
    ax.set_title("Schlegel-Noack Trapping-Region Spectrum", fontweight="bold")
    ax.set_xlabel("Eigenvalue Index")
    ax.set_ylabel("Eigenvalue")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("07_trapping_eigs.png"), dpi=170)
    plt.close(fig)

    nper = min(n_val, 64)
    fw, psd_fom = welch(A_val[0], fs=1.0 / dt, nperseg=nper)
    _, psd_rom = welch(np.nan_to_num(a_rom[0]), fs=1.0 / dt, nperseg=nper)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.semilogy(fw * st_scale, np.maximum(psd_fom, 1e-14), "k-", lw=1.6, label="FOM PSD (a1)")
    ax.semilogy(fw * st_scale, np.maximum(psd_rom, 1e-14), "r--", lw=1.5, label="ROM PSD (a1)")
    ax.set_title("Welch PSD (Mode 1)", fontweight="bold")
    ax.set_xlabel("Strouhal Number St")
    ax.set_ylabel("PSD")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p("07_welch_psd_a1.png"), dpi=170)
    plt.close(fig)

    fst = b_freqs * st_scale
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(B_mag, origin="lower", extent=[fst[0], fst[-1], fst[0], fst[-1]], aspect="auto", cmap="magma")
    ax.set_title("Third-Order Bispectrum |B(St1, St2)|", fontweight="bold")
    ax.set_xlabel("St_1")
    ax.set_ylabel("St_2")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(p("07_bispectrum.png"), dpi=170)
    plt.close(fig)

    summary_rows = [
        ["Data & Split", f"{nx}x{ny} grid | {n_train} train / {n_val} val (Re={Re:.0f})"],
        ["Snapshot POD", f"r={r} modes | {cum_energy[r-1]*100:.3f}% TKE | ortho err={ortho_err:.1e}"],
        ["Savitzky-Golay", f"W={res['sg_win']}, poly={res['sg_order']}"],
        ["KKT Quad ROM", f"alpha*={alpha_best:.1e} | Active Q={active_q}/{total_q} | KKT={kkt_res:.1e} | R^2={r2_deriv:.4f}"],
        ["Held-Out Val", f"NRMSE={nrmse_rom:.4f} (Lin={nrmse_lin:.4f}) | U L2={u_l2_err*100:.2f}% (Floor={u_pod_floor*100:.2f}%) | Cov={cov_2sigma:.1f}%"],
        ["Runtime", f"Online={t_online*1000:.2f}ms | Offline={t_offline:.2f}s | Speedup={speedup:,.1f}x"],
        ["Sobol GSA", f"Top driver={pnames[int(np.argmax(ST))]} (S_T={np.max(ST):.3f}, N={res['n_sobol']})"],
        ["Stability & DMD", f"max |a^T Q|={np.max(np.abs(conv_power)):.1e} | St={st_rom:.4f} (err {st_err_pct:.2f}%) | lam_max(A_s)={lam_max_As:+.2e}"],
    ]
    plot_table(p("07_summary_table.png"), "Cylinder Wake KKT-ROM Summary", ["Step", "Key Result"], summary_rows)

    summary = {
        "Re": Re, "r": r, "pod_energy_pct": float(cum_energy[r - 1] * 100.0), "ortho_err": ortho_err,
        "alpha": alpha_best, "active_q": active_q, "total_q": total_q, "kkt_residual": kkt_res,
        "r2_deriv": r2_deriv, "max_abs_convective_power": float(np.max(np.abs(conv_power))),
        "nrmse_rom": nrmse_rom, "nrmse_lin": nrmse_lin,
        "u_rel_l2_pct": u_l2_err * 100.0, "u_pod_floor_pct": u_pod_floor * 100.0, "v_rel_l2_pct": v_l2_err * 100.0,
        "tke_rel_err_pct": tke_err * 100.0, "coverage_2sigma_pct": cov_2sigma,
        "st_fom": st_fom, "st_rom": st_rom, "st_err_pct": st_err_pct,
        "sigma_fom": g_fom, "sigma_rom": g_rom, "lam_max_Ls": lam_max_Ls, "lam_max_As": lam_max_As,
        "sobol_S1": S1.tolist(), "sobol_ST": ST.tolist(),
        "offline_sec": t_offline, "online_ms": t_online * 1000.0, "speedup": speedup,
    }
    with open(p("summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        p("rom_operators.npz"),
        Phi=Phi.astype(np.float32),
        U_mean=U_mean.astype(np.float32),
        V_mean=V_mean.astype(np.float32),
        W=W,
        W_boot=res["W_boot"],
        W_lin=res["W_lin"],
        pair_i=res["idx_i"],
        pair_j=res["idx_j"],
    )

    n_png = len([f for f in os.listdir(out_dir) if f.endswith(".png")])
    n_csv = len([f for f in os.listdir(out_dir) if f.endswith(".csv")])
    return summary, n_png, n_csv
