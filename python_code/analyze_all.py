import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

DATASETS = {
    "A":     ("scenario_a_m3.npz",       "baseline"),
    "B":     ("scenario_b_m3.npz",       "homogeneous fuzzy (1 input)"),
    "C":     ("scenario_c_m3.npz",       "heterogeneous fuzzy (1 input)"),
    "H1":    ("sensitivity_h1.npz",      "all 0.5"),
    "H3":    ("sensitivity_h3.npz",      "all 1.5"),
    "M1":    ("sensitivity_m1.npz",      "mixed 0.5/1.0/1.5"),
    "M2":    ("sensitivity_m2.npz",      "extreme 0.2/1.8"),
    "M3":    ("sensitivity_m3.npz",      "one special sheep"),
    "D":     ("fuzzy_d_300.npz",         "dog + centre"),
    "E":     ("fuzzy_e_300.npz",         "dog + neighbours"),
    "F":     ("fuzzy_f_300.npz",         "all three inputs"),
    "G":     ("fuzzy_g_300.npz",         "all three + hetero"),
    "F_bp1": ("fuzzy_f_bp1_300.npz",     "F, 20/50/80 breakpoints"),
    "F_bp2": ("fuzzy_f_bp2_300.npz",     "F, 5/50/95 breakpoints"),
    "G_s1":  ("fuzzy_g_s1_300.npz",      "G, sensitivity 0.7/1.4"),
    "G_s2":  ("fuzzy_g_s2_300.npz",      "G, sensitivity 0.9/1.1"),
}

OUT_FIG = Path("figures_p3")
OUT_RES = Path("results_p3")


def circular_mean_deg(angles_deg):
    # circular mean, handles wrap-around at +-180
    rad = np.radians(angles_deg)
    return np.degrees(np.arctan2(np.nanmean(np.sin(rad)), np.nanmean(np.cos(rad))))


def run_level_metrics(d):
    # returns one value per run for each metric
    pos = np.asarray(d["pos_s"], dtype=float)
    vel = np.asarray(d["vel_s"], dtype=float)
    dog = np.asarray(d["pos_d"], dtype=float)
    vdog = np.asarray(d["vel_d"], dtype=float)

    if pos.ndim == 3:
        pos = pos[..., None]; vel = vel[..., None]
    if dog.ndim == 2:
        dog = dog[..., None]; vdog = vdog[..., None]

    N, _, T, R = pos.shape

    # polarization
    norms = np.linalg.norm(vel, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        headings = vel / norms
    polar_t = np.linalg.norm(np.mean(headings, axis=0), axis=0)

    # cohesion
    centred = pos - pos.mean(axis=0, keepdims=True)
    coh_t = np.linalg.norm(centred, axis=1).mean(axis=0)

    # elongation
    meanvel = vel.mean(axis=0)
    theta = np.arctan2(meanvel[1], meanvel[0])
    x = centred[:, 0]
    y = centred[:, 1]
    xp = -np.sin(theta)[None] * x + np.cos(theta)[None] * y
    yp = -np.cos(theta)[None] * x - np.sin(theta)[None] * y
    rx = np.max(xp, axis=0) - np.min(xp, axis=0)
    ry = np.max(yp, axis=0) - np.min(yp, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        elong_t = ry / rx

    # dog metrics
    s = np.transpose(pos, (2, 3, 0, 1))
    vs = np.transpose(vel, (2, 3, 0, 1))
    dd = np.transpose(dog, (0, 2, 1))
    vd = np.transpose(vdog, (0, 2, 1))
    centre = s.mean(axis=2)
    mean_heading = vs.mean(axis=2)
    th = np.arctan2(mean_heading[..., 1], mean_heading[..., 0])

    dx = dd[..., 0] - centre[..., 0]
    dy = dd[..., 1] - centre[..., 1]
    dog_lat_t = np.sin(th) * dx - np.cos(th) * dy
    dog_lon_t = np.cos(th) * dx + np.sin(th) * dy
    sx = s[..., 0] - centre[..., 0, None]
    sy = s[..., 1] - centre[..., 1, None]
    sheep_lon = np.cos(th)[..., None] * sx + np.sin(th)[..., None] * sy
    rear = sheep_lon.min(axis=2)
    dog_rear_t = rear - dog_lon_t

    def signed_angle(a, b):
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        dot = np.sum(a * b, axis=-1)
        return np.degrees(np.arctan2(cross, dot))

    a = mean_heading[1:]
    b = vd[1:]
    bary_to_dog = dd[1:] - centre[1:]
    dog_to_bary = -bary_to_dog
    phi_bd_t = signed_angle(a, b)
    psi_bd_t = signed_angle(a, bary_to_dog)
    psi_db_t = signed_angle(b, dog_to_bary)

    # aggregate per run
    out = {
        "polarization": np.nanmedian(polar_t, axis=0),
        "cohesion":     np.nanmedian(coh_t, axis=0),
        "elongation":   np.nanmedian(elong_t, axis=0),
        "dog_rear":     np.nanmedian(dog_rear_t, axis=0),
        "dog_lateral":  np.nanmedian(dog_lat_t, axis=0),
        "psi_BD":       np.array([circular_mean_deg(psi_bd_t[:, r]) for r in range(R)]),
        "psi_DB":       np.array([circular_mean_deg(psi_db_t[:, r]) for r in range(R)]),
        "phi_BD":       np.array([circular_mean_deg(phi_bd_t[:, r]) for r in range(R)]),
    }
    return out


def cohen_d(a, b):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt(((len(a)-1)*np.var(a, ddof=1) + (len(b)-1)*np.var(b, ddof=1)) / (len(a)+len(b)-2))
    if pooled == 0:
        return np.nan
    return (np.mean(b) - np.mean(a)) / pooled


def compare_pair(a, b):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    d = cohen_d(a, b)
    return p, d


def bonferroni(pvals, alpha=0.05):
    # Holm-Bonferroni corrected p-values
    pvals = np.asarray(pvals, dtype=float)
    n = np.sum(np.isfinite(pvals))
    if n == 0:
        return pvals
    order = np.argsort(np.where(np.isfinite(pvals), pvals, np.inf))
    corrected = np.full_like(pvals, np.nan, dtype=float)
    running = 0.0
    for i, idx in enumerate(order[:n]):
        val = pvals[idx] * (n - i)
        running = max(running, val)
        corrected[idx] = min(1.0, running)
    return corrected


def main():
    OUT_FIG.mkdir(exist_ok=True)
    OUT_RES.mkdir(exist_ok=True)

    print("Loading datasets...")
    run_metrics = {}
    for key, (fname, desc) in DATASETS.items():
        path = Path(fname)
        if not path.exists():
            print(f"  SKIP {key}: {fname} not found")
            continue
        with np.load(path) as d:
            run_metrics[key] = run_level_metrics(d)
        print(f"  {key:5s} ({desc}) loaded")

    keys = [k for k in DATASETS if k in run_metrics]
    metrics = ["polarization", "cohesion", "elongation",
               "dog_rear", "dog_lateral", "psi_BD", "psi_DB", "phi_BD"]

    # medians table
    print("\n=== Medians per scenario ===")
    with open(OUT_RES / "medians.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario"] + metrics)
        print(f"{'scenario':8s}" + "".join(f"{m:>14s}" for m in metrics))
        for k in keys:
            row = [k]
            line = f"{k:8s}"
            for m in metrics:
                med = float(np.nanmedian(run_metrics[k][m]))
                row.append(f"{med:.4f}")
                line += f"{med:14.4f}"
            w.writerow(row)
            print(line)

    # pairwise tests
    pairs = []
    for k in keys:
        if k != "A":
            pairs.append(("A", k))
    pairs += [
        ("F", "F_bp1"), ("F", "F_bp2"),
        ("G", "G_s1"),  ("G", "G_s2"),
        ("F", "G"),
        ("B", "F"),
    ]
    pairs = [(a, b) for a, b in pairs if a in run_metrics and b in run_metrics]

    print("\n=== Pairwise Mann-Whitney U tests (Holm-Bonferroni corrected) ===")
    with open(OUT_RES / "pairwise_tests.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "metric", "p_raw", "p_holm", "cohen_d", "significant"])
        for a, b in pairs:
            pvals = []
            ds = []
            for m in metrics:
                p, d = compare_pair(run_metrics[a][m], run_metrics[b][m])
                pvals.append(p)
                ds.append(d)
            corr = bonferroni(pvals)
            for m, p, pc, d in zip(metrics, pvals, corr, ds):
                sig = "yes" if (np.isfinite(pc) and pc < 0.05) else "no"
                w.writerow([f"{a}_vs_{b}", m,
                            f"{p:.3e}" if np.isfinite(p) else "",
                            f"{pc:.3e}" if np.isfinite(pc) else "",
                            f"{d:.3f}" if np.isfinite(d) else "",
                            sig])
            n_sig = sum(1 for pc in corr if np.isfinite(pc) and pc < 0.05)
            print(f"  {a:5s} vs {b:5s}: {n_sig}/{len(metrics)} metrics significant")

    # boxplots
    print("\nCreating boxplots...")
    for m in metrics:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        data = [run_metrics[k][m][np.isfinite(run_metrics[k][m])] for k in keys]
        ax.boxplot(data, labels=keys, showfliers=False)
        ax.set_title(f"{m} — run-level values (median over time per run)")
        ax.set_ylabel(m)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(OUT_FIG / f"boxplot_{m}.png", dpi=150)
        plt.close(fig)

    # robustness plots
    print("Creating robustness plots...")
    rob_sets = [
        ("breakpoints", ["F", "F_bp1", "F_bp2"]),
        ("sensitivity", ["G", "G_s1", "G_s2"]),
    ]
    for name, subset in rob_sets:
        subset = [s for s in subset if s in run_metrics]
        if not subset:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        for ax, m in zip(axes.ravel(), metrics):
            data = [run_metrics[k][m][np.isfinite(run_metrics[k][m])] for k in subset]
            ax.boxplot(data, labels=subset, showfliers=False)
            ax.set_title(m, fontsize=9)
            ax.grid(alpha=0.3, axis="y")
            ax.tick_params(labelsize=7)
        fig.suptitle(f"Robustness — {name}", fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT_FIG / f"robustness_{name}.png", dpi=150)
        plt.close(fig)

    print(f"\nDone. Figures in {OUT_FIG}/, tables in {OUT_RES}/")


if __name__ == "__main__":
    main()