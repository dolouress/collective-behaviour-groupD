import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

OUT_FIG = Path("figures_p3")
OUT_RES = Path("results_p3")

DATASETS = {
    "A":     "scenario_a_m3.npz",
    "B":     "scenario_b_m3.npz",
    "C":     "scenario_c_m3.npz",
    "H1":    "sensitivity_h1.npz",
    "H3":    "sensitivity_h3.npz",
    "M1":    "sensitivity_m1.npz",
    "M2":    "sensitivity_m2.npz",
    "M3":    "sensitivity_m3.npz",
    "D":     "fuzzy_d_300.npz",
    "E":     "fuzzy_e_300.npz",
    "F":     "fuzzy_f_300.npz",
    "G":     "fuzzy_g_300.npz",
    "F_bp1": "fuzzy_f_bp1_300.npz",
    "F_bp2": "fuzzy_f_bp2_300.npz",
    "G_s1":  "fuzzy_g_s1_300.npz",
    "G_s2":  "fuzzy_g_s2_300.npz",
}

RAD_REP_DOG = 12.0


def circular_mean_deg(angles_deg):
    rad = np.radians(angles_deg)
    return np.degrees(np.arctan2(np.nanmean(np.sin(rad)), np.nanmean(np.cos(rad))))


def signed_angle(a, b):
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross, dot))


def cohen_d(a, b):
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) +
                      (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    if pooled == 0:
        return np.nan
    return (np.mean(b) - np.mean(a)) / pooled


def run_level_metrics_regime(d, regime):
    pos = np.asarray(d["pos_s"], dtype=float)
    vel = np.asarray(d["vel_s"], dtype=float)
    dog = np.asarray(d["pos_d"], dtype=float)
    vdog = np.asarray(d["vel_d"], dtype=float)
    dist = np.asarray(d["dog_dist"], dtype=float)

    if pos.ndim == 3:
        pos = pos[..., None]
        vel = vel[..., None]
    if dog.ndim == 2:
        dog = dog[..., None]
        vdog = vdog[..., None]

    N, _, T, R = pos.shape

    if regime == "near":
        mask = np.any(dist <= RAD_REP_DOG, axis=0)
    else:
        mask = np.any(dist > RAD_REP_DOG, axis=0)

    norms = np.linalg.norm(vel, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        headings = vel / norms
    polar_t = np.linalg.norm(np.mean(headings, axis=0), axis=0)

    centred = pos - pos.mean(axis=0, keepdims=True)
    coh_t = np.linalg.norm(centred, axis=1).mean(axis=0)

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

    a = mean_heading[1:]
    b = vd[1:]
    bary_to_dog = dd[1:] - centre[1:]
    dog_to_bary = -bary_to_dog
    phi_bd_t = signed_angle(a, b)
    psi_bd_t = signed_angle(a, bary_to_dog)
    psi_db_t = signed_angle(b, dog_to_bary)

    def masked_median(arr_t, mask_t):
        out = np.full(R, np.nan)
        for r in range(R):
            m = mask_t[:, r]
            if np.any(m):
                vals = arr_t[m, r]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    out[r] = np.median(vals)
        return out

    def masked_circ(arr_t, mask_t):
        out = np.full(R, np.nan)
        for r in range(R):
            m = mask_t[:, r]
            if np.any(m):
                vals = arr_t[m, r]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    out[r] = circular_mean_deg(vals)
        return out

    mask_ang = mask[1:]

    return {
        "polarization": masked_median(polar_t, mask),
        "cohesion":     masked_median(coh_t, mask),
        "elongation":   masked_median(elong_t, mask),
        "dog_rear":     masked_median(dog_rear_t, mask),
        "dog_lateral":  masked_median(dog_lat_t, mask),
        "psi_BD":       masked_circ(psi_bd_t, mask_ang),
        "psi_DB":       masked_circ(psi_db_t, mask_ang),
        "phi_BD":       masked_circ(phi_bd_t, mask_ang),
    }


def main():
    OUT_FIG.mkdir(exist_ok=True)
    OUT_RES.mkdir(exist_ok=True)

    near_all, far_all = {}, {}
    for key, fname in DATASETS.items():
        path = Path(fname)
        if not path.exists():
            print(f"skip {key}: {fname}")
            continue
        with np.load(path) as d:
            near_all[key] = run_level_metrics_regime(d, "near")
            far_all[key] = run_level_metrics_regime(d, "far")
        print(f"loaded {key}")

    keys = [k for k in DATASETS if k in near_all]
    metrics = ["polarization", "cohesion", "elongation",
               "dog_rear", "dog_lateral", "psi_BD", "psi_DB", "phi_BD"]

    with open(OUT_RES / "near_far_medians.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "scenario"] + metrics)
        for regime, store in (("near", near_all), ("far", far_all)):
            for k in keys:
                row = [regime, k] + [f"{np.nanmedian(store[k][m]):.4f}" for m in metrics]
                w.writerow(row)

    with open(OUT_RES / "near_far_tests.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "pair", "metric", "p_raw", "cohen_d", "significant"])
        for regime, store in (("near", near_all), ("far", far_all)):
                # One figure per scenario, near vs far side by side
            for k in keys:
                fig, axes = plt.subplots(2, 4, figsize=(16, 7))
                for ax, m in zip(axes.ravel(), metrics):
                    data = []
                    labels = []
                    for regime, store in (("near", near_all), ("far", far_all)):
                        v = store[k][m]
                        v = v[np.isfinite(v)]
                        if v.size:
                            data.append(v)
                            labels.append(regime)
                    ax.boxplot(data, tick_labels=labels, showfliers=False)
                    ax.set_title(m, fontsize=9)
                    ax.grid(alpha=0.3, axis="y")
                fig.suptitle(f"Scenario {k}: near vs far", fontsize=12)
                fig.tight_layout()
                fig.savefig(OUT_FIG / f"near_far_{k}.png", dpi=150)
                plt.close(fig)

    for ax, m in zip(axes.ravel(), metrics):
        data = []
        labels = []
        for regime, store in (("near", near_all), ("far", far_all)):
            for k in keys:
                v = store[k][m]
                v = v[np.isfinite(v)]
                if v.size:
                    data.append(v)
                    labels.append(f"{regime}-{k}")
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_title(m, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
        ax.tick_params(labelsize=6, rotation=90)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "near_far_boxplots.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()