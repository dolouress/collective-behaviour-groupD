import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT_FIG = Path("figures_p3")
OUT_RES = Path("results_p3")

DATASETS = {
    "A":     "scenario_a_m3.npz",
    "C":     "scenario_c_m3.npz",
    "G":     "fuzzy_g_300.npz",
    "M1":    "sensitivity_m1.npz",
    "M2":    "sensitivity_m2.npz",
    "M3":    "sensitivity_m3.npz",
}


def front_share(d):
    # for each step, find sheep furthest forward along the flock mean heading
    pos = np.asarray(d["pos_s"], dtype=float)
    vel = np.asarray(d["vel_s"], dtype=float)
    sens = np.asarray(d["sensitivity"], dtype=float)

    if pos.ndim == 3:
        pos = pos[..., None]
        vel = vel[..., None]
        sens = sens[:, None]
    N, _, T, R = pos.shape

    meanvel = vel.mean(axis=0)
    meanvel = np.transpose(meanvel, (1, 2, 0))
    heading = meanvel / (np.linalg.norm(meanvel, axis=-1, keepdims=True) + 1e-12)

    proj = np.sum(pos * np.transpose(heading, (2, 0, 1))[None, :, :, :], axis=1)
    front_idx = np.argmax(proj, axis=0)

    per_sheep = np.zeros((N, R), dtype=int)
    for r in range(R):
        for t in range(T):
            per_sheep[front_idx[t, r], r] += 1

    groups = {}
    for r in range(R):
        for i in range(N):
            g = round(float(sens[i, r]), 2)
            if g not in groups:
                groups[g] = np.zeros(R, dtype=float)
            groups[g][r] += per_sheep[i, r] / T

    return groups, per_sheep


def directional_correlation(d, lags=(1, 5, 10)):
    # cosine similarity between front sheep heading and flock mean heading at future lags
    vel = np.asarray(d["vel_s"], dtype=float)
    pos = np.asarray(d["pos_s"], dtype=float)
    if vel.ndim == 3:
        vel = vel[..., None]
        pos = pos[..., None]
    N, _, T, R = vel.shape

    meanvel = vel.mean(axis=0)
    meanvel = np.transpose(meanvel, (1, 2, 0))
    heading = meanvel / (np.linalg.norm(meanvel, axis=-1, keepdims=True) + 1e-12)

    proj = np.sum(pos * np.transpose(heading, (2, 0, 1))[None, :, :, :], axis=1)
    front_idx = np.argmax(proj, axis=0)

    front_vel = np.zeros((T, R, 2))
    for r in range(R):
        for t in range(T):
            v = vel[front_idx[t, r], :, t, r]
            n = np.linalg.norm(v) + 1e-12
            front_vel[t, r] = v / n

    out = {}
    for k in lags:
        cos = np.sum(front_vel[:-k] * heading[k:], axis=-1)
        out[k] = np.nanmean(cos, axis=0)
    return out


def mode_change_lag(d):
    # lag until first sheep changes heading after dog switches mode
    vel = np.asarray(d["vel_s"], dtype=float)
    sens = np.asarray(d["sensitivity"], dtype=float)
    if vel.ndim == 3:
        vel = vel[..., None]
        sens = sens[:, None]
    N, _, T, R = vel.shape

    collect = np.asarray(d["collect_t"])
    drive = np.asarray(d["drive_t"])
    if collect.ndim == 1:
        collect = collect[:, None]
        drive = drive[:, None]

    mode = np.zeros((T, R), dtype=int)
    mode[np.isfinite(collect)] = 1
    mode[np.isfinite(drive)] = 2

    lags = []
    for r in range(R):
        m = mode[:, r]
        for t in range(1, T):
            if m[t] != m[t - 1] and m[t] != 0 and m[t - 1] != 0:
                prev_vel = vel[:, :, t - 1, r]
                prev_vel = prev_vel / (np.linalg.norm(prev_vel, axis=1, keepdims=True) + 1e-12)
                for k in range(1, min(20, T - t)):
                    cur_vel = vel[:, :, t + k, r]
                    cur_vel = cur_vel / (np.linalg.norm(cur_vel, axis=1, keepdims=True) + 1e-12)
                    cos = np.sum(prev_vel * cur_vel, axis=1)
                    changed = np.flatnonzero(cos < 0.5)
                    if len(changed) > 0:
                        lags.append((t, r, k, changed[0]))
                        break
    return lags


def main():
    OUT_FIG.mkdir(exist_ok=True)
    OUT_RES.mkdir(exist_ok=True)

    front_share_all = {}
    corr_all = {}
    mode_lag_all = {}

    for key, fname in DATASETS.items():
        path = Path(fname)
        if not path.exists():
            print(f"skip {key}: {fname}")
            continue
        with np.load(path) as d:
            fs, per_sheep = front_share(d)
            front_share_all[key] = (fs, per_sheep)
            corr_all[key] = directional_correlation(d)
            mode_lag_all[key] = mode_change_lag(d)
        print(f"loaded {key}")

    keys = [k for k in DATASETS if k in front_share_all]
    groups = sorted({g for k in keys for g in front_share_all[k][0]})

    # front share table
    with open(OUT_RES / "leadership_front_share.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "group", "mean_share", "std_share"])
        for k in keys:
            fs, _ = front_share_all[k]
            for g in groups:
                arr = fs.get(g, np.array([np.nan]))
                m = float(np.nanmean(arr))
                s = float(np.nanstd(arr))
                if np.isfinite(m):
                    w.writerow([k, f"{g:.2f}", f"{m:.4f}", f"{s:.4f}"])

    # front share plot
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(keys))
    width = 0.25
    for j, g in enumerate(groups):
        means = []
        for k in keys:
            arr = front_share_all[k][0].get(g, np.array([np.nan]))
            means.append(np.nanmean(arr))
        ax.bar(x + j * width, means, width, label=f"sens={g:.2f}")
    ax.set_xticks(x + width * (len(groups) - 1) / 2)
    ax.set_xticklabels(keys)
    ax.set_ylabel("mean front share")
    ax.set_title("Front share by sensitivity group")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "leadership_front_share.png", dpi=150)
    plt.close(fig)

    # directional correlation table
    lags = sorted(corr_all[keys[0]].keys())
    with open(OUT_RES / "leadership_correlation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset"] + [f"lag_{k}" for k in lags])
        for k in keys:
            row = [k] + [f"{np.nanmean(corr_all[k][lag]):.4f}" for lag in lags]
            w.writerow(row)

    # directional correlation plot
    fig, ax = plt.subplots(figsize=(9, 5))
    for k in keys:
        ys = [np.nanmean(corr_all[k][lag]) for lag in lags]
        ax.plot(lags, ys, marker="o", label=k)
    ax.set_xlabel("lag (steps)")
    ax.set_ylabel("mean cosine similarity")
    ax.set_title("Directional correlation of front sheep with flock")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "leadership_correlation.png", dpi=150)
    plt.close(fig)

    # mode-change lag table
    with open(OUT_RES / "leadership_mode_lag.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "n_switches", "mean_lag", "median_lag", "std_lag"])
        for k in keys:
            lags_list = [x[2] for x in mode_lag_all[k]]
            if not lags_list:
                continue
            arr = np.array(lags_list)
            w.writerow([k, len(arr), f"{arr.mean():.3f}", f"{np.median(arr):.3f}", f"{arr.std():.3f}"])

    # mode-change lag plot
    fig, ax = plt.subplots(figsize=(9, 5))
    data = []
    labels = []
    for k in keys:
        lags_list = [x[2] for x in mode_lag_all[k]]
        if lags_list:
            data.append(lags_list)
            labels.append(k)
    if data:
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_ylabel("lag (steps)")
        ax.set_title("Mode-change lag: steps until first sheep changes heading")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(OUT_FIG / "leadership_mode_lag.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()