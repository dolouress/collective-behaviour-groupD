import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT_FIG = Path("figures_p3")
OUT_RES = Path("results_p3")

DATASETS = {
    "A":  "scenario_a_m3.npz",
    "C":  "scenario_c_m3.npz",
    "G":  "fuzzy_g_300.npz",
    "M1": "sensitivity_m1.npz",
    "M2": "sensitivity_m2.npz",
    "M3": "sensitivity_m3.npz",
}

MAX_LAG = 20
TURN_COS = 0.5   # cos(60 deg)


def group_of(sens_row):
    # map sensitivity values to rounded group labels
    return [round(float(s), 2) for s in sens_row]


def directional_corr_by_group(d, lags=(1, 5, 10)):
    # for each step, take the front sheep, compare its heading to the
    # mean heading of the OTHER sheep (excluding the front one) at future lags
    vel = np.asarray(d["vel_s"], dtype=float)
    pos = np.asarray(d["pos_s"], dtype=float)
    sens = np.asarray(d["sensitivity"], dtype=float)
    if vel.ndim == 3:
        vel = vel[..., None]
        pos = pos[..., None]
        sens = sens[:, None]
    N, _, T, R = vel.shape

    norms = np.linalg.norm(vel, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = vel / norms

    # mean heading of all sheep
    meanvel = unit.mean(axis=0)
    meanvel = np.transpose(meanvel, (1, 2, 0))   # (T, R, 2)
    mh = meanvel / (np.linalg.norm(meanvel, axis=-1, keepdims=True) + 1e-12)

    # front sheep: max projection on mean heading
    proj = np.sum(pos * np.transpose(mh, (2, 0, 1))[None, :, :, :], axis=1)
    front_idx = np.argmax(proj, axis=0)          # (T, R)

    out = {lag: {} for lag in lags}
    for r in range(R):
        g = group_of(sens[:, r])
        for t in range(T):
            fi = front_idx[t, r]
            grp = g[fi]
            for lag in lags:
                t2 = t + lag
                if t2 >= T:
                    continue
                # front sheep heading now
                vf = unit[fi, :, t, r]
                # mean heading of other sheep at t+lag (excluding front sheep at t? no, excluding index fi)
                others = np.delete(unit[:, :, t2, r], fi, axis=0)
                m_other = others.mean(axis=0)
                n = np.linalg.norm(m_other)
                if n < 1e-12:
                    continue
                m_other = m_other / n
                cos = float(np.dot(vf, m_other))
                out[lag].setdefault(grp, []).append(cos)
    return out


def mode_lag_by_group(d):
    # when dog switches mode, find the first sheep that turns > 60 deg
    # and record its sensitivity group and the lag
    vel = np.asarray(d["vel_s"], dtype=float)
    sens = np.asarray(d["sensitivity"], dtype=float)
    if vel.ndim == 3:
        vel = vel[..., None]
        sens = sens[:, None]
    N, _, T, R = vel.shape

    norms = np.linalg.norm(vel, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = vel / norms

    collect = np.asarray(d["collect_t"])
    drive = np.asarray(d["drive_t"])
    if collect.ndim == 1:
        collect = collect[:, None]
        drive = drive[:, None]

    mode = np.zeros((T, R), dtype=int)
    mode[np.isfinite(collect)] = 1
    mode[np.isfinite(drive)] = 2

    records = []  # (dataset, run, group, lag)
    for r in range(R):
        g = group_of(sens[:, r])
        m = mode[:, r]
        for t in range(1, T):
            if m[t] == 0 or m[t - 1] == 0 or m[t] == m[t - 1]:
                continue
            prev = unit[:, :, t - 1, r]
            found = False
            for k in range(1, MAX_LAG + 1):
                t2 = t + k
                if t2 >= T:
                    break
                cur = unit[:, :, t2, r]
                cos = np.sum(prev * cur, axis=1)
                changed = np.flatnonzero(cos < TURN_COS)
                if changed.size > 0:
                    first = changed[0]
                    records.append((r, g[first], k))
                    found = True
                    break
            if not found:
                # censored: no sheep turned within MAX_LAG
                records.append((r, None, MAX_LAG))
    return records


def main():
    OUT_FIG.mkdir(exist_ok=True)
    OUT_RES.mkdir(exist_ok=True)

    dir_rows = []
    lag_rows = []

    for key, fname in DATASETS.items():
        path = Path(fname)
        if not path.exists():
            print(f"skip {key}: {fname}")
            continue
        with np.load(path) as d:
            dc = directional_corr_by_group(d)
            for lag, per_group in dc.items():
                for grp, vals in per_group.items():
                    if vals:
                        dir_rows.append([key, lag, f"{grp:.2f}",
                                         len(vals), f"{np.mean(vals):.4f}"])
            ml = mode_lag_by_group(d)
            # summarise per group
            by_group = {}
            for _, grp, lag in ml:
                if grp is None:
                    label = "censored"
                else:
                    label = f"{grp:.2f}"
                by_group.setdefault(label, []).append(lag)
            for label, vals in by_group.items():
                lag_rows.append([key, label, len(vals),
                                 f"{np.mean(vals):.3f}",
                                 f"{np.median(vals):.3f}"])
        print(f"done {key}")

    with open(OUT_RES / "leadership_dir_corr_by_group.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "lag", "group", "n", "mean_cos"])
        w.writerows(dir_rows)

    with open(OUT_RES / "leadership_mode_lag_by_group.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "group", "n", "mean_lag", "median_lag"])
        w.writerows(lag_rows)

    # simple plot: directional correlation per group, lag 5
    fig, ax = plt.subplots(figsize=(10, 5))
    datasets = [r[0] for r in dir_rows]
    lag5 = [r for r in dir_rows if r[1] == 5]
    if lag5:
        labels = [f"{r[0]}:{r[2]}" for r in lag5]
        vals = [float(r[4]) for r in lag5]
        ax.bar(range(len(vals)), vals)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_ylabel("mean cos (front vs rest of flock)")
        ax.set_title("Directional correlation at lag 5, by sensitivity group")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(OUT_FIG / "leadership_dir_corr_by_group.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()