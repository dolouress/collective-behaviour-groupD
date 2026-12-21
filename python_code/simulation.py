import argparse
from dataclasses import fields
from pathlib import Path
import numpy as np
from herding_model import Parameters, herding_model

def simulate(runs = 1, seed = 42, p = None, scenario = "A", sensitivity_profile ="default"):
    p = p or Parameters()
    result = []

    for r in range(runs):
        rng = np.random.default_rng(seed + r)
        sensitivity_rng = np.random.default_rng(seed + r + 100000)
        result.append(herding_model(p, rng, scenario = scenario, sensitivity_rng = sensitivity_rng, sensitivity_profile = sensitivity_profile))
    arrays = {name: np.stack([run[name] for run in result], axis = -1)
              for name in result[0]}
    for f in fields(p):
        arrays[f.name] = np.asarray(getattr(p, f.name))
    arrays['no_it'] = np.asarray(runs)
    return arrays

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type = int, default = 1)
    parser.add_argument('--seed', type = int, default = 42)
    parser.add_argument('--output', default = 'python_baseline.npz')
    parser.add_argument("--scenario", choices = ["A", "B", "C", "D", "E", "F", "G"], default = "A")    
    parser.add_argument("--sensitivity-profile", choices = ["default", "h1", "h2", "h3", "m1", "m2", "m3","s1","s2"], default = "default")
    args = parser.parse_args()
    result = simulate(args.runs, args.seed, scenario = args.scenario, sensitivity_profile = args.sensitivity_profile)
    np.savez_compressed(args.output, **result)

    print(f'Saved {args.runs} run(s) to {Path(args.output).resolve()}')
    print('Sheep shape:', result['pos_s'].shape, 'dog shape:', result['pos_d'].shape)

    for key in ('pos_s','pos_d','vel_s','vel_d'):
        print(f'{key}: finite fraction = {np.mean(np.isfinite(result[key])):.4f}')
