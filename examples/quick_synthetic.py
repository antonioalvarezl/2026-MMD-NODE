"""Fit a two-component Gaussian mixture and a neural ODE to five synthetic samples."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Core.train_mmd import mmd_gmm_fit
from Run.run_n import _train_node
from Utils.NODE_utils import build_time_grids
from data import generate_gmm_data


SEED = 42
N_POINTS = 160
# Fixed iteration counts make the CPU and GPU workloads comparable.
MMD = dict(gamma=1.0, max_iter=3, grad_steps=2, tol_rel_param=0,
           tol_rel_err=0, tol_abs=0, lambda_ridge=0.01)
NODE = dict(K=2, t_steps=5, T=1.0, dt=0.125, method="rk4", hidden_dim=16,
            N_layers=1, non_linearity="tanh", lr=0.02, loss_func="CE",
            max_epochs=32, print_freq=32)


def right_weight(t):
    """Generating weight of the Gaussian centred at +2."""
    return 0.2 + 0.6 * t


def make_samples():
    times = np.linspace(0, NODE["T"], NODE["t_steps"])
    samples = []
    for i, t in enumerate(times):
        n_right = round(N_POINTS * right_weight(t))
        samples.append(generate_gmm_data(
            d=1, n_clusters=2, means=[[-2.0], [2.0]], var=0.49,
            points_per_cluster=[N_POINTS - n_right, n_right], seed=SEED + i,
        ))
    return times, samples


def fit_dictionary(samples, device):
    return mmd_gmm_fit(samples, K=NODE["K"], seed=SEED, device=device, **MMD)


def fit_trajectory(weights, device):
    torch.manual_seed(SEED)
    observations = torch.tensor(np.stack(weights), dtype=torch.float32,
                                device=device).unsqueeze(1)
    t_obs, t_grid, _, grid = build_time_grids(NODE, device=device)
    trajectory, _, _ = _train_node(NODE, observations, t_obs, t_grid, device)
    return grid, trajectory[:, 0, :]


def main():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    times, samples = make_samples()
    fit = fit_dictionary(samples, device)
    grid, trajectory = fit_trajectory(fit.weights, device)

    print("\nComponent means (generating values -2 and +2):", fit.means[:, 0].round(3))
    print("Weight of the component with the larger mean")
    print("  time   truth   local MMD   neural ODE")
    local = dict(zip(times, np.asarray(fit.weights)[:, 1]))
    for t, weight in zip(grid, trajectory[:, 1]):
        observed = f"{local[t]:.3f}" if t in local else "    -"
        print(f"{t:6.3f}   {right_weight(t):.3f}   {observed:>9}   {weight:10.3f}")
    between = ~np.isin(grid, times)
    mae = np.abs(trajectory[between, 1] - right_weight(grid[between])).mean()
    print(f"Mean absolute weight error at the four intervening times: {mae:.4f}")


if __name__ == "__main__":
    main()
