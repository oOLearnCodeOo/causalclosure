import argparse
import os

import networkx as nx
import numpy as np
import torch

from simulate_data_v2 import (
    build_dataset_pairwise,
    simulate_dag,
    simulate_linear_sem,
    simulate_nonlinear_sem,
    simulate_parameter,
)


DEFAULT_NOISE_SCALE = 0.2
DEFAULT_N_LINEAR = 10000
DEFAULT_N_NONLINEAR = 10000
DEFAULT_NUM_DATASETS = 5
DEFAULT_BASE_SEED = 0

DEFAULT_D_START = 100
DEFAULT_D_END = 400
DEFAULT_D_STEP = 20
DEFAULT_S0_START = None

DEFAULT_SAMPLE_NUM = 1000
DEFAULT_GRAPH_TYPE = "ER"
DEFAULT_NONLINEAR_SEM_TYPE = "mlp"
DEFAULT_NONLINEAR_NOISE_TYPE = "gauss"
DEFAULT_ER_MULTIPLIERS = [2, 4, 5, 6, 7, 8]
DEFAULT_W_RANGES = ((-1.5, -0.5), (0.5, 1.5))

DEFAULT_BASE_OUT = "/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment"
DEFAULT_LINEAR_DIR_TEMPLATE = "gaussian_linear_{d_start}_{d_end}"
DEFAULT_NONLINEAR_DIR_TEMPLATE = "gaussian_nonlinear_{d_start}_{d_end}"


def parse_args():
    parser = argparse.ArgumentParser(description="Generate linear/nonlinear DAG simulation data.")
    parser.add_argument("--noise-scale", type=float, default=DEFAULT_NOISE_SCALE)
    parser.add_argument("--n-linear", type=int, default=DEFAULT_N_LINEAR)
    parser.add_argument("--n-nonlinear", type=int, default=DEFAULT_N_NONLINEAR)
    parser.add_argument("--num-datasets", type=int, default=DEFAULT_NUM_DATASETS)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)

    parser.add_argument("--d-start", type=int, default=DEFAULT_D_START)
    parser.add_argument("--d-end", type=int, default=DEFAULT_D_END)
    parser.add_argument("--d-step", type=int, default=DEFAULT_D_STEP)
    parser.add_argument(
        "--s0-start",
        type=int,
        default=DEFAULT_S0_START,
        help="Only applied when d == d-start. Example: --d-start 160 --s0-start 1120",
    )

    parser.add_argument("--sample-num", type=int, default=DEFAULT_SAMPLE_NUM)
    parser.add_argument("--graph-type", type=str, default=DEFAULT_GRAPH_TYPE, choices=["ER", "SF", "BP"])

    parser.add_argument("--base-out", type=str, default=DEFAULT_BASE_OUT)
    parser.add_argument("--linear-out", type=str, default=None)
    parser.add_argument("--nonlinear-out", type=str, default=None)

    parser.add_argument(
        "--nonlinear-sem-type",
        type=str,
        default=DEFAULT_NONLINEAR_SEM_TYPE,
        choices=["mlp", "mim", "gp", "gp-add"],
    )
    parser.add_argument(
        "--nonlinear-noise-type",
        type=str,
        default=DEFAULT_NONLINEAR_NOISE_TYPE,
        choices=["gauss", "exp", "gumbel", "uniform", "logistic", "poisson"],
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a dataset if both linear and nonlinear output files already exist.",
    )
    return parser.parse_args()


def choose_sample_num(_d: int, fixed_sample_num: int) -> int:
    return fixed_sample_num


def np_to_nx_digraph(A_np: np.ndarray) -> nx.DiGraph:
    A = (A_np != 0).astype(int)
    np.fill_diagonal(A, 0)
    return nx.DiGraph(A)


def resolve_output_dirs(args):
    linear_out = args.linear_out
    nonlinear_out = args.nonlinear_out

    if linear_out is None:
        linear_out = os.path.join(
            args.base_out,
            DEFAULT_LINEAR_DIR_TEMPLATE.format(d_start=args.d_start, d_end=args.d_end),
        )
    if nonlinear_out is None:
        nonlinear_out = os.path.join(
            args.base_out,
            DEFAULT_NONLINEAR_DIR_TEMPLATE.format(d_start=args.d_start, d_end=args.d_end),
        )

    os.makedirs(linear_out, exist_ok=True)
    os.makedirs(nonlinear_out, exist_ok=True)
    return linear_out, nonlinear_out


def validate_args(args):
    if args.d_step <= 0:
        raise ValueError("d-step must be positive.")
    if args.d_start > args.d_end:
        raise ValueError("d-start must be <= d-end.")
    if args.sample_num <= 0:
        raise ValueError("sample-num must be positive.")
    if args.num_datasets <= 0:
        raise ValueError("num-datasets must be positive.")
    if args.n_linear <= 0 or args.n_nonlinear <= 0:
        raise ValueError("n-linear and n-nonlinear must be positive.")
    if args.s0_start is not None and args.s0_start < 0:
        raise ValueError("s0-start must be >= 0.")


def main():
    args = parse_args()
    validate_args(args)
    out_linear, out_nonlinear = resolve_output_dirs(args)

    d_list = list(range(args.d_start, args.d_end + 1, args.d_step))
    er_multipliers = DEFAULT_ER_MULTIPLIERS
    w_ranges = DEFAULT_W_RANGES

    print(f"Linear output dir: {out_linear}")
    print(f"Nonlinear output dir: {out_nonlinear}")
    print(f"d list: {d_list}")
    print(f"noise_scale: {args.noise_scale}")
    print(f"sample_num: {args.sample_num}")
    print(f"graph_type: {args.graph_type}")
    print(f"nonlinear_sem_type: {args.nonlinear_sem_type}")
    print(f"nonlinear_noise_type: {args.nonlinear_noise_type}")
    print(f"s0_start: {args.s0_start}")
    print(f"skip_existing: {args.skip_existing}")

    for d in d_list:
        s0_list = [k * d for k in er_multipliers]

        if args.s0_start is not None and d == args.d_start:
            s0_list = [s0 for s0 in s0_list if s0 >= args.s0_start]
            if not s0_list:
                print(f"[Skip d={d}] No s0 remains after applying s0-start={args.s0_start}")
                continue

        for s0 in s0_list:
            max_m = d * (d - 1) // 2
            if s0 > max_m:
                print(f"[Skip] d={d}, s0={s0} > max undirected edges {max_m}")
                continue

            for m in range(1, args.num_datasets + 1):
                outpath_lin = os.path.join(
                    out_linear,
                    f"dag_data_d={d}_s0={s0}_m={m}_without_standardization_gauss_linear.pt",
                )
                outpath_nl = os.path.join(
                    out_nonlinear,
                    f"dag_data_d={d}_s0={s0}_m={m}_without_standardization_gauss_nonlinear.pt",
                )

                if args.skip_existing and os.path.exists(outpath_lin) and os.path.exists(outpath_nl):
                    print(f"[Skip existing] d={d}, s0={s0}, m={m}")
                    continue

                seed = args.base_seed + 100000 * d + 100 * s0 + m
                rng_local = np.random.default_rng(seed)

                label = f"ER{s0 // d}" if d != 0 else str(s0)
                print(
                    f"== Generating data: d={d}, s0={s0} ({label}) | "
                    f"m={m}/{args.num_datasets} | seed={seed} | noise={args.noise_scale} =="
                )

                W_np = simulate_dag(d=d, s0=s0, graph_type=args.graph_type, rng=rng_local)
                full_DAG = np_to_nx_digraph(W_np)

                sample_num = choose_sample_num(d, args.sample_num)
                G_obs, M = build_dataset_pairwise(full_DAG, sample_num=sample_num, rng=rng_local)

                W_para = simulate_parameter(W_np, w_ranges=w_ranges, rng=rng_local)
                X_lin = simulate_linear_sem(
                    W_para,
                    n=args.n_linear,
                    sem_type="gauss",
                    noise_scale=args.noise_scale,
                    rng=rng_local,
                )

                torch.save(
                    {
                        "W_true": torch.as_tensor(W_np, dtype=torch.float32),
                        "G_obs": G_obs.cpu(),
                        "Mask": M.cpu(),
                        "X": torch.from_numpy(X_lin).float(),
                        "d": d,
                        "s0": s0,
                        "m": m,
                        "seed": seed,
                        "noise_scale": args.noise_scale,
                        "graph_type": args.graph_type,
                        "sample_num": sample_num,
                        "sem_type": "gauss_linear",
                    },
                    outpath_lin,
                )

                X_nl = simulate_nonlinear_sem(
                    B=W_np,
                    n=args.n_nonlinear,
                    sem_type=args.nonlinear_sem_type,
                    noise_type=args.nonlinear_noise_type,
                    noise_scale=args.noise_scale,
                    rng=rng_local,
                )

                torch.save(
                    {
                        "W_true": torch.as_tensor(W_np, dtype=torch.float32),
                        "G_obs": G_obs.cpu(),
                        "Mask": M.cpu(),
                        "X": torch.from_numpy(X_nl).float(),
                        "d": d,
                        "s0": s0,
                        "m": m,
                        "seed": seed,
                        "noise_scale": args.noise_scale,
                        "graph_type": args.graph_type,
                        "sample_num": sample_num,
                        "sem_type": f"{args.nonlinear_sem_type}_nonlinear_{args.nonlinear_noise_type}_noise",
                    },
                    outpath_nl,
                )

    print("All done.")


if __name__ == "__main__":
    main()
