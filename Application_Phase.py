from L_SEPSO import SEPSO_Down
import argparse
import torch
import time
import numpy as np

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'True', 'true', 'TRUE', 't', 'y', '1', 'T'):
        return True
    elif v.lower() in ('no', 'False', 'false', 'FALSE', 'f', 'n', '0', 'F'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def _to_float(x):
    if x is None:
        return None
    if isinstance(x, (int, float, np.floating, np.integer, bool)):
        return float(x)
    if torch.is_tensor(x):
        if x.numel() == 0:
            return None
        x = x.detach().float().cpu().reshape(-1)
        return float(x[-1].item())
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return None
        return float(x.reshape(-1)[-1])
    try:
        return float(x)
    except Exception:
        return None

def _to_mean_float(x):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        vals = []
        for v in x:
            fv = _to_float(v)
            if fv is not None and np.isfinite(fv):
                vals.append(fv)
        return float(np.mean(vals)) if len(vals) else None
    if torch.is_tensor(x):
        if x.numel() == 0:
            return None
        return float(x.detach().float().cpu().mean().item())
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return None
        return float(np.mean(x.astype(np.float64)))
    return _to_float(x)

def navigation_fitness_from_travel_distance(travel_dist):
    td = _to_float(travel_dist)
    if td is None or (not np.isfinite(td)) or td <= 0:
        return 0.0
    return -1.0 / td

def mean_std(arr):
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan
    return float(arr.mean()), float(arr.std(ddof=0))

def fmt(x, digits=2, percent=False):
    if x is None:
        return '-'
    try:
        if not np.isfinite(x):
            return '-'
    except Exception:
        return '-'
    if percent:
        return f'{x:.0f}%'
    return f'{x:.{digits}f}'

def print_summary_table(
    algo_name,
    fitness_mean_milli, fitness_std_milli,
    dist_mean, dist_std,
    tpp_mean, tpp_std,
    arrival_rate_percent
):
    headers = [
        "Algorithm",
        "Metric",
        "Fitness (×10^-3)",
        "Arrived Travel Distance (m)",
        "Time Per Planning (s)",
        "Arrival Rate"
    ]

    row1 = [
        algo_name,
        "mean",
        fmt(fitness_mean_milli, 3),
        fmt(dist_mean, 2),
        fmt(tpp_mean, 3),
        fmt(arrival_rate_percent, 0, percent=True)
    ]
    row2 = [
        "",
        "std.",
        fmt(fitness_std_milli, 3),
        fmt(dist_std, 2),
        fmt(tpp_std, 3),
        "-"
    ]

    rows = [headers, row1, row2]
    col_widths = [max(len(str(r[i])) for r in rows) for i in range(len(headers))]

    def format_row(r):
        return "  ".join(str(r[i]).ljust(col_widths[i]) for i in range(len(r)))

    print("\n" + format_row(headers))
    print("-" * (sum(col_widths) + 2 * (len(headers)-1)))
    print(format_row(row1))
    print(format_row(row2))
    print()

parser = argparse.ArgumentParser()
parser.add_argument('--dvc', type=str, default='cuda', help='Running device of SEPSO_Down')
parser.add_argument('--RO', type=str2bool, default=True, help='Random_Obs; True=random obstacles; False=consistent obstacles')
parser.add_argument('--DPI', type=str2bool, default=True, help='True for DPI, False for PI')
parser.add_argument('--KP', type=str2bool, default=True, help='Use Kinematics Penalty or not')
parser.add_argument('--FPS', type=int, default=0, help='Render FPS, 0 for maximum speed')
parser.add_argument('--Playmode', type=str2bool, default=False, help='Play with keyboard')
parser.add_argument('--num_seeds', type=int, default=100, help='Number of random seeds to evaluate')
parser.add_argument('--render', type=str2bool, default=True, help='Whether to render pygame window')
parser.add_argument('--param_path', type=str, default='Relax0.4_S0_ 2023-09-23 21_38.pt', help='Path to evolved params .pt')
opt = parser.parse_args()
print(opt)

if __name__ == '__main__':
    dvc = torch.device(opt.dvc)

    L_SEPSO = SEPSO_Down(
        dvc=dvc,
        Random_Obs=opt.RO,
        DPI=opt.DPI,
        Kinematics_Penalty=opt.KP,
        Playmode=opt.Playmode
    )

    if opt.render:
        L_SEPSO.Render_Init(renderPdct=opt.KP, FPS=opt.FPS)

    loaded = torch.load(opt.param_path, map_location=dvc)
    params = loaded[-1] if isinstance(loaded, (list, tuple)) or (torch.is_tensor(loaded) and loaded.ndim >= 2) else loaded

    all_fitness_eval = []
    all_tpp = []
    arrived_travel_distance = []
    arrived_flags = []

    print("\n[Start Evaluation]")
    for seed in range(opt.num_seeds):
        out = L_SEPSO.Dynamicly_Plan_And_Track(params, seed=seed)

        if isinstance(out, (tuple, list)):
            current_score = out[0] if len(out) >= 1 else 0.0
            TPP = out[1] if len(out) >= 2 else np.nan
        else:
            current_score = out
            TPP = np.nan

        travel_dist = _to_float(current_score)
        tpp = _to_mean_float(TPP)

        if travel_dist is None or not np.isfinite(travel_dist):
            travel_dist = 0.0
        if tpp is None or not np.isfinite(tpp):
            tpp = np.nan

        arrived = travel_dist > 0.0
        arrived_flags.append(arrived)

        if arrived:
            arrived_travel_distance.append(travel_dist)
        else:
            time.sleep(1)

        fit_eval = navigation_fitness_from_travel_distance(travel_dist)
        all_fitness_eval.append(fit_eval)
        all_tpp.append(tpp)

        fit_eval_milli = fit_eval * 1e3
        print(f"seed={seed:03d} | arrived={int(arrived)} | travel={travel_dist:.2f} m | fitness(x1e-3)={fit_eval_milli:.3f} | TPP={tpp:.4f} s")

    arrival_rate = 100.0 * (sum(arrived_flags) / len(arrived_flags)) if len(arrived_flags) > 0 else np.nan

    f_mean, f_std = mean_std(all_fitness_eval)
    f_mean_milli = f_mean * 1e3 if np.isfinite(f_mean) else np.nan
    f_std_milli = f_std * 1e3 if np.isfinite(f_std) else np.nan

    d_mean, d_std = mean_std(arrived_travel_distance)
    t_mean, t_std = mean_std(all_tpp)

    print_summary_table(
        algo_name="OkayPlan",
        fitness_mean_milli=f_mean_milli,
        fitness_std_milli=f_std_milli,
        dist_mean=d_mean,
        dist_std=d_std,
        tpp_mean=t_mean,
        tpp_std=t_std,
        arrival_rate_percent=arrival_rate
    )

    print(f"Final Overall Fitness (mean ± std) [x10^-3]: {fmt(f_mean_milli, 3)} ± {fmt(f_std_milli, 3)}")

    if len(arrived_travel_distance) > 0:
        approx_from_mean_dist = (-1.0 / d_mean) * 1e3 if np.isfinite(d_mean) and d_mean > 0 else np.nan
        print(f"Mean of per-seed fitness = mean(-1/d_i) [x10^-3]: {fmt(f_mean_milli, 3)}")
        print(f"Reference only: -1/mean(arrived_distance) [x10^-3]: {fmt(approx_from_mean_dist, 3)}")
        print("Note: these are not expected to be equal because mean(-1/d) != -1/mean(d).")

        per_seed_arrived_fit = np.array(
            [-1.0 / d for d in arrived_travel_distance if np.isfinite(d) and d > 0],
            dtype=np.float64
        ) * 1e3
        if per_seed_arrived_fit.size > 0:
            print(f"Arrived-only mean fitness [x10^-3]: {per_seed_arrived_fit.mean():.3f}")
            print(f"Arrived-only std  fitness [x10^-3]: {per_seed_arrived_fit.std(ddof=0):.3f}")