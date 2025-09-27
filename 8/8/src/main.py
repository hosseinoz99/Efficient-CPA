# -*- coding: utf-8 -*-
"""Assignment 8 – Efficient CPA (Zero-Value Power Model)
Student: Omidi Zadeh
- Streams 1,000,000 traces across 100 files once.
- Recovers the 2nd key byte (1-based index as in spec) via CPA.
- Produces requested plots and outputs.
"""
import os, glob, json, time
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from .dat_reader_a8 import iter_blocks
from .online_cpa import update_sums_block, corr_from_sums, key_from_corr

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def run(traces_dir, out_dir, settings_path):
    with open(settings_path, 'r') as f:
        cfg = json.load(f)

    P = int(cfg.get("points_per_trace", 10000))
    B = int(cfg.get("block_size", 512))
    schedule = [int(x) for x in cfg.get("schedule_traces", [1000,2000,5000,10000,20000,50000,100000,200000,500000,1000000])]
    plots_dir = os.path.join(out_dir, "figs")
    ensure_dir(out_dir); ensure_dir(plots_dir)

    # Running sums (int64 for robustness)
    sums = {
        'n': 0,
        'sum_y':  np.zeros((P,), dtype=np.int64),
        'sum_y2': np.zeros((P,), dtype=np.int64),
        'sum_xy': np.zeros((256, P), dtype=np.int64),
        'sum_x':  np.zeros((256,), dtype=np.int64),
        'byte_index': int(cfg.get("byte_index_1based", 2)) - 1
    }

    # Progress storage for plot over #traces (max |corr| per key)
    corr_vs_n = []   # list of (n_traces, max_abs_corr_per_key[256], best_key_at_n)

    files = sorted(glob.glob(os.path.join(traces_dir, "Traces_*.dat")))
    target_schedule_idx = 0
    t0 = time.perf_counter()

    for path in files:
        for traces, pts, cts, nblk in iter_blocks(path, block_size=B, points_per_trace=P):
            update_sums_block(traces, pts, sums)
            # check schedule
            while target_schedule_idx < len(schedule) and sums['n'] >= schedule[target_schedule_idx]:
                n_here = schedule[target_schedule_idx]
                corr = corr_from_sums(sums, upto_n=None)  # we snapshot at exact n as we hit it
                best_k, max_per_key, _ = key_from_corr(corr)
                corr_vs_n.append((int(sums['n']), max_per_key.copy(), best_k))
                target_schedule_idx += 1

    # Final correlation after all traces
    corr_final = corr_from_sums(sums)
    best_key, max_per_key, argmax_idx = key_from_corr(corr_final)
    elapsed = time.perf_counter() - t0

    # -------------- Write key.txt (hex and dec for the second byte) --------------
    key_hex = f"{best_key:02x}"
    with open(os.path.join(out_dir, "key.txt"), "w") as f:
        f.write(f"Second key byte (1-based index=2): HEX={key_hex}  DEC={best_key}\n")

    # -------------- Description (traces needed + runtime) --------------
    # traces needed: first schedule point where best_key stays best till the end
    traces_needed = None
    if corr_vs_n:
        bests = [bk for (_, _, bk) in corr_vs_n]
        # find earliest index i where bests[i] == best_key and remains equal to end
        for i in range(len(bests)):
            if bests[i] == best_key and all(b == best_key for b in bests[i:]):
                traces_needed = corr_vs_n[i][0]
                break
    with open(os.path.join(out_dir, "description.txt"), "w") as f:
        f.write("Efficient CPA (zero-value power model) on AES second key byte.\n")
        if traces_needed is not None:
            f.write(f"Traces needed (first stable best at checkpoints): ~{traces_needed}.\n")
        else:
            f.write("Traces needed: compute from plot_nrtraces_corr.png (first stable best).\n")
        f.write(f"Runtime on this machine for 1,000,000 traces: {elapsed:.2f} seconds.\n")
        f.write("Implementation reads each file once, updates progressive sums, and computes correlations at checkpoints.\n")

    # -------------- Plots --------------
    # (1) plot_k_corr.png — max |corr| per key (final)
    plt.figure()
    xs = np.arange(256)
    plt.plot(xs, max_per_key)
    plt.xlabel("Key guess (0..255)")
    plt.ylabel("Max |correlation| across points")
    plt.title("Final max |corr| by key (second byte)")
    plt.savefig(os.path.join(plots_dir, "plot_k_corr.png"), dpi=200, bbox_inches='tight')
    plt.close()

    # (2) plot_nrtraces_corr.png — for each candidate, max |corr| vs #traces
    if corr_vs_n:
        plt.figure()
        Ns = np.array([n for (n, _, _) in corr_vs_n], dtype=np.int64)
        # stack to (K, len(Ns))
        K = 256
        M = np.stack([m for (_, m, _) in corr_vs_n], axis=1)  # (256, len(Ns))
        for k in range(K):
            plt.plot(Ns, M[k, :])
        plt.xlabel("#traces processed")
        plt.ylabel("Max |corr| across points")
        plt.title("Max |corr| by candidate vs #traces (second byte)")
        plt.savefig(os.path.join(plots_dir, "plot_nrtraces_corr.png"), dpi=200, bbox_inches='tight')
        plt.close()

    # (3) plot_points_corr.png — correlation of ALL candidates over 10k points (final)
    plt.figure()
    for k in range(256):
        plt.plot(np.arange(P), corr_final[k, :])
    plt.xlabel("Point index (0..9999)")
    plt.ylabel("Correlation coefficient")
    plt.title("Correlation per candidate over points (final)")
    plt.savefig(os.path.join(plots_dir, "plot_points_corr.png"), dpi=200, bbox_inches='tight')
    plt.close()

    print(f"[DONE] Best key guess for byte#2: 0x{best_key:02x} ({best_key}) | outputs in: {out_dir}")
    return os.path.join(out_dir, "key.txt"), os.path.join(plots_dir, "plot_k_corr.png")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Assignment 8 – Efficient CPA (Zero-Value Model)")
    parser.add_argument("--traces_dir", type=str, required=True, help="Folder with 100 files Traces_1.dat .. Traces_100.dat")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--settings", type=str, default="configs/settings.json", help="Path to settings.json")
    args = parser.parse_args()
    run(args.traces_dir, args.out_dir, args.settings)
