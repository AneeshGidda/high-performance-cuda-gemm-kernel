#!/usr/bin/env python3
"""
Benchmark every kernel and regenerate the results shown in the README.

    python scripts/run_benchmark.py --build

What it does:
  1. Runs each executable at several matrix sizes and records its GFLOPS.
  2. Prints the README results table (Markdown) for one headline size.
  3. Saves the README bar chart to docs/ (light and dark versions).
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

# One entry per row of the results table, in the order the README shows them.
#   label:   name shown in the table and chart
#   exe:     executable built by CMake (source is src/<exe>.cu or .cpp)
#   what:    one-line description of what this stage changed
#   kind:    "kernel" for the hand-written stages, "reference" for comparisons
STAGES = [
    {"label": "CPU baseline", "exe": "cpu_matmul", "ext": "cpp", "kind": "reference",
     "what": "Single-threaded triple loop, for scale"},
    {"label": "1. Naive", "exe": "naive_matmul", "ext": "cu", "kind": "kernel",
     "what": "One GPU thread per output element"},
    {"label": "2. Coalesced", "exe": "coalesced_matmul", "ext": "cu", "kind": "kernel",
     "what": "Neighbouring threads read neighbouring memory"},
    {"label": "3. Shared memory", "exe": "shared_memory_matmul", "ext": "cu", "kind": "kernel",
     "what": "Inputs cached in fast on-chip memory, one 16×16 tile at a time"},
    {"label": "4. Register blocking", "exe": "register_blocking_matmul", "ext": "cu", "kind": "kernel",
     "what": "Each thread computes an 8×8 patch of outputs in registers"},
    {"label": "cuBLAS (reference)", "exe": "cublas_matmul", "ext": "cu", "kind": "reference",
     "what": "NVIDIA's own tuned library"},
]

DEFAULT_SIZES = [256, 512, 1024, 2048, 4096]
HEADLINE_SIZE = 1024  # the size used for the README table and chart

GFLOPS_RE = re.compile(r"GFLOPS:\s+([\d.eE+-]+)")
MAX_ERROR_RE = re.compile(r"Max error:\s+([\d.eE+-]+)")

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DOCS_DIR = ROOT / "docs"


# ---------------------------------------------------------------- running ---

def build():
    """Configure and build everything with CMake (Release)."""
    subprocess.run(["cmake", "-B", str(BUILD_DIR), str(ROOT)], check=True)
    subprocess.run(["cmake", "--build", str(BUILD_DIR), "--config", "Release"], check=True)


def find_exe(name):
    """Locate a built executable (handles Windows .exe and Release/ subfolder)."""
    suffix = ".exe" if os.name == "nt" else ""
    for folder in (BUILD_DIR, BUILD_DIR / "Release"):
        path = folder / (name + suffix)
        if path.is_file():
            return path
    return None


def run_once(exe_path, size, timeout=300):
    """Run one executable at one size. Returns (gflops, max_error) or (None, None)."""
    try:
        result = subprocess.run([str(exe_path), str(size)], capture_output=True,
                                text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None, None
    gflops = GFLOPS_RE.search(result.stdout)
    error = MAX_ERROR_RE.search(result.stdout)
    if not gflops:
        return None, None
    return float(gflops.group(1)), float(error.group(1)) if error else None


def median(values):
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def measure(sizes, runs):
    """Returns {exe: {size: median GFLOPS or None}} for every stage that was built."""
    results = {}
    for stage in STAGES:
        exe_path = find_exe(stage["exe"])
        if exe_path is None:
            print(f"Warning: {stage['exe']} not found in {BUILD_DIR}, skipping", file=sys.stderr)
            continue
        results[stage["exe"]] = {}
        for size in sizes:
            samples = []
            for _ in range(runs):
                gflops, max_error = run_once(exe_path, size)
                if gflops is None:
                    continue
                samples.append(gflops)
                if max_error is not None and max_error > 0.5:
                    print(f"Warning: {stage['label']} gave a wrong answer at N={size} "
                          f"(max error {max_error})", file=sys.stderr)
            results[stage["exe"]][size] = median(samples) if samples else None
    return results


def gpu_name():
    """Name of the GPU the benchmark ran on, or None if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        return out.strip().splitlines()[0].strip() or None
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return None


# -------------------------------------------------------------- reporting ---

def fmt_gflops(value):
    if value is None:
        return "N/A"
    return f"{value:,.0f}" if value >= 10 else f"{value:.1f}"


def print_console_table(results, sizes):
    print(f"\n{'GFLOPS by matrix size':<24}" + "".join(f"{s:>9}" for s in sizes))
    print("-" * (24 + 9 * len(sizes)))
    for stage in STAGES:
        row = results.get(stage["exe"], {})
        print(f"{stage['label']:<24}" + "".join(f"{fmt_gflops(row.get(s)):>9}" for s in sizes))


def markdown_table(results, size):
    """The README results table for one matrix size."""
    naive = results.get("naive_matmul", {}).get(size)
    cublas = results.get("cublas_matmul", {}).get(size)
    last_kernel = [s for s in STAGES if s["kind"] == "kernel"][-1]

    lines = ["| Stage | What changed | GFLOPS | Speedup vs. naive | % of cuBLAS |",
             "|---|---|---:|---:|---:|"]
    for stage in STAGES:
        value = results.get(stage["exe"], {}).get(size)
        name = f"[{stage['label']}](src/{stage['exe']}.{stage['ext']})"
        gflops = fmt_gflops(value)
        speedup = percent = "n/a"
        if stage["exe"] == "cpu_matmul":
            speedup = percent = "-"
        else:
            if value and naive:
                ratio = value / naive
                speedup = f"{ratio:.0f}×" if ratio >= 10 else f"{ratio:.1f}×"
            if value and cublas:
                percent = f"{100 * value / cublas:.0f}%"
        cells = [name, stage["what"], gflops, speedup, percent]
        if stage is last_kernel:  # bold the final hand-written kernel
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_csv(results, sizes, path):
    with open(path, "w") as f:
        f.write("stage,size,gflops\n")
        for stage in STAGES:
            for size in sizes:
                value = results.get(stage["exe"], {}).get(size)
                f.write(f'"{stage["label"]}",{size},{"" if value is None else f"{value:.4f}"}\n')


# Chart colours: hand-written kernels in blue, references in grey.
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919",
              "axis": "#c2c2c2", "kernel": "#257de0", "reference": "#8c8c8c"},
    "dark":  {"surface": "#0d1117", "text": "#efefef",
              "axis": "#474747", "kernel": "#338ced", "reference": "#7a7a7a"},
}


def plot_chart(rows, out_path, theme="light"):
    """
    Horizontal bar chart of GFLOPS, one bar per stage.
    rows: list of (label, gflops, kind) from top to bottom.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = THEMES[theme]
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colors = [c[r[2]] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 0.7), facecolor=c["surface"])
    ax.set_facecolor(c["surface"])
    y = list(range(len(rows)))
    ax.barh(y, values, height=0.52, color=colors)

    # Value at the tip of every bar instead of an x-axis.
    for yi, value in zip(y, values):
        ax.text(value + max(values) * 0.012, yi, fmt_gflops(value),
                va="center", ha="left", color=c["text"], fontsize=10)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=c["text"], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.1)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=8)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(c["axis"])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=c["surface"])
    plt.close(fig)


def save_charts(results, size):
    rows = [(s["label"], results[s["exe"]][size], s["kind"]) for s in STAGES
            if results.get(s["exe"], {}).get(size) is not None]
    if not rows:
        return
    try:
        for theme in THEMES:
            out_path = DOCS_DIR / f"benchmark_{theme}.png"
            plot_chart(rows, out_path, theme)
            print(f"Saved {out_path}")
    except ImportError:
        print("matplotlib not found, skipping the chart (pip install matplotlib)", file=sys.stderr)


# ------------------------------------------------------------------- main ---

def main():
    parser = argparse.ArgumentParser(description="Benchmark the kernels and regenerate the README results")
    parser.add_argument("--build", action="store_true", help="run CMake configure and build first")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES,
                        help="matrix dimensions N for N×N (default: %(default)s)")
    parser.add_argument("--runs", type=int, default=2,
                        help="runs per kernel and size; the median is reported (default: 2)")
    parser.add_argument("--headline", type=int, default=HEADLINE_SIZE,
                        help="size used for the README table and chart (default: %(default)s)")
    parser.add_argument("--csv", action="store_true", help="also write benchmark_results.csv")
    args = parser.parse_args()

    if args.build:
        build()
    if not BUILD_DIR.is_dir():
        sys.exit(f"{BUILD_DIR} not found. Run with --build first.")

    sizes = sorted(set(args.sizes))
    headline = args.headline if args.headline in sizes else sizes[-1]

    results = measure(sizes, args.runs)
    gpu = gpu_name()

    print_console_table(results, sizes)
    print(f"\nREADME table ({headline}×{headline}" + (f", {gpu}" if gpu else "") + "):\n")
    print(markdown_table(results, headline))
    print()

    if args.csv:
        csv_path = ROOT / "benchmark_results.csv"
        write_csv(results, sizes, csv_path)
        print(f"Saved {csv_path}")
    save_charts(results, headline)


if __name__ == "__main__":
    main()
