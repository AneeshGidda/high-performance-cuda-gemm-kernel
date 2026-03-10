#!/usr/bin/env python3
"""
Run all matmul kernel versions at multiple matrix sizes, parse GFLOPS, and produce a line chart.
Usage: python scripts/run_benchmark.py [--build] [--sizes 256 512 1024 ...] [--runs N] [--csv]
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

# Order matches optimization progression (display names numbered for clarity)
BENCHMARKS = [
    ("1. Naive", "naive_matmul"),
    ("2. Coalesced", "coalesced_matmul"),
    ("3. Tiled", "tiled_matmul"),
    ("4. Shared memory", "shared_memory_matmul"),
    ("5. Register blocking", "register_blocking_matmul"),
    ("6. cuBLAS", "cublas_matmul"),
    ("7. CPU", "cpu_matmul"),
]

# Default matrix sizes (N×N) for the x-axis
DEFAULT_SIZES = [256, 512, 1024, 2048, 4096]

TIME_RE = re.compile(r"time:\s+([\d.]+)\s*ms", re.IGNORECASE)
GFLOPS_RE = re.compile(r"GFLOPS:\s+([\d.]+)", re.IGNORECASE)


def project_root():
    root = Path(__file__).resolve().parent.parent
    return root


def build_dir(root):
    return root / "build"


def is_windows():
    return os.name == "nt"


def exe_suffix():
    return ".exe" if is_windows() else ""


def run_build(root):
    """Configure and build with CMake."""
    bdir = build_dir(root)
    bdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["cmake", "-B", str(bdir), str(root)],
        cwd=root,
        check=True,
    )
    cmd = ["cmake", "--build", str(bdir)]
    if is_windows():
        subprocess.run(cmd + ["--config", "Release"], cwd=root, check=True)
    else:
        subprocess.run(cmd, cwd=root, check=True)


def run_one(exe_path, size, cwd, timeout=300):
    """Run one executable with matrix size as first arg; return (time_ms, gflops) or (None, None)."""
    try:
        result = subprocess.run(
            [str(exe_path), str(size)],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return None, None
    except Exception:
        return None, None

    time_match = TIME_RE.search(out)
    gflops_match = GFLOPS_RE.search(out)
    if time_match and gflops_match:
        return float(time_match.group(1)), float(gflops_match.group(1))
    return None, None


def median(values):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def main():
    parser = argparse.ArgumentParser(description="Benchmark matmul kernels at multiple sizes and plot GFLOPS")
    parser.add_argument("--build", action="store_true", help="Run CMake configure and build first")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES,
                        help=f"Matrix dimensions (N for N×N). Default: {' '.join(map(str, DEFAULT_SIZES))}")
    parser.add_argument("--runs", type=int, default=2, help="Number of runs per (version, size) (default: 2)")
    parser.add_argument("--csv", action="store_true", help="Write results to benchmark_results.csv")
    parser.add_argument("--output", default="benchmark_results.png", help="Output image path (default: benchmark_results.png)")
    args = parser.parse_args()

    root = project_root()
    bdir = build_dir(root)
    suffix = exe_suffix()

    if args.build:
        print("Building project...")
        run_build(root)
        print("Build done.\n")

    if not bdir.is_dir():
        print("Build directory not found. Run with --build or build the project first:", bdir, file=sys.stderr)
        sys.exit(1)

    sizes = sorted(args.sizes)
    # results[display_name] = list of (size, gflops) sorted by size
    results_by_version = {display_name: [] for display_name, _ in BENCHMARKS}

    for display_name, exe_name in BENCHMARKS:
        exe_path = bdir / (exe_name + suffix)
        if not exe_path.is_file():
            alt = bdir / "Release" / (exe_name + suffix)
            if alt.is_file():
                exe_path = alt
            else:
                print(f"Warning: executable not found: {exe_path}", file=sys.stderr)
                continue

        for size in sizes:
            gflops_list = []
            for _ in range(args.runs):
                _, g = run_one(exe_path, size, root)
                if g is not None:
                    gflops_list.append(g)
            gflops = median(gflops_list) if gflops_list else None
            results_by_version[display_name].append((size, gflops))

        # Sort by size for plotting
        results_by_version[display_name].sort(key=lambda x: x[0])

    # Console table (sample: show one size or a summary)
    print(f"Matrix sizes: {sizes}")
    print(f"{'Version':<22} " + " ".join(f"{s:>8}" for s in sizes))
    print("-" * (22 + 9 * len(sizes)))
    for display_name, _ in BENCHMARKS:
        row = results_by_version.get(display_name, [])
        vals = []
        for _, g in row:
            vals.append(f"{g:.1f}" if g is not None else "N/A")
        # Pad if we skipped this version
        while len(vals) < len(sizes):
            vals.append("N/A")
        print(f"{display_name:<22} " + " ".join(f"{v:>8}" for v in vals))

    # CSV
    if args.csv:
        csv_path = root / "benchmark_results.csv"
        with open(csv_path, "w") as f:
            f.write("version,size,gflops\n")
            for display_name, _ in BENCHMARKS:
                for size, gflops in results_by_version.get(display_name, []):
                    gstr = "" if gflops is None else f"{gflops:.4f}"
                    f.write(f'"{display_name}",{size},{gstr}\n')
        print(f"\nWrote {csv_path}")

    # Line chart (dark theme): x = matrix size, y = GFLOPS, one line per version
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not found; skipping graph. Install with: pip install matplotlib", file=sys.stderr)
        return

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(13, 6), facecolor="#1a1a1a")
    ax.set_facecolor("#1a1a1a")

    # Distinct line colors (visible on dark background)
    colors = [
        "#e74c3c", "#3498db", "#2ecc71", "#f39c12",
        "#9b59b6", "#1abc9c", "#e67e22",
    ]
    for i, (display_name, _) in enumerate(BENCHMARKS):
        row = results_by_version.get(display_name, [])
        if not row:
            continue
        xs = [p[0] for p in row]
        ys = [p[1] if p[1] is not None else float("nan") for p in row]
        color = colors[i % len(colors)]
        ax.plot(xs, ys, "o-", label=display_name, color=color, linewidth=2, markersize=6)

    ax.set_xlabel("Matrix size (N×N)", color="#e0e0e0", fontsize=11)
    ax.set_ylabel("GFLOPS", color="#e0e0e0", fontsize=11)
    ax.set_title("Matrix multiplication performance", color="#e0e0e0", fontsize=13)
    ax.tick_params(colors="#b0b0b0")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), framealpha=0.9, facecolor="#2d2d2d", edgecolor="#444", labelcolor="#e0e0e0")
    ax.grid(True, alpha=0.25, color="#888")
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])

    for spine in ax.spines.values():
        spine.set_color("#444")

    plt.tight_layout(rect=[0, 0, 0.88, 1])
    out_path = root / args.output
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\nSaved figure to {out_path}")


if __name__ == "__main__":
    main()
