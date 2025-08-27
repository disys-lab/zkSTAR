#!/usr/bin/env python3
# Facet grid of CPU% (left y) and Memory% (right y) over time
# Files: utility_system_metrics_{dataset}_dval*.csv

import sys, re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

plt.rcParams.update({
    'font.size': 54,
    'axes.titlesize': 36,
    'axes.labelsize': 36,
    'xtick.labelsize': 36,
    'ytick.labelsize': 36,
    'legend.fontsize': 36,
    'figure.titlesize': 36
})

CPU_COLOR = "#1f77b4"   # CPU line (left y-axis)
MEM_COLOR = "#d62728"   # Memory line (right y-axis)

DVAL_RE = re.compile(r"dval(\d+)\.csv$", re.IGNORECASE)

def extract_dval(name: str):
    m = DVAL_RE.search(name)
    return int(m.group(1)) if m else None

def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Parse/clean fields
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True)
    df = df.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc")

    # CPU %
    if df["cpu_pct"].dtype == object:
        df["cpu_pct"] = df["cpu_pct"].astype(str).str.replace("%", "", regex=False)
    df["cpu_pct"] = pd.to_numeric(df["cpu_pct"], errors="coerce").clip(lower=0)

    # Memory
    if df["mem_gib"].dtype == object:
        df["mem_gib"] = df["mem_gib"].astype(str).str.replace("%", "", regex=False)
    df["mem_gib"] = pd.to_numeric(df["mem_gib"], errors="coerce").clip(lower=0)

    # # Memory %
    # if "mem_pct" in df and not df["mem_pct"].isna().all():
    #     if df["mem_pct"].dtype == object:
    #         df["mem_pct"] = df["mem_pct"].astype(str).str.replace("%", "", regex=False)
    #     df["mem_pct"] = pd.to_numeric(df["mem_pct"], errors="coerce")
    # else:
    #     usage = pd.to_numeric(df.get("mem_usage_bytes", 0), errors="coerce")
    #     limit = pd.to_numeric(df.get("mem_limit_bytes", 0), errors="coerce")
    #     # avoid inf by masking zero/neg limits
    #     limit_safe = limit.where(limit > 0, pd.NA)
    #     df["mem_pct"] = ((usage / limit_safe) * 100).astype(float)
    # df["mem_pct"] = df["mem_pct"].fillna(0).clip(lower=0)

    return df

def compute_grid(n: int, max_cols: int):
    ncols = min(max_cols, max(1, n))
    nrows = (n + ncols - 1) // ncols
    return nrows, ncols

def main():
    if len(sys.argv) < 3:
        print("Usage: python facet_metrics.py <data_dir> <dataset> [out_path] [ncols] [figW,figH]")
        sys.exit(1)

    data_dir = Path(sys.argv[1])
    dataset  = sys.argv[2]
    syspertype = sys.argv[3]
    if syspertype == "witness":
        container_name = "utility-gen-witness"
    else:
        container_name = "utility-prover"
    out_path = Path(sys.argv[4]) / f"{dataset}_{syspertype}_facet.pdf"
    grid_cols_arg = int(sys.argv[5]) if len(sys.argv) >= 6 else 3
    if len(sys.argv) >= 6:
        W, H = (float(x) for x in sys.argv[5].split(","))
    else:
        W, H = 30.0, 10.0

    files = sorted(
        (p for p in data_dir.glob(f"utility_system_metrics_dval*.csv")),
        key=lambda p: extract_dval(p.name) if extract_dval(p.name) is not None else 10**9
    )
    files = [f for f in files if extract_dval(f.name) is not None]

    if not files:
        raise SystemExit(f"No matching files in {data_dir} for dataset '{dataset}'.")

    # Load each file; x-limits will be per-subplot (no global sync)
    series = [(extract_dval(f.name), load_csv(f)) for f in files]

    n = len(series)
    nrows, ncols = compute_grid(n, grid_cols_arg)

    # Figure with a dedicated legend row
    fig = plt.figure(figsize=(W, H + 1.2), constrained_layout=False)
    gs  = GridSpec(nrows=2, ncols=1, figure=fig, height_ratios=[20, 2.8], hspace=0.25)
    grid = gs[0].subgridspec(nrows, ncols, wspace=0.05, hspace=0.25)

    for i, (dval, df) in enumerate(series):
        df = df[df["container"]==container_name]
        # Convert timestamp → elapsed minutes (relative to first row in this file)
        t0 = df["timestamp_utc"].min()
        df["elapsed_min"] = (df["timestamp_utc"] - t0).dt.total_seconds() / 60.0

        r, c = divmod(i, ncols)
        ax = fig.add_subplot(grid[r, c])

        ## Left y: CPU%
        ax.plot(df["elapsed_min"], df["cpu_pct"], lw=1.8, color=CPU_COLOR)
        ax.set_ylabel("CPU (%)")
        ax.set_ylim(0, 1700)
        #ax.set_yscale("log")

        # Right y: Memory%
        ax2 = ax.twinx()
        ax2.plot(df["elapsed_min"], df["mem_gib"], lw=1.8, color=MEM_COLOR)
        ax2.set_ylabel("Memory (GB)")
        if container_name == "utility-gen-witness":
            ax2.set_ylim(0.2, 0.6)
        else:
            ax2.set_ylim(0, 60)
        ax.set_title(f"D = {dval}")
        ax.set_xlabel("Elapsed Time (minutes)")
        #
        #
        #
        # # Time axis formatting (per-plot tmin/tmax)
        # ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        # ax.xaxis.set_major_formatter(mdates.DateFormatter("%M:%S"))
        # for lbl in ax.get_xticklabels():
        #     lbl.set_rotation(90); lbl.set_ha("right")

        # Hide left y-ticks/labels on non-left columns to declutter
        if c != 0:
            ax.set_ylabel("")
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
        if c != ncols-1:
            ax2.set_ylabel("")
            ax2.tick_params(axis="y", which="both", right=False, labelright=False)

        # Only show x tick labels on bottom row
        if r != nrows - 1:
            ax.tick_params(axis="x", which="both", labelbottom=False)

    # Optional: shared suptitle
    fig.suptitle(f"CPU% vs Memory (GB) for {dataset.upper()} dataset", y=0.98)

    # Central legend (bottom row)
    legend_ax = fig.add_subplot(gs[1, 0])
    legend_ax.axis("off")
    handles = [
        Line2D([], [], color=CPU_COLOR, lw=2, label="CPU (%)"),
        Line2D([], [], color=MEM_COLOR, lw=2, label="Memory (%)"),
    ]
    legend_ax.legend(
        handles, ["CPU (%)", "Memory (GB)"],
        loc="center", ncol=2, frameon=False,
        handlelength=2.0, handletextpad=0.8, borderaxespad=0.0
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")

if __name__ == "__main__":
    main()
