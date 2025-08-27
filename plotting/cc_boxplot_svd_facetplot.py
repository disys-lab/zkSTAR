from pathlib import Path
import os, sys, re, json, yaml
from datetime import timedelta
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch


# ---------------- shared config ----------------
dvals    = [2, 8, 16, 32]
json_key = lambda mode: (f"{mode}_diff", f"{mode}_threshold")
time_pat = re.compile(r"^\d{14}")  # YYYYMMDDHHMMSS
palette  = {2: "#8da0cb", 8: "#66c2a5", 16: "#fc8d62", 32: "#e78ac3"}
width    = 0.15
offset   = {2: -1.5*width, 8: -0.5*width, 16: 0.5*width, 32: 1.5*width}

plt.rcParams.update({
    'font.size': 54,
    'axes.titlesize': 36,
    'axes.labelsize': 36,
    'xtick.labelsize': 36,
    'ytick.labelsize': 36,
    'legend.fontsize': 36,
    'figure.titlesize': 36
})

def load_one_dataset(data_root_dir: Path, dataset: str, filename: str, mode: str):
    """
    Build dataframe for one dataset and compute: iter_list, tick_ts, attack window index range.
    Returns: (df, iter_list, tick_ts, attack_idx)
    """
    root_dir = data_root_dir / f"{dataset}/multirun/cc_scale12"

    yaml_path = root_dir / "exp_config.yaml"
    with yaml_path.open() as f:
        cfg = yaml.safe_load(f)

    sim_start    = pd.to_datetime(cfg["start_time"])
    attack_start = pd.to_datetime(cfg["attack_start_time"])
    sim_end      = sim_start + timedelta(seconds=int(cfg["duration"]))
    attack_end   = sim_end

    # csv_ts_list in 64s strides (like your code)
    duration = int(cfg["duration"])
    csv_ts_list = [sim_start + timedelta(seconds=(s + 1) * 64) for s in range(duration - 64)]

    records = []
    diff_key, thr_key = json_key(mode)

    for dval in dvals:
        dval_dir = root_dir / f"{dval}"
        if not dval_dir.exists():
            raise FileNotFoundError(f"{dval_dir} not found")

        run_dirs = [
            p for p in dval_dir.iterdir()
            if p.is_dir() and time_pat.match(p.name) and (p / f"{filename}_check_files.json").exists()
        ]
        if not run_dirs:
            raise FileNotFoundError(f"No run dirs with {filename}_check_files.json in {dval_dir}")

        for run_dir in sorted(run_dirs, key=lambda p: p.name):
            with (run_dir / f"{filename}_check_files.json").open() as f:
                raw = json.load(f)
            for iter_key in sorted(raw, key=int):
                fields = raw[iter_key]
                diffs  = [float(x) for x in fields[diff_key]]
                thr    = [float(x) for x in fields[thr_key]]
                for d, t in zip(diffs, thr):
                    if int(iter_key) % 64 == 0:
                        records.append({
                            "dataset": dataset,
                            "iteration": int(iter_key),
                            "dval": dval,
                            "diff_to_thresh": d / t,
                        })

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"No data loaded for dataset={dataset}")

    iter_list = sorted(df["iteration"].unique())
    if len(csv_ts_list) < len(iter_list):
        raise ValueError(f"[{dataset}] Only {len(csv_ts_list)} CSV timestamps for {len(iter_list)} iterations.")

    iter_to_ts = {it: csv_ts_list[i] for i, it in enumerate(iter_list)}
    df["ts_label"] = df["iteration"].map(iter_to_ts)

    tick_ts = [iter_to_ts[it] for it in iter_list]
    attack_idx = [i for i, ts in enumerate(tick_ts) if attack_start <= ts <= attack_end]
    return df, iter_list, tick_ts, attack_idx

# ---------------- load both datasets ----------------
data_root_dir = Path(sys.argv[1])
output_dir    = Path(sys.argv[2])
filename      = "svd"      # base JSON name prefix
mode          = "svd"      # e.g., "prediction" or "hypothesis"

datasets = ["p1_five_dict", "ps_attack"]  # the two facets
loaded   = []

for ds in datasets:
    df, iter_list, tick_ts, attack_idx = load_one_dataset(data_root_dir, ds, filename, mode)
    if ds == "p1_five_dict":
        name = "HAI"
    else:
        name = "ORNL-PS"
    loaded.append({"name": name, "df": df, "iter_list": iter_list, "tick_ts": tick_ts, "attack_idx": attack_idx})

# ---------------- facet plot (two columns, shared y) + embedded legend ----------------
nfacets = len(loaded)

fig = plt.figure(figsize=(28, 18), constrained_layout=False)
gs = GridSpec(
    nrows=2, ncols=nfacets, figure=fig,
    height_ratios=[18, 5],  # reserve space for legend row
    hspace=0.7, wspace=0.05
)

# Create facet axes with shared y
axs = []
for i in range(nfacets):
    if i == 0:
        ax = fig.add_subplot(gs[0, i])
    else:
        ax = fig.add_subplot(gs[0, i], sharey=axs[0])
    axs.append(ax)

# Legend handles (DVAL squares) + attack patch
handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=10, color=palette[d]) for d in dvals]
labels  = [f"DVAL={d}" for d in dvals]
attack_patch = Patch(facecolor="red", alpha=0.05, label="Attack Window")
handles.append(attack_patch)
labels.append("Attack Window")

# Plot each facet
for i, item in enumerate(loaded):
    ax        = axs[i]
    df        = item["df"]
    iter_list = item["iter_list"]
    tick_ts   = item["tick_ts"]
    attack_idx = item["attack_idx"]

    # grouped boxplots per tick, per DVAL
    for dval in dvals:
        series_per_tick = [
            df.query("iteration == @it and dval == @dval")["diff_to_thresh"]
            for it in iter_list
        ]
        positions = [idx + offset[dval] for idx in range(len(iter_list))]
        bp = ax.boxplot(series_per_tick, positions=positions, widths=width,
                        patch_artist=True, manage_ticks=False)
        for box in bp["boxes"]:
            box.set_facecolor(palette[dval])
        for median in bp["medians"]:
            median.set_color("black")

    ax.set_xticks(range(len(tick_ts)))
    ax.set_xticklabels([ts.strftime("%H:%M:%S") for ts in tick_ts], rotation=90, ha="center")
    ax.set_title(f"SVD Check for {item['name']} (PSF=12)")
    ax.set_xlabel("Timestamps")
    if i == 0:
        ax.set_ylabel("Relative Error")
    else:
        ax.set_ylabel("")
        ax.tick_params(axis='y', which='both', left=False, labelleft=False)

    ax.set_ylim(0, 1.5)

    if attack_idx:
        ax.axvspan(attack_idx[0] - 0.5, attack_idx[-1] + 0.5, color="red", alpha=0.05, zorder=0)

# Bottom row: legend spans all columns and stays attached to the figure
legend_ax = fig.add_subplot(gs[1, :])
legend_ax.axis("off")
legend_ax.legend(
    handles, labels,
    loc="center",
    ncol=len(handles),      # all on one line; change to e.g. 3 to wrap
    frameon=False,
    handlelength=1.2,
    handletextpad=0.6,
    borderaxespad=0.5
)

output_dir.mkdir(parents=True, exist_ok=True)
out_pdf = os.path.join(output_dir, f"{mode}_cc_scale12_facets.pdf")
fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
plt.close(fig)
