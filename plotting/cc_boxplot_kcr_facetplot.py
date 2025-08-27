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
mode = "kalman"
filename="kcr"
INTERVAL=64
TS_SKIP_LEN=32
def load_one_dataset(data_root_dir: Path, dataset: str, filename: str, mode: str):
    """
    Build dataframe for one dataset and compute: iter_list, tick_ts, attack window index range.
    Returns: (df, iter_list, tick_ts, attack_idx)
    """

    root_dir = data_root_dir / f"{dataset}/multirun/cc_scale12"
    yaml_path = root_dir / Path("exp_config.yaml")  # P1_test_statistic_trends_ZKP.yaml
    json_name = f"{filename}_check_files.json"

    with yaml_path.open() as f:
        cfg = yaml.safe_load(f)

    sim_start = pd.to_datetime(cfg["start_time"])
    attack_start = pd.to_datetime(cfg["attack_start_time"])

    if dataset == "ps_attack":
        nonce = 4
        sim_end = sim_start + timedelta(seconds=int(cfg["duration"]))
        broad_end = INTERVAL
    else:
        nonce = 0
        # attack_end = attack_start + timedelta(seconds=int(cfg["attack_duration"]) + INTERVAL)
        sim_end = sim_start + timedelta(seconds=int(cfg["duration"]))
        broad_end = 10
    attack_end = sim_end
    records = []
    csv_ts_list = []

    for dval in dvals:

        dval_dir = root_dir / f"{dval}"
        if not dval_dir.exists():
            raise FileNotFoundError(f"{dval_dir} not found")

        run_dirs = [p for p in dval_dir.iterdir()
                    if p.is_dir() and time_pat.match(p.name)
                    and (p / json_name).exists()]

        if not run_dirs:
            raise FileNotFoundError(f"No run dirs with {json_name} in {dval_dir}")

        for run_dir in sorted(run_dirs, key=lambda p: p.name):
            with (run_dir / json_name).open() as f:
                raw = json.load(f)

            # Keep (iteration, diff_to_thresh) in *iteration‑key* order
            for iter_key in sorted(raw, key=int):
                fields = raw[iter_key]
                diffs = [float(x) for x in fields[f"{mode}_diff"]]
                thresh = [float(x) for x in fields[f"{mode}_threshold"]]
                records_len = len(diffs)
                diffs = diffs[:records_len - nonce]
                thresh = thresh[:records_len - nonce]

                for d, t in zip(diffs, thresh):
                    records.append({
                        "iteration": int(iter_key),
                        "dval": dval,
                        "diff_to_thresh": (d + 1e-6) / t,
                    })
    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No data loaded from JSON files.")

    iter_list = sorted(df["iteration"].unique())  # e.g. [0,1,2,...]

    duration = int(cfg["duration"])
    for s in range(duration):
        if s != 0 and s % INTERVAL == 0:
            csv_ts_list.append(sim_start + timedelta(seconds=(s)))
        else:
            csv_ts_list.append("-")

    iter_to_ts = {it: csv_ts_list[i] for i, it in enumerate(iter_list)}

    tick_ts = []
    tick_positions = []
    tick_labels = []

    for i, it in enumerate(iter_list):
        # print(i,it,csv_ts_list[it])
        if it != 0 and it % INTERVAL == 0:
            ts = csv_ts_list[it]
            # print(it,ts)
            tick_ts.append(ts)
            tick_positions.append(it)
            tick_labels.append(ts.strftime("%H:%M:%S"))

    attack_idx = [(i + 1) * INTERVAL - 0.5 * INTERVAL for i, ts in enumerate(tick_ts) if
                  attack_start <= ts <= attack_end]

    return df, iter_list, tick_ts, attack_idx, tick_positions

# ---------------- load both datasets ----------------
data_root_dir = Path(sys.argv[1])
output_dir    = Path(sys.argv[2])


datasets = ["p1_five_dict", "ps_attack"]  # the two facets
loaded   = []

for ds in datasets:
    df, iter_list, tick_ts, attack_idx,tick_positions = load_one_dataset(data_root_dir, ds, filename, mode)
    name = "HAI" if ds == "p1_five_dict" else "ORNL-PS"
    loaded.append({"name": name, "df": df, "iter_list": iter_list, "tick_ts": tick_ts, "attack_idx": attack_idx,"tick_positions":tick_positions})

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
it_end=600
# Plot each facet
for i, item in enumerate(loaded):
    ax         = axs[i]
    df         = item["df"]
    iter_list  = item["iter_list"]
    tick_ts    = item["tick_ts"]
    attack_idx = item["attack_idx"]
    tick_positions = item["tick_positions"]

    # grouped boxplots per tick, per DVAL
    for dval in dvals:
        positions = [i + offset[dval] for i in iter_list]  # offset per DVAL
        # means = []
        for it in iter_list:
            if (it % TS_SKIP_LEN == 0 or it <= dval) and it <= it_end:
                values = df.query("iteration == @it and dval == @dval")["diff_to_thresh"]
                # means.append(values.mean())
                x = [it + offset[dval]] * len(values)  # offset each group horizontally
                ax.scatter(x,
                           values,
                           color=palette[dval],
                           alpha=0.75,
                           s=100,
                           label=f"DVAL={dval}" if it == iter_list[0] else None)  # avoid duplicate legend entries

    # x axis ticks/labels

    ax.set_xticks(tick_positions)
    ax.set_xticklabels([ts.strftime("%H:%M:%S") for ts in tick_ts], rotation=90, ha="center")

    # titles/labels per facet
    ax.set_title(f"Kalman Check for {item['name']} (PSF=12)")
    ax.set_xlabel("Timestamps")
    if i == 0:
        ax.set_ylabel("Relative Error")
    else:
        ax.set_ylabel("")
        ax.tick_params(axis='y', which='both', left=False, labelleft=False)

    # kalman scale tends to be small → log scale + sensible bounds
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1.0)

    # attack shading per facet (if present)
    if attack_idx:
        ax.axvspan(attack_idx[0] - 0.5,
                   attack_idx[-1] + 0.5,
                   color="red", alpha=0.05, zorder=0)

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
