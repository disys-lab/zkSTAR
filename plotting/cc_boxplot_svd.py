import json, re, os, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

import yaml                      # NEW
from datetime import timedelta   # NEW

mode = "svd"
filename ="svd"


root_dir  = Path(sys.argv[1])
output_dir = Path(sys.argv[2])
dvals     = [2, 8, 16, 32]                    # DVAL folders
json_name = f"{filename}_check_files.json"            # inside each run dir
time_pat  = re.compile(r"^\d{14}")            # YYYYMMDDHHMMSS prefix

yaml_path = root_dir / Path("exp_config.yaml")       # P1_test_statistic_trends_ZKP.yaml
with yaml_path.open() as f:
    cfg = yaml.safe_load(f)

sim_start = pd.to_datetime(cfg["start_time"])
attack_start = pd.to_datetime(cfg["attack_start_time"])
#attack_end   = attack_start + timedelta(seconds=int(cfg["attack_duration"])+60)
sim_end = sim_start + timedelta(seconds=int(cfg["duration"]))
attack_end = sim_end
records = []
csv_ts_list = []

duration = int(cfg["duration"])
for s in range(duration - 64):
    csv_ts_list.append(sim_start + timedelta(seconds=(s + 1) * 64))



for dval in dvals:

    dval_dir = root_dir / f"{dval}"
    if not dval_dir.exists():
        raise FileNotFoundError(f"{dval_dir} not found")

    # Each immediate sub‑folder whose name starts with a timestamp
    run_dirs = [p for p in dval_dir.iterdir()
                if p.is_dir() and time_pat.match(p.name)
                and (p / json_name).exists()]

    if not run_dirs:
        raise FileNotFoundError(f"No run dirs with {json_name} in {dval_dir}")

    # You may have more than one run directory per DVAL; include them all
    for run_dir in sorted(run_dirs, key=lambda p: p.name):
        with (run_dir / json_name).open() as f:
            raw = json.load(f)

        # Keep (iteration, diff_to_thresh) in *iteration‑key* order
        for iter_key in sorted(raw, key=int):
            fields  = raw[iter_key]
            diffs   = [float(x) for x in fields[f"{mode}_diff"]]
            thresh  = [float(x) for x in fields[f"{mode}_threshold"]]
            for d, t in zip(diffs, thresh):
                if int(iter_key)%64 ==0:
                    records.append({
                        "iteration": int(iter_key),
                        "dval": dval,
                        "diff_to_thresh": d/t,
                    })

df = pd.DataFrame(records)
if df.empty:
    raise RuntimeError("No data loaded from JSON files.")

iter_list = sorted(df["iteration"].unique())            # e.g. [0,1,2,...]
if len(iter_list) > len(csv_ts_list):
    raise ValueError(f"Only {len(csv_ts_list)} CSV timestamps for "
                     f"{len(iter_list)} iterations; need more timestamps.")

iter_to_ts = {it: csv_ts_list[i] for i, it in enumerate(iter_list)}
df["ts_label"] = df["iteration"].map(iter_to_ts)

plt.rcParams.update({
        'font.size': 54,  # Base font size
        'axes.titlesize': 36,  # Title font size
        'axes.labelsize': 36,  # Axis label font size
        'xtick.labelsize': 36,  # X-axis tick label font
        'ytick.labelsize': 36,  # Y-axis tick label font
        'legend.fontsize': 54,  # Legend font size
        'figure.titlesize': 40  # Figure title size
    })


fig, ax  = plt.subplots(figsize=(14, 12))
width    = 0.15
offset   = {2: -1.5*width, 8: -0.5*width, 16: 0.5*width, 32: 1.5*width}
palette  = {2: "#8da0cb", 8: "#66c2a5", 16: "#fc8d62", 32: "#e78ac3"}

tick_ts  = [iter_to_ts[it] for it in iter_list]         # in iteration order

for dval in dvals:
    series_per_tick = [
        df.query("iteration == @it and dval == @dval")["diff_to_thresh"]
        for it in iter_list
    ]
    positions = [i + offset[dval] for i in range(len(iter_list))]
    bp = ax.boxplot(series_per_tick,
                    positions=positions,
                    widths=width,
                    patch_artist=True,
                    manage_ticks=False)
    for box in bp["boxes"]:
        box.set_facecolor(palette[dval])
    for median in bp["medians"]:
        median.set_color("black")


attack_idx = [i for i, ts in enumerate(tick_ts) if attack_start <= ts <= attack_end]


             # behind the boxes

# X‑axis: pretty‑printed timestamps from CSV
ax.set_xticks(range(len(tick_ts)))
ax.set_xticklabels([ts.strftime("%H:%M:%S") for ts in tick_ts],
                   rotation=90, ha="center")

ax.set_xlabel("Timestamps")
ax.set_ylabel("Relative Error")
ax.set_title("SVD Compute Check (PSF=12)")
ax.set_ylim(0,1.5)

handles = [plt.Line2D([], [], marker="s", linestyle="",
                      markersize=10, color=palette[d])
           for d in dvals]
#ax.legend(handles, [f"DVAL={d}" for d in dvals], title="Group")


# broaden the band half a tick on each side so it covers the boxes
ax.axvspan(attack_idx[0] - 0.5,
           attack_idx[-1] + 0.5,
           color="red",
           alpha=0.05,
           zorder=0)

# --- create a dummy artist for the legend
from matplotlib.patches import Patch

attack_patch = Patch(facecolor="red", alpha=0.05, label="Attack window")

# Append to existing legend handles (for DVAL groups)
# handles, labels were created earlier for the DVAL squares
handles.append(attack_patch)
labels = [f"DVAL={d}" for d in dvals] + ["Attack Window"]
#ax.legend(handles, labels, title="Group")


plt.tight_layout()

filename = os.path.join(output_dir, f"{mode}_cc_scale12.pdf")
plt.savefig(filename, dpi=300, bbox_inches='tight')
plt.close()

fig_leg = plt.figure(figsize=(60, 2))
ax=fig_leg.add_subplot(111)
ax.axis("off")
ax.legend(handles,labels,
    loc='center',
    bbox_to_anchor=(0.5, 0.5),  # center it below the plot
    ncol=5,  # number of columns in the legend
    frameon=False
)
fig_leg.tight_layout()
legend_filename = os.path.join(output_dir, f"{mode}_cc_scale12_legend.pdf")
fig_leg.savefig(legend_filename)