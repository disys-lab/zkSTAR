import sys, re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)
pd.options.mode.chained_assignment = None  # hide SettingWithCopyWarning
plt.rcParams.update({
    'font.size': 54,
    'axes.titlesize': 36,
    'axes.labelsize': 36,
    'xtick.labelsize': 36,
    'ytick.labelsize': 36,
    'legend.fontsize': 36,
    'figure.titlesize': 36
})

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

    # Memory %
    if "mem_pct" in df and not df["mem_pct"].isna().all():
        if df["mem_pct"].dtype == object:
            df["mem_pct"] = df["mem_pct"].astype(str).str.replace("%", "", regex=False)
        df["mem_pct"] = pd.to_numeric(df["mem_pct"], errors="coerce")
    else:
        usage = pd.to_numeric(df.get("mem_usage_bytes", 0), errors="coerce")
        limit = pd.to_numeric(df.get("mem_limit_bytes", 0), errors="coerce")
        # avoid inf by masking zero/neg limits
        limit_safe = limit.where(limit > 0, pd.NA)
        df["mem_pct"] = ((usage / limit_safe) * 100).astype(float)
    df["mem_pct"] = df["mem_pct"].fillna(0).clip(lower=0)

    return df


def main():
    if len(sys.argv) < 3:
        print("Usage: python facet_metrics.py <data_dir> <dataset> [out_path] [ncols] [figW,figH]")
        sys.exit(1)

    data_dir = Path(sys.argv[1])
    dataset  = sys.argv[2]


    files = sorted(
        (p for p in data_dir.glob(f"utility_system_metrics_dval*.csv")),
        key=lambda p: extract_dval(p.name) if extract_dval(p.name) is not None else 10**9
    )
    files = [f for f in files if extract_dval(f.name) is not None]
    if not files:
        raise SystemExit(f"No matching files in {data_dir} for dataset '{dataset}'.")

    # Load each file; x-limits will be per-subplot (no global sync)
    series = [(extract_dval(f.name), load_csv(f)) for f in files]
    dflist = []
    for i, (dval, df) in enumerate(series):
        df = df[df["container"]=="utility-prover"]

        # Convert timestamp → elapsed minutes (relative to first row in this file)
        t0 = df["timestamp_utc"].min()
        df["elapsed_min"] = (df["timestamp_utc"] - t0).dt.total_seconds() / 60.0
        df["D"] = dval

        dflist.append(df)

        mean_cpu_pct = df["cpu_pct"].mean()
        std_dev_cpu_pct = df["cpu_pct"].std()

        mean_mem = df["mem_gib"].mean()
        std_dev_mem = df["mem_gib"].std()

        print(f"{dataset}&\t{dval}&\t{mean_cpu_pct:.3f}({std_dev_cpu_pct:.3f})&\t{mean_mem:.3f}({std_dev_mem:.3f})")

    out_df = pd.concat(dflist, ignore_index=True)  # vertical concat





if __name__ == "__main__":
    main()