import sys, os
import pandas as pd

# Emits the "Temporal Consistency Witness Size with Varying D" table.
#
#   python proof_size_table.py ../results/proof_sizes.csv
#
# Witness column  -> file == "witness"
# Circuit column  -> file == "compiled"
#
# Sizes are MiB (1024*1024), matching proof_size_statistics.py.

proving_file_path = sys.argv[1]

dataset_dict = {"p1_five_dict": "HAI", "ps_attack": "ORNL-PS"}
dval_list = [1, 4, 8, 16, 32]
proof_type = "prediction"

# scale_DVAL1 was submitted with D_VAL=16, so its proof directory holds both the
# genuine D=1 artifacts and the mislabelled D=16 ones. The contaminant is byte
# identical to the dval_scale D=16 artifacts, so drop anything that lands within
# CONTAMINANT_TOL of that reference. Every drop is reported on stderr.
CONTAMINANT_D = 16
CONTAMINANT_TOL = 0.02

megadf = pd.read_csv(proving_file_path, sep=None, engine="python",
                     names=["dataset", "experiment_type", "D", "PSF", "file", "prooftype", "filesize"],
                     header=0)
megadf["filesize"] = megadf["filesize"] / (1024 * 1024)
megadf = megadf[megadf["prooftype"] == proof_type]


def reference_size(dataset, artifact, D):
    """Mean size from the clean dval_scale family, used as the contaminant signature."""
    df = megadf[(megadf["dataset"] == dataset) &
                (megadf["experiment_type"] == "dval_scale") &
                (megadf["file"] == artifact) &
                (megadf["D"] == D)]
    return df["filesize"].mean() if not df.empty else None


def sizes_for(dataset, artifact, D):
    df = megadf[(megadf["dataset"] == dataset) &
                (megadf["file"] == artifact) &
                (megadf["D"] == D)]

    if D == CONTAMINANT_D:
        return df["filesize"]

    ref = reference_size(dataset, artifact, CONTAMINANT_D)
    if ref is None:
        return df["filesize"]

    bad = (df["filesize"] - ref).abs() <= CONTAMINANT_TOL * ref
    if bad.any():
        print(f"  [drop] {dataset}/{artifact}/D={D}: {bad.sum()} of {len(df)} rows "
              f"match the D={CONTAMINANT_D} signature ({ref:.4f} MB)", file=sys.stderr)
    return df.loc[~bad, "filesize"]


def stats(dataset, artifact, D):
    s = sizes_for(dataset, artifact, D)
    if s.empty:
        return None, None, 0
    return s.mean(), s.std(), len(s)


print("Dropped rows:", file=sys.stderr)
table = {}
for D in dval_list:
    table[D] = {}
    for dataset in dataset_dict.keys():
        for artifact in ("witness", "compiled"):
            table[D][(dataset, artifact)] = stats(dataset, artifact, D)

print()
print(f"{'D':>4}  {'dataset':<14} {'artifact':<9} {'n':>6} {'mean(MB)':>10} {'std(MB)':>10}")
for D in dval_list:
    for dataset in dataset_dict.keys():
        for artifact in ("witness", "compiled"):
            mean, std, n = table[D][(dataset, artifact)]
            if mean is None:
                print(f"{D:>4}  {dataset:<14} {artifact:<9} {'-':>6} {'-':>10} {'-':>10}")
            else:
                print(f"{D:>4}  {dataset:<14} {artifact:<9} {n:>6} {mean:>10.4f} {std:>10.4f}")

print()
print(r"\begin{table}[t]")
print(r"\centering")
print(r"\begin{tabular}{|c|c|c|c|c|}")
print(r"\hline")
print(r"\textbf{D} & \multicolumn{2}{c|}{\textbf{HAI} } & \multicolumn{2}{c|}{\textbf{ORNL-PS}} \\")
print(r"\cline{2-5}")
print(r"\textbf{Value}& Witness & Circuit & Witness & Circuit\\")
print(r"\hline")

for D in dval_list:
    cells = []
    for dataset in dataset_dict.keys():
        w_mean, w_std, _ = table[D][(dataset, "witness")]
        c_mean, _, _ = table[D][(dataset, "compiled")]
        cells.append("--" if w_mean is None else f"{w_mean:.3f}({w_std:.3f})")
        cells.append("--" if c_mean is None else f"{c_mean:.2f}")
    print(f"{D:<2} & " + " & ".join(cells) + r"\\")

print(r"\hline")
print(r"\end{tabular}")
print(r"\caption{Temporal Consistency Witness Size with Varying D (mean(std) in MB)}\label{tab:tcws}")
print(r"\end{table}")
