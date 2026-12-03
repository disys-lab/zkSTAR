import sys, os
import pandas as pd

# Emits the per-dataset proving key / verification key / proof size table,
# pooled over every configuration (all D, all PSF).
#
#   python key_size_table.py ../results/proof_sizes.csv [prooftype]
#
# prooftype is "all" (default, both circuits pooled), "prediction" or "hypothesis".
# With no prooftype argument all three tables are emitted.
#
# PK is reported in GB, VK in MB, PF in KB -- otherwise one row spans
# 15171.50 and 0.04 in the same units and reads badly in the paper.

proving_file_path = sys.argv[1]
requested = sys.argv[2] if len(sys.argv) > 2 else None

dataset_dict = {"p1_five_dict": "HAI", "ps_attack": "ORNL-PS"}

MB = 1024 * 1024
artifacts = {
    "pk": {"label": "PK", "unit": "GB", "div": 1024 * MB, "fmt": "{:.2f}"},
    "vk": {"label": "VK", "unit": "MB", "div": MB, "fmt": "{:.2f}"},
    "pf": {"label": "PF", "unit": "KB", "div": 1024, "fmt": "{:.2f}"},
}

megadf = pd.read_csv(proving_file_path, sep=None, engine="python",
                     names=["dataset", "experiment_type", "D", "PSF", "file", "prooftype", "filesize"],
                     header=0)


def emit(proof_type):
    df_type = megadf if proof_type == "all" else megadf[megadf["prooftype"] == proof_type]

    print(f"### prooftype={proof_type}", file=sys.stderr)
    print(f"{'dataset':<14} {'artifact':<4} {'n':>6} {'distinct':>9} {'mean':>12} {'std':>10} {'unit':>4}",
          file=sys.stderr)

    table = {}
    for dataset in dataset_dict.keys():
        table[dataset] = {}
        for artifact, cfg in artifacts.items():
            df = df_type[(df_type["dataset"] == dataset) & (df_type["file"] == artifact)]
            s = df["filesize"] / cfg["div"]
            std = s.std()
            # A single-valued population gives NaN from std(ddof=1) only when n==1;
            # with n>1 and no spread pandas returns exactly 0.0, which is meaningful here.
            table[dataset][artifact] = (s.mean(), 0.0 if pd.isna(std) else std, len(s))
            print(f"{dataset:<14} {artifact:<4} {len(s):>6} {df['filesize'].nunique():>9} "
                  f"{s.mean():>12.4f} {table[dataset][artifact][1]:>10.4f} {cfg['unit']:>4}",
                  file=sys.stderr)

    header = " & ".join(rf"\textbf{{{a['label']}}} ({a['unit']})" for a in artifacts.values())

    print()
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\begin{tabular}{|c|c|c|c|}")
    print(r"\hline")
    print(rf"\textbf{{Dataset}} & {header}\\")
    print(r"\hline")
    for dataset, label in dataset_dict.items():
        cells = []
        for artifact, cfg in artifacts.items():
            mean, std, _ = table[dataset][artifact]
            cells.append(cfg["fmt"].format(mean) + "(" + cfg["fmt"].format(std) + ")")
        print(f"{label} & " + " & ".join(cells) + r"\\")
    print(r"\hline")
    print(r"\end{tabular}")
    suffix = "" if proof_type == "all" else f" for the {proof_type} circuit"
    print(rf"\caption{{Proving key, verification key and proof sizes{suffix}, "
          r"pooled over all $D$ and PSF configurations (mean(std))}\label{tab:keysizes}")
    print(r"\end{table}")


for proof_type in ([requested] if requested else ["all", "prediction", "hypothesis"]):
    emit(proof_type)
