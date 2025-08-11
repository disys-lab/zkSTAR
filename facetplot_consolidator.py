from result_consolidator import process_csv_files, plotScaleValueComparison_facet_lines
import sys, os
import pandas as pd


dataset = sys.argv[1]
metric = sys.argv[2]
title = sys.argv[3]
ROOT_DIR = sys.argv[4]
OUTPUT_DIR = sys.argv[5]
tag_name = sys.argv[6]
os.makedirs(OUTPUT_DIR, exist_ok=True)

attack_config = {f"any_attack_indices": {
                                            "start": 2,
                                            "end": 8
                                        },
                f"P1_attack_indices": {
                                            "start": 3,
                                            "end": 8
                                        }}


if dataset == "ps_attack":
    file_name="any"
else:
    file_name = "P1"

if metric == "D":
    case_list = ["8","10","12"]
    antimetric="PSF"

else:
    case_list = ["1","8","16"]
    antimetric="D"



def consolidated_facetplot():
    aggregated_df_nonzkp = None
    aggregated_df_zkp = None
    for case in case_list:
        data_dir = os.path.join(ROOT_DIR,f"{tag_name}{case}")
        output_dir = os.path.join(OUTPUT_DIR, f"{tag_name}{case}")
        consolidated_df = process_csv_files(data_dir, output_dir, file_name)

        consolidated_df["test_stat_zkp"][antimetric] = int(case)
        consolidated_df["test_stat_zkp"][f"{antimetric}_value"] = consolidated_df["test_stat_zkp"][antimetric].apply(lambda x: f"{antimetric}={case}")

        aggregated_df_nonzkp = consolidated_df["test_stat_nonzkp"]

        if aggregated_df_zkp is not None:
            aggregated_df_zkp = pd.concat([aggregated_df_zkp,consolidated_df["test_stat_zkp"]],axis=0,ignore_index=True)
        else:
            aggregated_df_zkp = consolidated_df["test_stat_zkp"]


    attack_start = attack_config[f"{file_name}_attack_indices"]["start"]
    attack_end = attack_config[f"{file_name}_attack_indices"]["end"]
    plotScaleValueComparison_facet_lines(ROOT_DIR, OUTPUT_DIR, f"{dataset}_{tag_name}", aggregated_df_nonzkp,
                                         aggregated_df_zkp, title, scale_plots=metric,
                                         attack_start_index=attack_start, attack_end_index=attack_end,antimetric=antimetric)

consolidated_facetplot()