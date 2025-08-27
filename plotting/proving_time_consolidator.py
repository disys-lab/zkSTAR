from result_consolidator import process_csv_files, plotScaleValueComparison_facet_lines
import sys, os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


dataset = sys.argv[1]
ROOT_DIR = sys.argv[2]
OUTPUT_DIR = sys.argv[3]
os.makedirs(OUTPUT_DIR, exist_ok=True)

if dataset == "ps_attack":
    file_name="any"
else:
    file_name = "P1"


metric_dict = {
                "D":{"tag_name":"dval_scale","case_list":["8","10","12"], "antimetric": "PSF"},
                "PSF":{"tag_name":"scale_DVAL","case_list":["1","8","16"], "antimetric": "D"}
              }

def consolidated_prooftimes(tag_name=None,case_list=None,metric=None,antimetric=None,aggregated_df=None):
    for case in case_list:
        data_dir = os.path.join(ROOT_DIR,f"{tag_name}{case}")
        output_dir = os.path.join(OUTPUT_DIR, f"{tag_name}{case}")
        consolidated_df = process_csv_files(data_dir, output_dir, file_name,write_result=False)
        pred_prove_df = consolidated_df["pred_prove"]
        prove_df = consolidated_df["prove"]
        pred_setup_df = consolidated_df["pred_setup"]
        setup_df = consolidated_df["setup"]
        #merged_df()
        merged_df = pd.merge(pred_prove_df, prove_df, on='scale_value', how='inner', suffixes=("_pred","_hyp"))

        merged_df[metric] = merged_df['scale_value'].astype(int)
        merged_df[f'{metric}_value'] = merged_df[metric].apply(lambda x: f'{metric}={x}')

        merged_df[antimetric] = int(case)
        merged_df[f"{antimetric}_value"] = merged_df[antimetric].apply(lambda x: f"{antimetric}={case}")

        if aggregated_df is not None:
            aggregated_df = pd.concat([aggregated_df,merged_df],axis=0,ignore_index=True)
        else:
            aggregated_df = merged_df

    return aggregated_df

def consolidated_setuptimes(tag_name=None,case_list=None,metric=None,antimetric=None,aggregated_df=None):
    for case in case_list:
        data_dir = os.path.join(ROOT_DIR,f"{tag_name}{case}")
        output_dir = os.path.join(OUTPUT_DIR, f"{tag_name}{case}")
        consolidated_df = process_csv_files(data_dir, output_dir, file_name,write_result=False)
        pred_setup_df = consolidated_df["pred_setup"]
        setup_df = consolidated_df["setup"]
        merged_df = pd.merge(pred_setup_df, setup_df, on='scale_value', how='inner', suffixes=("_pred","_hyp"))
        #["model_export_time", "settings_generation_time", "compile_circuit_time", "circuit_setup_time"]
        merged_df["total_model_export_time"] = merged_df["model_export_time_pred"] + merged_df["model_export_time_hyp"]
        merged_df["total_settings_generation_time"] = merged_df["settings_generation_time_pred"] + merged_df["settings_generation_time_hyp"]
        merged_df["total_compile_circuit_time"] = merged_df["compile_circuit_time_pred"] + merged_df["compile_circuit_time_hyp"]
        merged_df["total_circuit_setup_time"] = merged_df["circuit_setup_time_pred"] + merged_df["circuit_setup_time_hyp"]

        merged_df[metric] = merged_df['scale_value'].astype(int)
        merged_df[f'{metric}_value'] = merged_df[metric].apply(lambda x: f'{metric}={x}')

        merged_df[antimetric] = int(case)
        merged_df[f"{antimetric}_value"] = merged_df[antimetric].apply(lambda x: f"{antimetric}={case}")

        if aggregated_df is not None:
            aggregated_df = pd.concat([aggregated_df,merged_df],axis=0,ignore_index=True)
        else:
            aggregated_df = merged_df

    return aggregated_df


aggregated_df = None
for metric in metric_dict.keys():
    aggregated_df = consolidated_prooftimes(
                                                metric=metric,
                                                antimetric=metric_dict[metric]["antimetric"],
                                                tag_name=metric_dict[metric]["tag_name"],
                                                case_list=metric_dict[metric]["case_list"],
                                                aggregated_df=aggregated_df
                                            )


dval_list = [1,4,8,16]
psf_list = [8,10,12]
header_str = "PSF \t&\t HT \t &\t"+"\t&\t".join(map(str,dval_list))
print(header_str)
for PSF in psf_list:

    df = aggregated_df[(aggregated_df["PSF"] == PSF)]
    psf_mean = df["proving_time_hyp"].mean()
    psf_var = df["proving_time_hyp"].var()

    row_string = f"{PSF}\t&\t{psf_mean:.2f}({psf_var:.2f})\t &"
    mean_base = 0
    for D in dval_list:


        df = aggregated_df[(aggregated_df["D"]==D) & (aggregated_df["PSF"]==PSF)]
        mean = df["proving_time_pred"].mean()
        var = df["proving_time_pred"].std()
        row_string = row_string + f"{mean:.2f}({var:.2f})\t & \t"
        if D == 1:
            mean_base = mean*600
            speedup = 1
        else:
            speedup = mean_base/(600/D*mean)
        row_string = row_string + f"{mean:.2f}({var:.2f})\t & {speedup:.2f} & \t"
    print(row_string)


aggregated_df = None
for metric in metric_dict.keys():
    aggregated_df = consolidated_setuptimes(
                                                metric=metric,
                                                antimetric=metric_dict[metric]["antimetric"],
                                                tag_name=metric_dict[metric]["tag_name"],
                                                case_list=metric_dict[metric]["case_list"],
                                                aggregated_df=aggregated_df
                                            )

quantity_list = ["model_export_time", "settings_generation_time", "compile_circuit_time", "circuit_setup_time"]
dval_list = [1,4,8,16]
psf_list = [8,10,12]
quantity_labels =["Model Export", "Settings Generation", "Circuit Compilation", "Circuit Setup"]
header_str = "Category \t&\t "+"\t&\t".join(map(str,dval_list))
print(dataset)
print(header_str)
for i,quantity in enumerate(quantity_list):
    row_label = quantity_labels[i]
    row_string = f"{row_label}\t&\t"
    for D in dval_list:
        df = aggregated_df[(aggregated_df["D"]==D)]
        mean_total_quantity_value = df[f"total_{quantity}"].mean()
        row_string = row_string + f"{mean_total_quantity_value:.2f}\t & \t"
    print(row_string)

#["model_export_time", "settings_generation_time", "compile_circuit_time", "circuit_setup_time"]

# width    = 0.15
# offset   = {8: -0.5*width, 10: 0*width, 12: 0.5*width,} #16: 1.5*width}
# palette  = {8: "#8da0cb", 10: "#66c2a5", 12: "#fc8d62",} # 32: "#e78ac3"}
#
# handles = [plt.Line2D([], [], marker="s", linestyle="",markersize=10, color=palette[d]) for d in dval_list]

# sns.catplot(
#     data=aggregated_df,
#     x="D", y="total_compile_circuit_time",
#     hue="PSF",
#     kind="box",
#     #col="dataset"
# )


# for D in dval_list:
#     for PSF in psf_list:
#         df = aggregated_df[(aggregated_df["D"] == D) & (aggregated_df["PSF"] == PSF)]
#         df["total_compile_circuit_time"]
#
# positions = [i + offset[PSF] for i in range(len(psf_list))]

# sns.catplot(
#     data=aggregated_df,
#     x="D", y="total_compile_circuit_time",
#     hue="PSF",
#     kind="boxen",
#     #col="dataset"
# )
# plt.show()
#

