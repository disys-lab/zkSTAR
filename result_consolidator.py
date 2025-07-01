import os,sys,re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

metric = sys.argv[1]
title = sys.argv[2] #'Test Statistic for Varying Scale Values (D=16)'
ROOT_DIR = sys.argv[3]  # Set to the directory containing scale* folders
OUTPUT_DIR = sys.argv[4]
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Define patterns and expected headers for each CSV type
CSV_CONFIG = {
    "setup": {
        "filename": "hypothesis_setup_times_files.csv",
        "headers": ["model_export_time", "settings_generation_time", "compile_circuit_time", "circuit_setup_time"]
    },
    "prove": {
        "filename": "hypothesis_prove_times_files.csv",
        "headers": ["period", "witness_generation_time", "proving_time"]
    },
    "pred_setup": {
        "filename": "prediction_setup_times_files.csv",
        "headers": ["model_export_time", "settings_generation_time", "compile_circuit_time", "circuit_setup_time"]
    },
    "pred_prove": {
        "filename": "prediction_prove_times_files.csv",
        "headers": ["period", "witness_generation_time", "proving_time"]
    },
    "pval_nonzkp": {
        "filename": "P1_p_value_res_trends_Non-ZKP.csv",
        "headers": ["timestamp", "attack_status", "T_res", "chi2", "SVD_check", "KCR_check"]
    },
    "pval_zkp": {
        "filename": "P1_p_value_res_trends_ZKP.csv",
        "headers": ["timestamp", "attack_status", "T_res", "chi2", "SVD_check", "KCR_check"]
    },
    "test_stat_nonzkp": {
        "filename": "P1_test_statistic_trends_Non-ZKP.csv",
        "headers": ["timestamp", "attack_status", "T_res", "chi2", "SVD_check", "KCR_check"]
    },
    "test_stat_zkp": {
        "filename": "P1_test_statistic_trends_ZKP.csv",
        "headers": ["timestamp", "attack_status", "T_res", "chi2", "SVD_check", "KCR_check"]
    }
}

def process_csv_files():

    # Prepare dicts to gather data
    data_accum = {key: [] for key in CSV_CONFIG.keys()}

    consolidated_df = {key: [] for key in CSV_CONFIG.keys()}

    for scale_val in os.listdir(ROOT_DIR):
        scale_val_path = os.path.join(ROOT_DIR, scale_val)
        if not os.path.isdir(scale_val_path):
            continue

        if bool(re.match(r"^nonzkp", scale_val)):
            cfg = CSV_CONFIG["test_stat_nonzkp"]
            file_path = os.path.join(scale_val_path, cfg["filename"])
            df = pd.read_csv(file_path, sep=None, engine="python", names=cfg["headers"], header=0)
            df["scale_value"] = -1
            # df = df.iloc[1:].reset_index(drop=True)
            data_accum["test_stat_nonzkp"].append(df)


        for run_folder in os.listdir(scale_val_path):
            run_path = os.path.join(scale_val_path, run_folder)
            if not os.path.isdir(run_path):
                continue
            for key, cfg in CSV_CONFIG.items():

                if key == "test_stat_nonzkp":
                    continue

                file_path = os.path.join(run_path, cfg["filename"])
                if not os.path.isfile(file_path):
                    continue
                print(file_path)
                df = pd.read_csv(file_path, sep=None, engine="python", names=cfg["headers"], header=0)

                if key == "pval_nonzkp" or key == "pval_zkp":
                    df = df.iloc[1:].reset_index(drop=True)

                df["scale_value"] = scale_val

                data_accum[key].append(df)


    # Write combined CSVs
    for key, dfs in data_accum.items():
        if not dfs:
            continue
        combined = pd.concat(dfs, ignore_index=True)
        if key == "pval_nonzkp":
            key = "test_stat_nonzkp"
        if key == "pval_zkp":
            key = "test_stat_zkp"
        out_csv = os.path.join(OUTPUT_DIR, f"{key}_combined.csv")
        combined.to_csv(out_csv, index=False)
        print(f"Saved {out_csv}: {len(combined)} rows")

        consolidated_df[key] = combined

    return consolidated_df


def plotScaleValueComparison(root,T_non_zkp,T_zkp,title,scale_plots="Scale"):
    attack_start_index = 3
    attack_end_index = 6

    nonzkp_df = T_non_zkp.sort_values(by='timestamp').copy()
    nonzkp_df = nonzkp_df.iloc[1:].reset_index(drop=True)
    nonzkp_df['scale_value'] = 'NonZKP'


    T_zkp['timestamp'] = pd.to_datetime(T_zkp['timestamp'])
    df = T_zkp.sort_values(by='timestamp')
    df['scale_value'] = df['scale_value'].astype(int)
    df['scale_value'] = df['scale_value'].apply(lambda x: f'{scale_plots}={x}')

    df = pd.concat([df, nonzkp_df], ignore_index=True)
    df['scale_order'] = df['scale_value'].apply(lambda x: int(x.split('=')[1]) if '=' in x else float('inf'))

    # Sort scale_value as categorical with increasing DVAL order
    ordered_scale_values = df.sort_values('scale_order')['scale_value'].unique()
    df['scale_value'] = pd.Categorical(df['scale_value'], categories=ordered_scale_values, ordered=True)

    # Ensure timestamp column is datetime and formatted
    df['timestamp_str'] = pd.to_datetime(df['timestamp']).dt.strftime('%H:%M:%S')
    xticks = df['timestamp_str'].unique()
    sns.set_theme(context='paper', font_scale=1.5)
    sns.set(style='whitegrid')
    plt.rcParams.update({
        'font.size': 24,  # Base font size
        'axes.titlesize': 18,  # Title font size
        'axes.labelsize': 18,  # Axis label font size
        'xtick.labelsize': 18,  # X-axis tick label font
        'ytick.labelsize': 18,  # Y-axis tick label font
        'legend.fontsize': 18,  # Legend font size
        'figure.titlesize': 18  # Figure title size
    })

    # Create grouped barplot
    plt.figure(figsize=(14, 8))

    if scale_plots == "Scale":
        palette = ['#a6cee3', '#b2df8a', '#fdbf6f', '#cab2d6', '#fb9a99', 'lightgray']
        ncol = 5
    else:
        palette = ['#a6cee3', '#b2df8a', '#fdbf6f', '#cab2d6', 'lightgray']
        ncol = 4

    ax = sns.barplot(data=df, x='timestamp', y='T_res', hue='scale_value', errorbar=None,dodge=True,palette=palette,width=0.6,) #

    UCL_list = df[df['scale_value'] == f"{scale_plots}=8"]["chi2"].tolist()
    ucl_value = UCL_list[0]
    marked = False  # Track whether we added a legend entry for marker

    # Loop through each bar and annotate if T_res > UCL
    for i, bar in enumerate(ax.patches):
        height = bar.get_height()
        if height > ucl_value:
            bar_x = bar.get_x() + bar.get_width() / 2
            bar_y = ucl_value
            ax.scatter(bar_x, bar_y, marker='*', color='indianred', s=100, zorder=5)
            #ax.text(bar_x, bar_y, '*', ha='center', va='bottom', fontsize=24, color='red', fontweight='bold')
            if not marked:
                ax.plot([], [], marker='*', color='indianred', linestyle='None', label=r"Alarm $\rho_{t}$=1")
                marked = True

    plt.axhline(y=ucl_value, color='red', linestyle='--', linewidth=1, label=r"$\chi^{2}_{\alpha}$ (UCL Threshold)")

    plt.axvspan(attack_start_index-0.33, attack_end_index+0.33, color='red', alpha=0.05, label='Attack Duration')

    plt.xticks(ticks=list(range(len(xticks))), labels=xticks, rotation='vertical')

    handles, labels = plt.gca().get_legend_handles_labels()


    regular_entries = [(l, h) for l, h in zip(labels, handles)]
    regular_entries = sorted(regular_entries, key=lambda x: int(x[0].split('=')[1]) if '=' in x[0] else float('inf'))

    sorted_labels, sorted_handles = zip(*regular_entries)
    sorted_labels = list(sorted_labels)
    sorted_handles = list(sorted_handles)

    plt.xlabel('Timestamp')
    plt.ylabel('Test Statistic')
    plt.title(title)

    ax.legend(sorted_handles,sorted_labels,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.15),  # center it below the plot
        ncol=ncol,  # number of columns in the legend
        frameon=False
    )
    plt.xticks(rotation=0)
    plt.tight_layout(pad=2.0)
    #plt.tight_layout()

    filename = os.path.join(root, f"test_statistic_trends.pdf")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

consolidated_df_dict = process_csv_files()

plotScaleValueComparison(ROOT_DIR,consolidated_df_dict["test_stat_nonzkp"],consolidated_df_dict["test_stat_zkp"],title,scale_plots=metric)
