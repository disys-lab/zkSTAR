import os,sys,re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# dataset = sys.argv[1]
# metric = sys.argv[2]
# title = sys.argv[3]
# ROOT_DIR = sys.argv[4]
# OUTPUT_DIR = sys.argv[5]
# tag_name = sys.argv[6]
# os.makedirs(OUTPUT_DIR, exist_ok=True)
#
# if dataset == "ps_attack":
#     file_name="any"
# else:
#     file_name = "P1"


def process_csv_files(ROOT_DIR,OUTPUT_DIR,file_name,write_result=True):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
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
            "filename": f"{file_name}_test_statistic_trends_Non-ZKP.csv",
            "headers": ["timestamp", "attack_status", "T_res", "chi2", "SVD_check", "KCR_check"]
        },
        "test_stat_zkp": {
            "filename": f"{file_name}_test_statistic_trends_ZKP.csv",
            "headers": ["timestamp", "attack_status", "T_res", "chi2", "SVD_check", "KCR_check"]
        },
    }

    attack_config = {f"any_attack_indices": {
        "start": 2,
        "end": 8
    },
        f"P1_attack_indices": {
            "start": 3,
            "end": 8
        }}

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

                df = pd.read_csv(file_path, sep=None, engine="python", names=cfg["headers"], header=0)

                if key == "pval_nonzkp" or key == "pval_zkp":
                    df = df.iloc[1:].reset_index(drop=True)

                #if not (scale_val == "9" or scale_val == "11"):
                df["scale_value"] = scale_val

                data_accum[key].append(df)


    for key, dfs in data_accum.items():
        if not dfs:
            continue
        combined = pd.concat(dfs, ignore_index=True)
        if key == "pval_nonzkp":
            key = "test_stat_nonzkp"
        if key == "pval_zkp":
            key = "test_stat_zkp"
        if write_result:
            out_csv = os.path.join(OUTPUT_DIR, f"{key}_combined.csv")
            combined.to_csv(out_csv, index=False)
            print(f"Saved {out_csv}: {len(combined)} rows")

        consolidated_df[key] = combined

    return consolidated_df


def plotScaleValueComparison(root,output_dir,tag_name,T_non_zkp,T_zkp,title,scale_plots="Scale",attack_start_index=0,attack_end_index=-1):

    nonzkp_df = T_non_zkp.sort_values(by='timestamp').copy()
    nonzkp_df = nonzkp_df.iloc[1:].reset_index(drop=True)
    nonzkp_df['scale_value'] = 'NonZKP'


    T_zkp['timestamp'] = pd.to_datetime(T_zkp['timestamp'])
    df = T_zkp.sort_values(by='timestamp')
    df['scale_value'] = df['scale_value'].astype(int)
    df['scale_value'] = df['scale_value'].apply(lambda x: f'{scale_plots}={x}')

    df = pd.concat([df, nonzkp_df], ignore_index=True)
    df['scale_order'] = df['scale_value'].apply(lambda x: int(x.split('=')[1]) if '=' in x else float('inf'))


    ordered_scale_values = df.sort_values('scale_order')['scale_value'].unique()
    df['scale_value'] = pd.Categorical(df['scale_value'], categories=ordered_scale_values, ordered=True)

    df['timestamp_str'] = pd.to_datetime(df['timestamp']).dt.strftime('%H:%M:%S')
    xticks = df['timestamp_str'].unique()
    sns.set_theme(context='paper', font_scale=1.5)
    sns.set(style='whitegrid')
    plt.rcParams.update({
        'font.size': 42,  # Base font size
        'axes.titlesize': 42,  # Title font size
        'axes.labelsize': 42,  # Axis label font size
        'xtick.labelsize': 30,  # X-axis tick label font
        'ytick.labelsize': 30,  # Y-axis tick label font
        'legend.fontsize': 54,  # Legend font size
        'figure.titlesize': 42  # Figure title size
    })

    plt.figure(figsize=(20, 12))

    if scale_plots == "Scale":
        palette = ['#a6cee3', '#b2df8a', '#fdbf6f', '#cab2d6', '#fb9a99', 'lightgray']
        #palette = ['#a6cee3', '#b2df8a', '#fdbf6f', '#cab2d6', 'lightgray']

    else:
        palette = ['#a6cee3', '#b2df8a', '#fdbf6f', '#cab2d6', 'lightgray']
        #
    ncol = len(palette)+3
    ax = sns.barplot(data=df, x='timestamp', y='T_res', hue='scale_value', errorbar=None,dodge=True,palette=palette,width=0.6,) #

    UCL_list = df[df['scale_value'] == f"{scale_plots}=8"]["chi2"].tolist()
    ucl_value = UCL_list[0]
    marked = False


    for i, bar in enumerate(ax.patches):
        height = bar.get_height()
        if height > ucl_value:
            bar_x = bar.get_x() + bar.get_width() / 2
            bar_y = ucl_value
            ax.scatter(bar_x, bar_y, marker='*', color='indianred', s=300, zorder=5)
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


    ax.get_legend().remove()
    plt.xticks(rotation=0)
    plt.tight_layout(pad=0.0)
    # plt.tight_layout()
    filename = os.path.join(output_dir, "..", f"{tag_name}_test_statistic_trends.pdf")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

    fig_leg = plt.figure(figsize=(60, 2))
    ax=fig_leg.add_subplot(111)
    ax.axis("off")
    ax.legend(sorted_handles,sorted_labels,
        loc='center',
        bbox_to_anchor=(0.5, 0.5),  # center it below the plot
        ncol=ncol,  # number of columns in the legend
        frameon=False
    )
    fig_leg.tight_layout()
    legend_filename = os.path.join(output_dir, "..", f"{tag_name}_test_statistic_legend.pdf")
    fig_leg.savefig(legend_filename)

def plotScaleValueComparison_facet_lines(
    root,
    output_dir,
    tag_name,
    T_non_zkp,
    T_zkp,
    title,
    scale_plots="Scale",
    attack_start_index=0,
    attack_end_index=-1,
    antimetric="PSF",
):

    # Preprocess NonZKP
    nonzkp_df = T_non_zkp.sort_values(by='timestamp').copy()
    #nonzkp_df = nonzkp_df.iloc[1:].reset_index(drop=True)
    nonzkp_df['scale_value'] = 'NonZKP'
    nonzkp_df[f'{antimetric}_value'] = 'NonZKP'
    nonzkp_df['timestamp'] = pd.to_datetime(nonzkp_df['timestamp'])

    # Preprocess ZKP
    T_zkp['timestamp'] = pd.to_datetime(T_zkp['timestamp'])
    df = T_zkp.sort_values(by='timestamp')
    df['scale_value'] = df['scale_value'].astype(int)
    df['scale_value'] = df['scale_value'].apply(lambda x: f'{scale_plots}={x}')

    # Merge with NonZKP
    df = pd.concat([df, nonzkp_df], ignore_index=True)

    # Ordering
    df['scale_order'] = df['scale_value'].apply(lambda x: int(x.split('=')[1]) if '=' in x else float('inf'))
    ordered_scale_values = df.sort_values('scale_order')['scale_value'].unique()
    df['scale_value'] = pd.Categorical(df['scale_value'], categories=ordered_scale_values, ordered=True)

    df[f'{antimetric}_order'] = df[f'{antimetric}_value'].apply(lambda x: int(x.split('=')[1]) if '=' in x else float('inf'))
    ordered_antimetric = df.sort_values(f'{antimetric}_order')[f'{antimetric}_value'].unique()
    df[f'{antimetric}_value'] = pd.Categorical(df[f'{antimetric}_value'], categories=ordered_antimetric, ordered=True)

    palette = sns.color_palette("colorblind", len(ordered_scale_values))

    # Format timestamp
    df['timestamp_str'] = df['timestamp'].dt.strftime('%H:%M:%S')

    # Extract UCL threshold from D=8
    ucl_df = df[df['scale_value'] == f"{scale_plots}=8"]
    ucl_value = ucl_df["chi2"].iloc[0] if "chi2" in ucl_df.columns and not ucl_df.empty else None

    # Style
    sns.set_theme(context='paper', font_scale=1.5)
    sns.set(style='whitegrid')
    plt.rcParams.update({
        'font.size': 48,
        'axes.titlesize': 42,
        'axes.labelsize': 42,
        'xtick.labelsize': 36,
        'ytick.labelsize': 36,
        'legend.fontsize': 42,
        'figure.titlesize': 48
    })
    fig = plt.figure(figsize=(20, 6))

    # Filter for ZKP scale values (excluding NonZKP)
    facet_df = df[df[f"{antimetric}_value"] != 'NonZKP']
    unique_antimetric = facet_df[f"{antimetric}_value"].cat.categories[:-1]
    n_plots = len(unique_antimetric)

    # Create FacetGrid with single row
    g = sns.FacetGrid(
        facet_df,
        #col="scale_value",
        col=f"{antimetric}_value",
        col_order=unique_antimetric,
        col_wrap=n_plots,
        sharex=True,
        sharey=True,
        height=12,
        aspect=1.2
    )

    xticks = df['timestamp_str'].unique()

    # Function to plot ZKP + NonZKP + UCL + shaded attack span
    def plot_with_nonzkp(data, color, **kwargs):
        ax = plt.gca()

        sns.lineplot(data=data,hue="scale_value", x="timestamp_str", y="T_res", color=color, marker='o', linewidth=4, ax=ax,palette=palette)
        # Plot NonZKP
        nonzkp_data = df[df['scale_value'] == 'NonZKP']
        sns.lineplot(data=nonzkp_data, x="timestamp_str", y="T_res", color='gray', linestyle='--',linewidth=4, label="NonZKP", ax=ax)
        # UCL
        if ucl_value is not None:
            ax.axhline(y=ucl_value, color='red', linestyle='--', linewidth=4, label="UCL")
        # Attack shaded region

        ax.axvspan(
            xticks[attack_start_index - 1],
            xticks[attack_end_index],
            color='red',
            alpha=0.05,
            label='Attack Duration'
        )

    g.map_dataframe(plot_with_nonzkp)

    # Rotate x-ticks
    for ax in g.axes.flat:
        ax.tick_params(axis='x', rotation=90)

    # Labels and layout
    g.set_axis_labels("Timestamp", "Test Statistic")
    g.set_titles(col_template="{col_name}")
    # g.fig.subplots_adjust(top=0.88)
    #
    g.fig.subplots_adjust(top=0.88, bottom=0.15)
    g.fig.suptitle(title, y=0.94,)

    # Deduplicated legend (bottom)
    handles, labels = g.axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    g.fig.legend(
        by_label.values(), by_label.keys(),
        loc='lower center',
        bbox_to_anchor=(0.5, -0.05),
        ncol=len(labels),
        frameon=False
    )
    g.fig.tight_layout(rect=[0, 0.05, 1, 1])

    # Save figure
    filename = os.path.join(output_dir, f"{tag_name}_test_statistic_facet_lineplots_onerow.pdf")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()


#
# consolidated_df_dict = process_csv_files()
#
# attack_start = attack_config[f"{file_name}_attack_indices"]["start"]
# attack_end = attack_config[f"{file_name}_attack_indices"]["end"]
#
# #plotScaleValueComparison(ROOT_DIR,OUTPUT_DIR,tag_name,consolidated_df_dict["test_stat_nonzkp"],consolidated_df_dict["test_stat_zkp"],title,scale_plots=metric,attack_start_index=attack_start,attack_end_index=attack_end)
#
# plotScaleValueComparison_facet_lines(ROOT_DIR,OUTPUT_DIR,tag_name,consolidated_df_dict["test_stat_nonzkp"],consolidated_df_dict["test_stat_zkp"],title,scale_plots=metric,attack_start_index=attack_start,attack_end_index=attack_end)