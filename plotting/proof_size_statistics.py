import sys, os
import pandas as pd

proving_file_path = sys.argv[1]
dataset_dict = {"p1_five_dict":"HAI","ps_attack":"ORNL-PS"}


files_to_consider = {"vk":"Verification Key Size","pk": "Proving Key Size","witness":"Witness Size","pf":"Proof Size","compiled":"Circuit Size"}
proof_types = {"hypothesis":"Hypothesis", "prediction":"Prediction"}
megadf = pd.read_csv(proving_file_path, sep=None, engine="python", names=["dataset","experiment_type","D","PSF","file","prooftype","filesize"], header=0)
megadf.loc[:, "filesize"] = megadf["filesize"] / (1024 * 1024)
print("Data,Artifact,Proof Type, Mean, Std Dev")


for dataset in dataset_dict.keys():

    print(f"Dataset==={dataset}")
    data_df = megadf[megadf["dataset"]==dataset]

    # mask = data_df["experiment_type"] == "scale_DVAL"
    #
    # tmp_D = data_df.loc[mask, "D"].copy()
    # tmp_PSF = data_df.loc[mask, "PSF"].copy()
    #
    # data_df.loc[mask, "D"] = tmp_PSF
    # data_df.loc[mask, "PSF"] = tmp_D

    for artifact_type in files_to_consider.keys():

        df = data_df[data_df["file"] == artifact_type]


        # for ptype in proof_types.keys():
        df_ptype = df.groupby("prooftype")
        mean = df_ptype["filesize"].mean().to_dict()
        std_dev = df_ptype["filesize"].std().to_dict()

        for ptype in mean.keys():

            print(f"{dataset}\t {artifact_type}\t {ptype}\t\t {mean[ptype]:0.3f}\t\t {std_dev[ptype]:0.6f}")

for prooftype in proof_types.keys():
    print(f"Analyzing prooftype:{prooftype}")
    for dataset in dataset_dict.keys():

        print(f"Dataset==={dataset}")
        data_df = megadf[megadf["dataset"] == dataset]
        data_df = data_df[data_df["prooftype"]==prooftype]

        for artifact_type in files_to_consider.keys():
            print(f"{dataset}:Analyzing D for {artifact_type}")
            df = data_df[data_df["file"] == artifact_type]

            # for ptype in proof_types.keys():
            df_ptype = df.groupby("D")
            mean = df_ptype["filesize"].mean().to_dict()
            std_dev = df_ptype["filesize"].std().to_dict()
            print("Group By D")
            for ptype in mean.keys():
                print(f"{prooftype}:{dataset}\t {ptype}\t\t {mean[ptype]:0.3f}\t\t {std_dev[ptype]:0.6f}")

            print(f"{dataset}:Analyzing PSF for {artifact_type}")
            # for ptype in proof_types.keys():
            df_ptype = df.groupby("PSF")
            mean = df_ptype["filesize"].mean().to_dict()
            std_dev = df_ptype["filesize"].std().to_dict()
            print("Group By PSF")
            for ptype in mean.keys():
                print(f"{prooftype}:{dataset}\t {ptype}\t\t {mean[ptype]:0.3f}\t\t {std_dev[ptype]:0.6f}")