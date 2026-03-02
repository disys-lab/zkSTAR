from src.KFLSTMTrainer_ZKL import Trainer
import os

config_file_name = os.environ["CONFIG_FILE"]
tr = Trainer(config_file_name=config_file_name,)

build_model = True

ZKP_MODE= True
if "ZKP_MODE" in os.environ.keys():
    ZKP_MODE = int(os.environ["ZKP_MODE"])

ONLY_SETUP= False
if "ONLY_SETUP" in os.environ.keys():
    ONLY_SETUP = int(os.environ["ONLY_SETUP"])

if "LOAD_MODEL" in os.environ.keys():
    build_model = False
    model_id = os.environ["LOAD_MODEL"]
    tr.buildModel(model_id)

    if ZKP_MODE:
        tr.forecastHorizon(only_setup=ONLY_SETUP)
    if not ONLY_SETUP:
        tr.forecastHorizonNonZKP()

else:
    tr.buildModel()

    tr.train()

    tr.saveModel(tr.write_weight_file)

    tr.buildModel(tr.write_weight_file)



