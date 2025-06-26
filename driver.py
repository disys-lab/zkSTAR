# from src.KFLSTMTrainer import Trainer
# from src.KFLSTMTrainer import HypothesisTest
from src.KFLSTMTrainer_ZKL import Trainer
import os
# import asyncio


config_file_name = os.environ["CONFIG_FILE"]
tr = Trainer(config_file_name=config_file_name,)
# ht = HypothesisTest(config_file=config_file_name)

build_model = True

ZKP_MODE= True
if "ZKP_MODE" in os.environ.keys():
    ZKP_MODE = int(os.environ["ZKP_MODE"])

if "LOAD_MODEL" in os.environ.keys():
    build_model = False
    model_id = os.environ["LOAD_MODEL"]
    tr.buildModel(model_id)

    if ZKP_MODE:
        tr.forecastHorizon()
    tr.forecastHorizonNonZKP()

else:
    tr.buildModel()

    tr.train()

    tr.saveModel(tr.write_weight_file)

    tr.buildModel(tr.write_weight_file)



