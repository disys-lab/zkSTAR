# Non Linear Kalman Filter LSTM
Builds a Extended Kalman Filter LSTM training tool for non linear datasets. This algorithm is loosely based on the LSTM Kalman Filter model proposed (here)[https://openaccess.thecvf.com/content_ICCV_2017/papers/Coskun_Long_Short-Term_Memory_ICCV_2017_paper.pdf]

## Container Quickstart
To generate witnesses:
```bash
bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-gen-witness 
```


To run the prover and collect results:
```bash
bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover && \
bash zkstarctl.sh regulator
```

```bash
bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-gen-witness --dataset hai --config scale_DVAL1/scale12 && \
UTILITY_IP=127.0.0.1 UTILITY_STATS_LOGGER_PORT=5003 CONTAINER_NAME=utility-gen-witness docker compose up utility-metrics-snapshot && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-gen-witness --dataset hai --config scale_DVAL8/scale12 && \
UTILITY_IP=127.0.0.1 UTILITY_STATS_LOGGER_PORT=5003 CONTAINER_NAME=utility-gen-witness docker compose up utility-metrics-snapshot && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-gen-witness --dataset hai --config scale_DVAL16/scale12 && \
UTILITY_IP=127.0.0.1 UTILITY_STATS_LOGGER_PORT=5003 CONTAINER_NAME=utility-gen-witness docker compose up utility-metrics-snapshot && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-gen-witness --dataset ornl-ps --config scale_DVAL1/scale12 && \
UTILITY_IP=127.0.0.1 UTILITY_STATS_LOGGER_PORT=5003 CONTAINER_NAME=utility-gen-witness docker compose up utility-metrics-snapshot && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-gen-witness --dataset ornl-ps --config scale_DVAL8/scale12 && \
UTILITY_IP=127.0.0.1 UTILITY_STATS_LOGGER_PORT=5003 CONTAINER_NAME=utility-gen-witness docker compose up utility-metrics-snapshot && \


bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-gen-witness --dataset ornl-ps --config scale_DVAL16/scale12 && \
UTILITY_IP=127.0.0.1 UTILITY_STATS_LOGGER_PORT=5003 CONTAINER_NAME=utility-gen-witness docker compose up utility-metrics-snapshot && \

bash zkstarctl.sh clean
```

To run the prover for all cases.
```bash
bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover --dataset hai --config scale_DVAL1/scale12 && \
bash zkstarctl.sh regulator --dataset hai --config scale_DVAL1/scale12 && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover --dataset hai --config scale_DVAL8/scale12 && \
bash zkstarctl.sh regulator --dataset hai --config scale_DVAL8/scale12 && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover --dataset hai --config scale_DVAL16/scale12 && \
bash zkstarctl.sh regulator --dataset hai --config scale_DVAL16/scale12 && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover --dataset ornl-ps --config scale_DVAL1/scale12 && \
bash zkstarctl.sh regulator --dataset ornl-ps --config scale_DVAL1/scale12 && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover --dataset ornl-ps --config scale_DVAL8/scale12 && \
bash zkstarctl.sh regulator --dataset ornl-ps --config scale_DVAL8/scale12 && \


bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover --dataset ornl-ps --config scale_DVAL16/scale12 && \
bash zkstarctl.sh regulator --dataset ornl-ps --config scale_DVAL16/scale12 && \

bash zkstarctl.sh clean
```

Hypothesis prover runs:
```bash
bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover --dataset hai --config scale_DVAL16/scale12 && \
bash zkstarctl.sh regulator --dataset hai --config scale_DVAL16/scale12 --proof-type hypothesis && \

bash zkstarctl.sh clean && \
bash zkstarctl.sh utility-stats-logger && \
bash zkstarctl.sh utility-prover --dataset ornl-ps --config scale_DVAL16/scale12 && \
bash zkstarctl.sh regulator --proof-type hypothesis --dataset ornl-ps --config scale_DVAL16/scale12  && \

bash zkstarctl.sh clean
```


## Steps To Run
```
data_file_name: "./data/hai-train3_2.csv"
result_root: "./results/P1_all/"
state_dict: [
                 "P1_PCV01D",
                 "P1_FCV01D",
                 "P1_FCV03D",
               ]

measure_dict: [
                 "P1_PIT01",
                 "P1_FT02",
                 "P1_FT03",
                 "P1_TIT01",
               ]
training_data_fraction: 0.05
test_window: 1000
forecast_window: 1000
LSTMhiddensize: 20
LSTMlayers: 1
FFhiddensize: 5
num_epoch: 40
batch_size: 1

la_mse: 1
la_nll_r: 0.2
la_nll_h: 0
lr: 1e-3
lookback_bptt: 256
```

- `data_file_name` indicates the file which contains the data for training
- `state_dict` indicates columns which are representative of states and causality as indicated in (HAI Dataset) [https://github.com/icsdataset/hai/blob/master/hai_dataset_technical_details.pdf]
- `measure_dict` indicates columns that represent sensor measurements based on the system description given in (HAI Dataset) [https://github.com/icsdataset/hai/blob/master/hai_dataset_technical_details.pdf]
- `la_mse` indicates loss amplifier for MSE loss of output and predicted values of the NLKFLSTM
- `training_data_fraction` indicates how many rows of the dataset should be considered for training.
- `la_nll_r` indicates loss amplifier for Negative Log Likelihood Loss for residual values
- `la_nll_h` inidcates loss amplifier for Negative Log Likelihood Loss for state covariance
- `lookback_bptt` is the lookback window for backpropagation through time (BPTT) algorithm (here)[https://discuss.pytorch.org/t/implementing-truncated-backpropagation-through-time/15500] and (here)[https://discuss.pytorch.org/t/correct-way-to-do-backpropagation-through-time/11701]

To run the method use the following command
`DIAG_COV=2 CONFIG_FILE=./configs/P1_all/exp1_config2.yaml python driver.py`

Results will be collected in the `result_root: ./results/P1_all/` value

The code will automatically run a test and plot the figures for each feature in `state_dict` that was used for training

## Backpropagation Through Time (BPTT)

The config file is located in `configs/P1_all/lookback_bptt/128.yaml`. This file has a value of `lookback_bptt`.

It slices the entire dataset (including training_ratio and training_data_fraction) into slices of `lookback_bptt` sequential time steps. 

Say this sequence = [s1, s2, s3 ..... sN], where N = size(training_data)/lookback_bptt

Then we shuffle this sequence of slices to get shuffled_sequence = [s4, s1, s7 .... ]

This shuffled_sequence is then used to train the BPTT algorithm.

# What happens within a slice

This includes Backpropagation Through Time. Which means that for a lookback_bptt value of 128, here is the process of backpropagation:
- f(127) -> 128, calculate loss = 128- f(127), backpropagate that through model and generate weights(127) = w_initial - lr * gradients(loss)
- f(126) -> 127, calculate loss = 127 -f(126), backpropagate that through model to generate weights(126) = weights(127) - lr * gradients(loss)
- This process contines until 0,1 base level.

# What constitutes an epoch

One pass through of this entire shuffled_sequence is 1 epoch. Weight updates are in-place in the sequential case.

In each epoch we will have a new randomized order of slices.

## Distributed Training

Take a look at the batch files under `batch_submissions/P1_all/lookback_bptt/128.sbatch`. So far 128.sbatch has performed the best for P1.

`DIST_TRAIN=1 SCRATCH_DIR=/scratch/pramanan/ DIAG_COV=2 CONFIG_FILE=./configs/P1_all/lookback_bptt/128.yaml NUM_THREADS=16 mpiexec -n 10 -npersocket 1 python driver.py`

This means that we have 10 different processes, each with 16 threads.

If we have shuffled sequence = [s4, s1, s7 .... ],, we are dividing this among 10 processes such that we have 

- seq_rank1 = [s4, s10 ...]
- seq_rank2 = [s8, s21 ...]
- .
- .
- seq_rank10 = [....]

Now we follow this algorithm at all ranks (FOR EACH SLICE!):
- Each process updates the weight for the 1st slice.
- Shares the gradients with rank=0.
At rank=0:
- Aggragtes and averages the recieved gradients.
- Updates the initial weight vector
- Sends the new set of weights to all ranks.

## Loss Function

Loss Function = SSE(h_forecast(t), h_real(t)) + la_mse *SSE (LSTM(h_real_(t-1)) - h_real(t)) + la_h * nll_h + la_r * nll_r + la_cpct_cov * nll_cpct_cov + la_K *nll_K

Q_t is covariance of h, LSTM_h, nll_h = SSE(condition_no(Q_t),1)
R_t is covariance of y, LSTM_y, nll_y = SSE(condition_no(R_t),1)
CPCT_cov_t is the covariance of r, nll_CPCT = SSE(condition_no(CPCT_cov_t),1)
K_t is the Kalman gain, nll_K = SSE(condition_no(K_t),1)

In `configs/P1_all/lookback_bptt/128.yaml`, we have values for `la_mse,la_h,la_r,la_CPCT_cov,la_L` which can be used to turn on or turn off Loss Function components respectively.

## Testing and Forecasting

`export LOAD_MODEL=path/to/the model
export TEST_MODE=1
export TRAIN_RATIO=0.0
export DIAG_COV=2
export ALPHA={some alpha value (numirical)} require carefull tunning
export CONFIG_FILE=path\to\config-file
export D_VAL=128
export FORECAST=1
export Privacy_budget={some value 0 to 1}
export Sigma= {some value 0 to 1}
python driver.py`

This is going to go through test dataset mentioned in config file and create a forecast for each time instance. Based on that time instance, a p-value is determined. 

Every subsystem is different so every experiment requires carefull tunning and needs to run multiple time. 

all of the trained model located in results and data are located in data. trained model name ends with .pth and 

one example of running command 

export LOAD_MODEL=results/P1_all/20241112002547-2b68e2e2-0dde-437f-9859-92bc8ed32d11--128/2b68e2e2-0dde-437f-9859-92bc8ed32d11.pth
export TEST_MODE=1
export TRAIN_RATIO=0.0
export DIAG_COV=2
export ALPHA=1e-3
export CONFIG_FILE=configs/P1_all/exp1_config1_ap25.yaml
export D_VAL=128
export FORECAST=1
export Privacy_budget=1 export Sigma=.8
python driver.py





