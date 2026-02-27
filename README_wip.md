# zkSTAR: A Zero Knowledge System for Time Series Attack Detection Enforcing Regulatory Compliance in Critical infrastructure Networks

> **This repository is the implementation artifact for:**
> Paritosh Ramanan, H. M. Mohaimanul Islam, Abhiram Reddy Alugula. *"zkSTAR: A zero knowledge system for time series attack detection enforcing regulatory compliance in critical infrastructure networks."* arXiv:2510.23060. Currently under review at IEEE S&P 2026.

Our main objective is to construct a privacy preserving framework designed to enable utility stakeholders to 
achieve regulatory compliance in detection of data-driven ICS attacks through differentially private disclosures of sensitive ICS-based information. 
We define regulatory compliance as comprising the following requirements:
1. Local detection for utility level ICS attacks must consist of explainable anomaly detection methods. 
This implies that the detection framework must rely on statistical tests based on observed residuals and its associated covariance.
2. Utilities must enable a regulator to reproduce their local detection outcomes in order to demonstrate compliance.
This demonstration includes the ability to match utility-level detection results such as alarm status as well as 
residual-driven test statistics and associated p-values.
3. Compliance (as defined in step 2), must not violate privacy of utility level ICS. 
Therefore, disclosures meant for regulatory compliance must be privacy preserving.

## Statistically sound, generalizable utility-level ICS modeling
Obtaining a local utility level ICS detection framework that is geared towards explainability in terms of conventional 
statistical anomaly detection is difficult primarily because real-world ICS data is highly non-linear. For generalizable 
results, we need a robust framework that can **learn** to accurately predict covariance and residuals.

Therefore, our approach relies on a framework that leverages an LSTM based extended Kalman Filter (EKF) mechanism 
capable of providing accurate temporal predictions of **residual and its covariance** based on observed ICS timeseries. 

Based on the Kalman informed residual and covariance, a statistical hypothesis test can be implemented that raises an 
alarm when the observed residual covariance is deemed to be out of control with the predicted covariance. 

### The zkSTAR framework : Prerequisite for regulatory compliance in ICS attack detection
We utilize the zkSTAR framework as a means to achieve a generalizable, statistically sound utility-level ICS detection model.
The zkSTAR framework specifically learns to predict a residual covariance matrix (S_t) informed by the Kalman gain 
such that the residual r_t follows a Normal(0,S_t). Therefore the chi2-statistical hypothesis test needs to be applied 
for detecting alarms as well as computing the corresponding p-values.

Once a trained, the zkSTAR EKF model is obtained at the utility level, the utilties apply the model and aggregate the residuals 
and the covariance matrices in periodic intervals denoted as DVAL (represented by `D` in our code). Each DVAL interval 
represents a collection of time steps (dependent on sampling frequency, for eg: /sec, 2/sec...). Therefore, the zkSTAR 
model is applied to each time-step in the $$d^th$$ DVAL interval to obtain r_t and S_t, where t \in (0,DVAL). The resulting 
residual and covariance that forms the basis of the statistical test is therefore given by:
- r^d_t = Sum(r_t), for t in (0,DVAL)
- S^d_t = Sum(S_t), for t in (0,DVAL)

## Key Contribution
zkSTAR introduces a **two-pronged zkSNARK architecture** that reconciles regulatory compliance with data confidentiality in ICS cyberattack detection:

1. **Temporal consistency (prediction circuit).** The first circuit encodes the LSTM-EKF forward pass, proving that the utility's reported residual `r_t` and covariance `S_t` are correctly derived from the model's state-space dynamics. This enforces that the utility cannot tamper with or suppress intermediate EKF outputs.

2. **Statistical consistency (hypothesis circuit).** The second circuit encodes the chi-squared statistical hypothesis test over the DVAL-aggregated residuals and covariances, proving that the alarm decision and associated test statistic are computed correctly from the EKF outputs. This prevents a utility from falsifying alarm status or p-values reported to the regulator.

Together, the two circuits allow a regulator to cryptographically verify both the detection model's outputs and the resulting alarm decision end-to-end — without any access to raw ICS sensor measurements or internal model states. Proofs are generated using [ezkl](https://github.com/zkonduit/ezkl) and can be independently verified by the regulator using only the verification key, circuit settings, and the proof file.

## Components

There are 3 primary components in this architecture: utility, regulator and stats logger. There are docker containers provided for each component.

### Utility
The utility consists of the following endpoints:
- `POST /proof-jobs` - starts a new proof job
- `GET /proof-jobs/<job_id>` - queries the status of the specified proof job
- `DELETE /proof-jobs/<job_id>` - deletes the specified proof job
- `POST /fetch-vk` - fetches the verification key
- `POST /fetch-cc` - fetches the zero-knowledge compiled circuit
- `POST /fetch-settings` - fetches the ezkl circuit settings file (`settings.json`) for the specified dataset, config, and proof type. The settings file encodes the quantization and precision parameters used during circuit compilation and is required by the regulator to independently verify proofs. Request body: `{"dataset": <str>, "config_combination": <str>, "proof_type": <str>}`. Returns the file as a binary download.
- `POST /hypothesis-io` - returns the nonced Poseidon hashes of the circuit inputs and the rescaled outputs of the hypothesis test witness for a given time instance. Nonced inputs include hashes of the predicted residual, residual covariance, SVD factors (U, S), and KCR status. Outputs include the alarm status, SVD consistency check, KCR check, and chi-squared test statistic. Request body: `{"dataset": <str>, "config_combination": <str>, "proof_type": <str>, "time_instance": <int>}`.
- `POST /prediction-io` - returns the nonced Poseidon hashes of the circuit inputs and outputs of the EKF prediction witness for a given time instance. Nonced inputs include hashes of the current EKF state h, state covariance P, residual, residual covariance, sensor measurement y, Jacobians (jac_fh, jac_Ch), Kalman gain Kt, and KCR status. Nonced outputs include hashes of the predicted state, predicted covariance, predicted residual, predicted residual covariance, and predicted KCR status. Request body: `{"dataset": <str>, "config_combination": <str>, "proof_type": <str>, "time_instance": <int>}`.

### Regulator
The regulator does not contain any REST API endpoints of its own, but it queries the utility. The regulator has the following functionalities:
- It can start a new proof job on the utility end by invoking the `/proof-jobs` endpoint.
- It can get the current status of a proof job specified by its identifier by querying the `/proof-jobs/<job_id>` endpoint.
  - The proof job on the utility's end is highly resource intensive, possibly leading to timeouts when the regulator queries the utility for the status of the job. Therefore, the regulator is responsible for maintaining resiliency by incorporating retries with randomized backoff.
- It can delete a proof job by invoking the `/proof-jobs/<job_id>` endpoint.
- Upon proof completion, it downloads the verification key from the utility via `/fetch-vk` and caches it locally. The VK is only downloaded once per dataset/config/proof-type combination.
- It similarly downloads the circuit settings file from the utility via `/fetch-settings` and caches it locally. These settings are required for independent proof verification.
- It locally verifies each completed proof using `ezkl.verify()` with the downloaded verification key and settings, confirming cryptographic validity without any interaction with the utility.
- It can inspect the nonced Poseidon hashes of witness inputs and outputs for one or more time instances by querying `/prediction-io` (for the EKF prediction circuit) or `/hypothesis-io` (for the hypothesis test circuit). This is enabled via the `--exam-hash` flag. Multiple time instances may be specified in this mode; proof generation is restricted to a single time instance due to its resource intensity.
- After a successful proof run, it requests a resource utilization snapshot from the stats-logger, recording the utility's CPU and memory usage over the duration of the proof job.

### Stats Logger
To avoid overloading the utility module with the function of logging, we have provided a separate container for stats logger module. This module has access to the same Docker socket as the utility module and therefore is able to log the metrics and performance statistics of the utility module.

## Container Quickstart
To quickly get started with a test run, please ensure that you meet the following software pre-requisites.

### Software Prerequisites
1. Create an account on [Docker hub](https://docs.docker.com/accounts/create-account/). 
If you already have a preexisting account, you can use those credentials as well. This is needed to ensure that container images can be pulled without rate limits. 
Docker has implemented a rate limit on container pulls for [unauthenticated users](https://docs.docker.com/docker-hub/usage/). 
2. Install and configure the Docker daemon for the OS corresponding to your local computer from [here](https://docs.docker.com/engine/install/).
3. After installing the Docker daemon, login to the Docker client using ```docker login```.
4. Download and clone this repo on your local computer.

Once you download the codebase, you must have the following folder structure
```
zkSTAR/                                 # Root directory of the project
├── batch_submissions/                  # Slurm .sbatch files for MPI-distributed EKF training on HPC clusters
├── chi2_test/                          # Standalone ezkl circuit tests validating the chi-squared hypothesis test and eigenvalue lookup circuits (includes ONNX models, compiled circuits, witnesses, and proofs)
├── configs/                            # Configuration files for model, training, or system setup
├── configs_container_qs/               # Per-dataset YAML configs for the Container Quickstart workflow, organized by dataset (P1_all for HAI, ps_attack for ORNL-PS) and indexed by scale/DVAL combination
├── models/                             # Saved models, checkpoints, or architecture definitions
├── plotting/                           # Scripts and helpers for generating plots and visualizations
├── src/                                # Source code components (core logic, model definitions, etc.)
├── stats_logger/                       # Source code and logic for the stats logger component
│
├── .dockerignore                       # Specifies files to ignore during Docker builds
├── .exclude_list.txt                   # List of paths to exclude from certain operations (e.g., syncing)
├── .gitignore                          # Git ignore rules
│
├── Dockerfile.pyslim.statslogger       # Dockerfile for the stats logger (Python Slim image)
├── Dockerfile.pyslim.utility           # Dockerfile for the utility container (Python Slim image)
├── Dockerfile.regulator                # Dockerfile for the regulator container
│
├── Makefile                            # Build and workflow automation targets
├── README.md                           # Project overview and usage instructions
├── copier.pl                           # Perl utility script for copying or preprocessing data
├── docker-compose.yml                  # Docker orchestration for services (regulator, utility, etc.)
├── docker-quickstart.sh                # Quick start script to launch containers and services
├── driver.py                           # Main entry point or coordinator script
├── regulator.py                        # Regulator module — contains logic to invoke the REST APIs provided in the utility module
├── requirements.txt                    # Python package dependencies (ezkl, Flask, matplotlib, requests, etc.) for local development; the Docker containers use this to install dependencies at build time
├── system_info_capture.sh              # Shell script run inside the stats-logger container that periodically polls `docker stats` and appends CPU, memory, and I/O metrics to a timestamped CSV file
├── test_scale_dval.sh                  # Development helper script for validating the scale/DVAL parameter extraction logic used in zkstarctl.sh
├── utility.py                          # Utility-side code — e.g., model logic and regulator REST API client
├── zkstarctl.sh                        # Main CLI orchestration script; provides subcommands (clean, utility-gen-witness, utility-prover, utility-stats-logger, regulator) with configurable options for dataset, config combination, and proof parameters
```

### Terminology

- **dataset**: Two datasets are supported:
  - `hai` — HAI benchmark dataset (default)
  - `ornl-ps` — ORNL Power Systems dataset
- **config**: A `<scale_family>/<DVAL_value>` path that selects a circuit configuration from `configs_container_qs/`. It encodes two parameters:
  - **scale** — the fixed-point precision factor used when compiling the zkSNARK circuit. Higher scale gives more precision at the cost of longer proof times. Supported values: `8`, `10`, `11`, `12`.
  - **DVAL** — the number of EKF time steps unrolled within a single proof interval. Larger DVAL covers more timesteps per proof. Supported values: `1`, `2`, `4`, `8`, `16`, `32`, `64` (dataset-dependent).
  - The default config is `dval_scale12/DVAL16`. The full set of available configs for each dataset is in `configs_container_qs/P1_all/` (HAI) and `configs_container_qs/ps_attack/` (ORNL-PS).
- **proof-type**: Which zkSNARK circuit to prove:
  - `prediction` — proves the EKF forward pass (default)
  - `hypothesis` — proves the chi-squared alarm test
- **time-instance**: A comma-separated list of DVAL interval indices to process. Default is `4`. When running proof generation (`--exam-hash no`), exactly one index must be specified. When inspecting witness hashes (`--exam-hash yes`), multiple indices may be specified (e.g., `1,2,3,4`).

### Workflow Overview

A full end-to-end run consists of four sequential steps:

1. **Clean** — stop and remove any containers and volumes from a previous run.
2. **Start the stats logger** — launch the stats-logger container in the background to record utility resource usage throughout the run.
3. **Generate witnesses** — run the EKF model on the dataset and produce the circuit witness files required by the prover. **This step must complete before starting the prover.**
4. **Start the prover, then run the regulator** — launch the utility's REST API server (background), then run the regulator which submits a proof job, polls for its result, downloads the verification key and circuit settings, and locally verifies the proof.

### Quickstart (default settings)

The following runs the full pipeline with default options (`--dataset hai`, `--config dval_scale12/DVAL16`, `--proof-type prediction`, `--time-instance 4`):

```bash
# Step 1: clean up any prior containers
bash zkstarctl.sh clean

# Step 2: start the stats logger (runs in the background)
bash zkstarctl.sh utility-stats-logger

# Step 3: generate witnesses (wait for this to finish before proceeding)
bash zkstarctl.sh utility-gen-witness

# Step 4: start the prover server, then run the regulator
bash zkstarctl.sh utility-prover
bash zkstarctl.sh regulator
```

### Customizing the dataset and config

Pass `--dataset` and `--config` consistently to `utility-gen-witness`, `utility-prover`, and `regulator`. For example, to run on the ORNL-PS dataset with `dval_scale12/DVAL16`:

```bash
bash zkstarctl.sh clean
bash zkstarctl.sh utility-stats-logger
bash zkstarctl.sh utility-gen-witness --dataset ornl-ps --config dval_scale12/DVAL16
bash zkstarctl.sh utility-prover       --dataset ornl-ps --config dval_scale12/DVAL16
bash zkstarctl.sh regulator            --dataset ornl-ps --config dval_scale12/DVAL16
```

### Regulator options

The `regulator` subcommand accepts additional options:

| Option | Values | Default | Description |
|--------|--------|---------|-------------|
| `--proof-type` | `prediction`, `hypothesis` | `prediction` | Which circuit to prove |
| `--time-instance` | comma-separated integers | `4` | DVAL interval index (or indices) to process. Multiple values are only permitted when `--exam-hash yes`; proof generation requires exactly one value. |
| `--exam-hash` | `yes`, `no` | `no` | If `yes`, print the nonced Poseidon hashes of circuit inputs/outputs for each time instance instead of running the prover. When set to `yes`, `--verify-proof` has no effect. |
| `--verify-proof` | `yes`, `no` | `yes` | Only active when `--exam-hash no`. If `no`, skips local proof verification via `ezkl.verify()`. |

### Running the hypothesis test

To prove the chi-squared alarm test circuit, use `--proof-type hypothesis`. This requires a config with DVAL ≥ 16 to cover the full hypothesis test interval:

```bash
bash zkstarctl.sh clean
bash zkstarctl.sh utility-stats-logger
bash zkstarctl.sh utility-gen-witness --dataset hai --config scale_DVAL16/scale12
bash zkstarctl.sh utility-prover       --dataset hai --config scale_DVAL16/scale12
bash zkstarctl.sh regulator            --dataset hai --config scale_DVAL16/scale12 \
                                       --proof-type hypothesis
```

### Inspecting witness inputs and outputs

To print the nonced Poseidon hashes of circuit inputs and outputs for a given time instance — without generating a full proof — use `--exam-hash yes`. The prover server must be running:

```bash
bash zkstarctl.sh clean
bash zkstarctl.sh utility-stats-logger
bash zkstarctl.sh utility-gen-witness --dataset hai --config dval_scale12/DVAL16
bash zkstarctl.sh utility-prover       --dataset hai --config dval_scale12/DVAL16
bash zkstarctl.sh regulator            --dataset hai --config dval_scale12/DVAL16 \
                                       --proof-type prediction --time-instance 4 --exam-hash yes
# or for multiple instances:
bash zkstarctl.sh regulator            --dataset hai --config dval_scale12/DVAL16 \
                                       --proof-type prediction --time-instance 1,2,3,4 --exam-hash yes
```

## Training Mechanism for the Extended Kalman Filter (EKF) in zkSTAR
This section details steps to train the EKF which is an LSTM based extended Non Linear Kalman Filter mechanism that 
is specifically geared towards explainable regulatory compliance in detecting data-driven cyber attacks on 
Industrial Control Systems. This framework can help:
1. Build an explainable model that provides explicit p-value and test statistics based on observed ICS timeseries data 
that incorporate a high degree of high non-linearity across state and sensor variables in spatial as well as temporal domains. 
2. Leverage an LSTM based extended Non Linear Kalman Filter mechanism that is specifically geared towards explainable 
regulatory compliance in detecting data-driven cyber attacks on Industrial Control Systems.

The EKF framework specifically learns to predict a residual covariance matrix (S_t) informed by the Kalman gain 
such that the residual r_t follows a Normal(0,S_t). 

### Backpropagation Through Time (BPTT)

The config file is located in `configs/P1_all/lookback_bptt/128.yaml`. This file has a value of `lookback_bptt`.

It slices the entire dataset (including training_ratio and training_data_fraction) into slices of `lookback_bptt` sequential time steps. 

Say this sequence = [s1, s2, s3 ..... sN], where N = size(training_data)/lookback_bptt

Then we shuffle this sequence of slices to get shuffled_sequence = [s4, s1, s7 .... ]

This shuffled_sequence is then used to train the BPTT algorithm.

### What happens within a slice

This includes Backpropagation Through Time. Which means that for a lookback_bptt value of 128, here is the process of backpropagation:
- f(127) -> 128, calculate loss = 128- f(127), backpropagate that through model and generate weights(127) = w_initial - lr * gradients(loss)
- f(126) -> 127, calculate loss = 127 -f(126), backpropagate that through model to generate weights(126) = weights(127) - lr * gradients(loss)
- This process contines until 0,1 base level.

### What constitutes an epoch

One pass through of this entire shuffled_sequence is 1 epoch. Weight updates are in-place in the sequential case.

In each epoch we will have a new randomized order of slices.

### Loss Function
The loss function can be characterized as follows:
```Loss Function = SSE(h_forecast(t), h_real(t)) + la_mse *SSE (LSTM(h_real_(t-1)) - h_real(t)) + la_h * nll_h + la_r * nll_r + la_cpct_cov * nll_cpct_cov + la_K *nll_K```
- `Q_t` is covariance of `h` obtained from `LSTM_h`, `nll_h = SSE(condition_no(Q_t),1)`
- `R_t` is covariance of `y`, `LSTM_y`, `nll_y = SSE(condition_no(R_t),1)`
- `CPCT_cov_t` is the covariance of `r`, `nll_CPCT = SSE(condition_no(CPCT_cov_t),1)`
- `K_t` is the Kalman gain, `nll_K = SSE(condition_no(K_t),1)`

In the config file definition, the exact values for `la_mse,la_h,la_r,la_CPCT_cov,la_L` can be configured which can be used to turn on or turn off Loss Function components respectively.

### Training Configuration 
To carry out the training, create a YAML config file as follows that lays out the parameters for learning.
```
data_file_name: "./data/hai-test1.txt"
result_root: "./results/for_paper/p1_five_dict/multirun/ec1_gc1em2_gr1em2/"
state_dict: [
                "P1_PP04SP",
                "P1_PCV01D",
                "P1_FCV01D",
                "P1_FCV03D",
               ]

measure_dict: [
                "P1_TIT03",
                "P1_PIT01",
                "P1_FT02",
                "P1_FT03",
                "P1_TIT01",
               ]
training_data_fraction: 1.0
test_window: 251
forecast_window: 1000
LSTMhiddensize: 20
LSTMlayers: 1
FFhiddensize: 5
num_epoch: 200
batch_size: 251

la_mse: 1
la_nll_r: 1
la_nll_h: 0
la_CPCT_cov: 0
la_K: 0
lr: 1e-3
lookback_bptt: 128


init_time: "2022-08-12 16:00:01"
start_time: "2022-08-12 19:05:00"
duration: 2400
attack_duration: 800
attack_start_time: "2022-08-12 19:21:00"
attack_id: "ap05"
type: P1
```

The parameters included in the config are as follows:
- `data_file_name` indicates the file which contains the data for training
- `state_dict` indicates columns which are representative of states and causality as indicated in (HAI Dataset) [https://github.com/icsdataset/hai/blob/master/hai_dataset_technical_details.pdf]
- `measure_dict` indicates columns that represent sensor measurements based on the system description given in (HAI Dataset) [https://github.com/icsdataset/hai/blob/master/hai_dataset_technical_details.pdf]
- `la_mse` indicates loss amplifier for MSE loss of output and predicted values of the EKF
- `training_data_fraction` indicates how many rows of the dataset should be considered for training.
- `la_nll_r` indicates loss amplifier for Negative Log Likelihood Loss for residual values
- `la_nll_h` indicates loss amplifier for Negative Log Likelihood Loss for state covariance
- `lookback_bptt` is the lookback window for backpropagation through time (BPTT) algorithm (here)[https://discuss.pytorch.org/t/implementing-truncated-backpropagation-through-time/15500] and (here)[https://discuss.pytorch.org/t/correct-way-to-do-backpropagation-through-time/11701]
- `dp:max_r_i` is the maximum residual value 2-norm that can be expected for this dataset.
- `dp:max_sqrt_lambda` is the maximum residual covariance matrix eigenvalues that can be encountered for this dataset.

To run the method use the following command
`CONFIG_FILE=./configs/P1_all/exp1_config2.yaml python driver.py`

Results and the trained model will be collected in the `result_root: ./results/P1_all/` value.

The code will automatically run a test and plot the figures for each feature in `state_dict` that was used for training.

### Carrying out Distributed Training with MPI
The batch files under `batch_submissions/P1_all/lookback_bptt/128.sbatch` provide code that can be used to carry out scalable distributed training. 
So far 128.sbatch has performed the best for for ORNL-PS and the HAI datasets for the P1 subsystems.

To launch distributed training, execute the following commands:
```DIST_TRAIN=1 SCRATCH_DIR=/directory/for/storing/results/ CONFIG_FILE=/path/to/config/file.yaml NUM_THREADS=16 mpiexec -n 10 -npersocket 1 python driver.py```

The above command means that we have 10 different processes, each with 16 threads.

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





