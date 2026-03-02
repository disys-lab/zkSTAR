# zkSTAR

> **This repository is the implementation artifact for:**
> *"zkSTAR: A zero knowledge system for time series attack detection enforcing regulatory compliance in critical infrastructure networks."*
> arXiv:2510.23060. Currently under review at IEEE S&P 2026.

**[Full documentation →](https://disyslab.github.io/zkSTAR)**

---

## What is zkSTAR?

zkSTAR is a two-pronged zkSNARK architecture for ICS cyberattack detection with
verifiable regulatory compliance. It allows a utility to cryptographically prove
to a regulator that its anomaly detector produced a given alarm decision
correctly — without disclosing any raw sensor data or internal model state.

Two circuits enforce this end-to-end:

1. **Prediction circuit** — proves the LSTM-EKF forward pass was computed
   correctly from the committed sensor inputs.
2. **Hypothesis circuit** — proves the chi-squared alarm test was applied
   correctly to the EKF residuals.

Proofs are **lazy and on-demand**: the utility runs detection continuously
without generating proofs. When a regulator challenges a specific time period,
a proof is generated for that interval from retained witness data and verified
locally by the regulator using only a verification key and circuit settings.

---

## Prerequisites

- Docker ≥ 24 with Compose v2
- `docker login` completed before first run (images are pulled from Docker Hub)

---

## Quickstart

The following runs the full prediction circuit workflow on the HAI dataset
with default settings.

```bash
# 1. Remove any leftover containers from a previous run
bash zkstarctl.sh clean

# 2. Start the Docker resource stats logger in the background
bash zkstarctl.sh utility-stats-logger --utility-stats-logger-port 6003

# 3. Compile both circuits and run the trusted setup (one-shot)
bash zkstarctl.sh utility-setup --dataset hai --config dval_scale12/DVAL16

# 4. Run the full forecast horizon to generate all witnesses (one-shot)
#    Wait for this to complete before proceeding
bash zkstarctl.sh utility-gen-witness --dataset hai --config dval_scale12/DVAL16

# 5. Start the prover server in the background
bash zkstarctl.sh utility-prover --dataset hai --config dval_scale12/DVAL16

# 6. Run the regulator: prove and verify time instance 4
bash zkstarctl.sh regulator --dataset hai --config dval_scale12/DVAL16 \
    --proof-type prediction --time-instance 4 --verify-proof yes
```

See the [full documentation](https://disyslab.github.io/zkSTAR) for custom
datasets, configs, hypothesis testing, and training.

---

## Artifact Reproduction

The following sequence reproduces the core end-to-end results from the paper
using the HAI dataset at the `dval_scale12/DVAL8` configuration.

```bash
# 1. Start the Docker resource stats logger in the background.
#    Port 6003 is used to avoid conflicts with the utility prover (6002).
bash zkstarctl.sh utility-stats-logger --utility-stats-logger-port 6003

# 2. Compile both circuits and run the trusted setup.
#    --max-svd-tol and --max-kcr-tol set the absolute tolerance for the
#    SVD and Kalman reconstruction checks; these values are baked into
#    the circuits at compile time. After setup completes, a zero-byte
#    marker file recording these tolerances is written inside
#    PRELOADED_PROOF_ROOT (results/proofs/<dataset>/<config>/), e.g.:
#      results/proofs/P1_all/dval_scale12/DVAL8/tol.svd=0.11.kcr=0.11
bash zkstarctl.sh utility-setup --dataset hai --config dval_scale12/DVAL8 \
    --max-svd-tol 0.11 --max-kcr-tol 0.11

# 3. Run the full forecast horizon to generate all witnesses.
#    This must complete before the prover or regulator are started.
bash zkstarctl.sh utility-gen-witness --dataset hai --config dval_scale12/DVAL8

# 4. Start the prover server in the background.
bash zkstarctl.sh utility-prover --dataset hai --config dval_scale12/DVAL8

# 5. Inspect the nonced commitment hashes for time instances 4-8
#    without generating a proof (--exam-hash yes skips the proving step).
bash zkstarctl.sh regulator --dataset hai --config dval_scale12/DVAL8 \
    --proof-type prediction --time-instance 4,5,6,7,8 --exam-hash yes

# 6. Generate and verify a proof for a single time instance.
bash zkstarctl.sh regulator --dataset hai --config dval_scale12/DVAL8 \
    --proof-type prediction --time-instance 5 --verify-proof yes

# 7. Tear down all containers and remove generated results.
bash zkstarctl.sh clean
rm -rf results/
```

---

## zkstarctl.sh Reference

`zkstarctl.sh` is the single entry point for all zkSTAR operations.

```
bash zkstarctl.sh <subcommand> [global options] [subcommand options]
```

### Subcommands

| Subcommand | Mode | Description |
|---|---|---|
| `clean` | — | Stop and remove zkSTAR containers |
| `utility-setup` | one-shot | Compile both circuits and run trusted setup |
| `utility-gen-witness` | one-shot | Run the full forecast horizon and generate all witnesses |
| `utility-prover` | detached | Start the prover/utility Flask server |
| `utility-stats-logger` | detached | Start the Docker resource stats logger |
| `regulator` | one-shot | Run the regulator client against the prover |

### Global options

| Option | Default | Description |
|---|---|---|
| `--dataset <hai\|ornl-ps>` | `hai` | Dataset to use |
| `--hyp-test-int <int>` | `64` | Hypothesis test interval |
| `--config <combination>` | `dval_scale12/DVAL16` | Scale/DVAL config combination |
| `--utility-ip <ip>` | `localhost` | IP address of the utility prover |
| `--utility-port <port>` | `6002` | Port of the utility prover |
| `--utility-stats-logger-port <port>` | `6003` | Port of the stats logger |

### Clean options

| Option | Default | Description |
|---|---|---|
| `--service <name\|all>` | `all` | Container to remove; one of `utility-setup`, `utility-gen-witness`, `utility-prover`, `utility-stats-logger`, `regulator`, or `all` |

### Utility-setup options

| Option | Default | Description |
|---|---|---|
| `--max-svd-tol <float>` | `0.1` | Absolute tolerance for the SVD reconstruction check (`SVDReconstructionCheck.atol`). Baked into the circuit at compile time. |
| `--max-kcr-tol <float>` | `0.1` | Absolute tolerance for the Kalman reconstruction check (`KalmanReconstructionCheck.atol`). Baked into the circuit at compile time. |

After `utility-setup` completes, a zero-byte marker file is written to
`PRELOADED_PROOF_ROOT` (`results/proofs/<dataset>/<config>/`) recording the
tolerances used, e.g. `tol.svd=0.11.kcr=0.11`. This serves as a permanent
record of the circuit parameters for a given setup run.

### Regulator options

| Option | Default | Description |
|---|---|---|
| `--proof-type <prediction\|hypothesis>` | `prediction` | Which circuit to target |
| `--time-instance <int[,int,...]>` | `4` | DVAL interval index (or comma-separated list when `--exam-hash yes`) |
| `--exam-hash <yes\|no>` | `no` | Inspect nonced commitment hashes only; skips proof generation |
| `--verify-proof <yes\|no>` | `yes` | Verify the proof after generation (only used when `--exam-hash no`) |

---

## Documentation

| Section | Link |
|---|---|
| Installation | [docs/installation](https://disyslab.github.io/zkSTAR/installation) |
| Architecture | [docs/architecture](https://disyslab.github.io/zkSTAR/architecture) |
| Training guide | [docs/training](https://disyslab.github.io/zkSTAR/training) |
| zkstarctl reference | [docs/usage/zkstarctl](https://disyslab.github.io/zkSTAR/usage/zkstarctl) |
| Regulator guide | [docs/usage/regulator](https://disyslab.github.io/zkSTAR/usage/regulator) |
| Configuration reference | [docs/config](https://disyslab.github.io/zkSTAR/config) |
| API reference | [docs/api](https://disyslab.github.io/zkSTAR/api) |

---

## Citation

```bibtex
@article{ramanan2025zkstar,
  title   = {zkSTAR: A zero knowledge system for time series attack detection
             enforcing regulatory compliance in critical infrastructure networks},
  author  = {Ramanan, Paritosh and Islam, H. M. Mohaimanul and Alugula, Abhiram Reddy},
  journal = {arXiv preprint arXiv:2510.23060},
  year    = {2025}
}
```
