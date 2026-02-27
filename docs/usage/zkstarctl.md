# zkstarctl — CLI Orchestration

`zkstarctl.sh` is the main entry point for running the full zkSTAR pipeline via
Docker Compose. It wraps `docker compose` with sensible defaults and exposes a
consistent interface across all four pipeline stages.

---

## Prerequisites

1. [Docker](https://docs.docker.com/engine/install/) ≥ 24 with Compose v2.
2. A Docker Hub account — `docker login` before the first run to avoid pull rate limits.
3. The repository cloned locally with your dataset placed in `data/`.

---

## Subcommands

```
bash zkstarctl.sh <subcommand> [options]
```

| Subcommand | Description |
|---|---|
| `clean` | Stop and remove all containers and volumes from a previous run |
| `utility-stats-logger` | Start the stats-logger container in the background |
| `utility-gen-witness` | Run the EKF forward pass and generate circuit witnesses |
| `utility-prover` | Start the utility REST API server (prover + endpoints) |
| `regulator` | Submit a proof job, poll, verify, and log compliance decisions |

---

## Common options

These options apply to `utility-gen-witness`, `utility-prover`, and `regulator`
and must be passed consistently across all three:

| Option | Values | Default | Description |
|---|---|---|---|
| `--dataset` | `hai`, `ornl-ps` | `hai` | Dataset to use |
| `--config` | `<scale_family>/<DVAL>` | `dval_scale12/DVAL16` | Circuit config path under `configs_container_qs/` |
| `--proof-type` | `prediction`, `hypothesis` | `prediction` | Which circuit to run |

---

## Regulator-specific options

| Option | Values | Default | Description |
|---|---|---|---|
| `--time-instance` | `<int[,int,...]>` | `4` | DVAL interval index to process. Multiple values only allowed when `--exam-hash yes`. |
| `--exam-hash` | `yes`, `no` | `no` | Print nonced Poseidon hashes of circuit I/O instead of proving |
| `--verify-proof` | `yes`, `no` | `yes` | Run `ezkl.verify()` after proof generation. Only active when `--exam-hash no`. |

---

## Quickstart (default settings)

```bash
# 1. Clean up any prior state
bash zkstarctl.sh clean

# 2. Start the stats logger (background)
bash zkstarctl.sh utility-stats-logger

# 3. Generate witnesses — wait for this to finish
bash zkstarctl.sh utility-gen-witness

# 4. Start the prover, then run the regulator
bash zkstarctl.sh utility-prover
bash zkstarctl.sh regulator
```

This runs the prediction circuit on the HAI dataset with `dval_scale12/DVAL16`
at time instance 4.

---

## Custom dataset and config

Pass `--dataset` and `--config` to all three steps:

```bash
bash zkstarctl.sh clean
bash zkstarctl.sh utility-stats-logger
bash zkstarctl.sh utility-gen-witness --dataset ornl-ps --config dval_scale12/DVAL16
bash zkstarctl.sh utility-prover       --dataset ornl-ps --config dval_scale12/DVAL16
bash zkstarctl.sh regulator            --dataset ornl-ps --config dval_scale12/DVAL16
```

---

## Hypothesis test circuit

Use `--proof-type hypothesis` with a DVAL ≥ 16 config:

```bash
bash zkstarctl.sh clean
bash zkstarctl.sh utility-stats-logger
bash zkstarctl.sh utility-gen-witness --dataset hai --config scale_DVAL16/scale12
bash zkstarctl.sh utility-prover       --dataset hai --config scale_DVAL16/scale12
bash zkstarctl.sh regulator            --dataset hai --config scale_DVAL16/scale12 \
                                       --proof-type hypothesis
```

---

## Inspecting witness hashes

Print the nonced Poseidon hashes of circuit inputs and outputs without
generating a full proof. Multiple time instances are allowed in this mode:

```bash
bash zkstarctl.sh clean
bash zkstarctl.sh utility-stats-logger
bash zkstarctl.sh utility-gen-witness --dataset hai --config dval_scale12/DVAL16
bash zkstarctl.sh utility-prover       --dataset hai --config dval_scale12/DVAL16

# Single instance
bash zkstarctl.sh regulator --dataset hai --config dval_scale12/DVAL16 \
    --proof-type prediction --time-instance 4 --exam-hash yes

# Multiple instances
bash zkstarctl.sh regulator --dataset hai --config dval_scale12/DVAL16 \
    --proof-type prediction --time-instance 1,2,3,4 --exam-hash yes
```

!!! warning
    Proof generation (`--exam-hash no`) is resource-intensive and is restricted
    to a single `--time-instance`. Passing multiple instances without
    `--exam-hash yes` will result in an error.
