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

## Quickstart

```bash
# 1. Clean up any prior containers
bash zkstarctl.sh clean

# 2. Start the stats logger (background)
bash zkstarctl.sh utility-stats-logger

# 3. Generate witnesses — wait for this to finish
bash zkstarctl.sh utility-gen-witness

# 4. Start the prover, then run the regulator
bash zkstarctl.sh utility-prover
bash zkstarctl.sh regulator
```

Runs the prediction circuit on the HAI dataset with `dval_scale12/DVAL16` at
time instance 4. See the [full documentation](https://disyslab.github.io/zkSTAR)
for custom datasets, configs, hypothesis testing, and training.

**Prerequisites:** Docker ≥ 24 with Compose v2, a Docker Hub account
(`docker login` before first run).

---

## Documentation

| Section | Link |
|---|---|
| Installation | [docs/installation](https://your-org.github.io/zkSTAR/installation) |
| Architecture | [docs/architecture](https://your-org.github.io/zkSTAR/architecture) |
| Training guide | [docs/training](https://your-org.github.io/zkSTAR/training) |
| zkstarctl reference | [docs/usage/zkstarctl](https://your-org.github.io/zkSTAR/usage/zkstarctl) |
| Regulator guide | [docs/usage/regulator](https://your-org.github.io/zkSTAR/usage/regulator) |
| Configuration reference | [docs/config](https://your-org.github.io/zkSTAR/config) |
| API reference | [docs/api](https://your-org.github.io/zkSTAR/api) |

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
