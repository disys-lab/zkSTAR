# API Reference

All public classes and functions in `src/` are documented here. Docstrings are
rendered automatically from the source code via `mkdocstrings`.

| Module | Contents |
|---|---|
| [KFLSTMModel](kflstm.md) | `FeedForwardDecoder`, `LSTMModel`, `KFLSTMModel` |
| [PredictionWrapper](prediction.md) | `PredictionWrapper` and its fixed-length forward methods |
| [HypothesisTest & Checks](hypothesis.md) | `Chi2CDFLookup`, `Chi2CDFLookupNonZKP`, `HypothesisTest`, `SVDReconstructionCheck`, `KalmanReconstructionCheck` |
| [zkSNARK Utilities](zksnark.md) | Setup, prove, witness, and I/O serialization functions |
| [Trainer](trainer.md) | `Trainer` — end-to-end training and proof orchestration |
