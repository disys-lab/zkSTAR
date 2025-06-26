# lstm_model.py
import torch
import torch.nn as nn

class SimpleLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=8, output_size=2, num_layers=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: [batch, seq_len, input_size]
        output, _ = self.lstm(x)         # output: [batch, seq_len, hidden_size]
        output = self.fc(output[:, -1])  # take last time step only
        return output                    # [batch, output_size]

# export_onnx.py
import torch.onnx

model = SimpleLSTM()
model.eval()

dummy_input = torch.randn(1, 5, 4)  # batch_size=1, seq_len=5, input_size=4

torch.onnx.export(
    model,
    dummy_input,
    "simple_lstm.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    opset_version=13
)

import ezkl

model_path = "simple_lstm.onnx"
settings_path = "settings.json"
compiled_path = "compiled_model.ezkl"

# Generate settings (can override inputs)
ezkl.gen_settings(model_path, settings_path)

# Setup input (e.g., via input.json or here)
input_data = torch.randn(1, 5, 4)
ezkl.export_input(input_data.tolist(), "input.json")

# Compile the model
ezkl.compile_circuit(model_path, compiled_path, settings_path)

# Setup proving key and other artifacts
ezkl.setup(compiled_path, "pk.key", "vk.key")

# Prove and verify
ezkl.prove(compiled_path, "pk.key", "input.json", "proof.json", "witness.json")
ezkl.verify("proof.json", "vk.key")
