import onnx

model = onnx.load("network.onnx")

print("IR version:", model.ir_version)
print("Producer name:", model.producer_name)
print("Inputs:", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])
print("Outputs:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])
print("Initializers:", [init.name for init in model.graph.initializer])
print("Number of nodes in the graph:", len(model.graph.node))
