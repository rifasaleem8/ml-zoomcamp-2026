import onnxruntime as ort

session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"]
)

for item in session.get_inputs():
    print("Input name:", item.name)
    print("Input shape:", item.shape)
    print("Input type:", item.type)

for item in session.get_outputs():
    print("Output name:", item.name)
    print("Output shape:", item.shape)
    print("Output type:", item.type)