import torch
from src.model import build_model

def test_model_output_shape():
    model = build_model(num_classes=4, pretrained=False)
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, 4)

def test_invalid_class_count():
    try:
        build_model(num_classes=1, pretrained=False)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for one class")
