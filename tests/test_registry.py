from modules.utils.registry import build_model
from omegaconf import OmegaConf

def test_register_model():
    cfg = OmegaConf.create({
        "target": "simple_cnn", "in_channels": 3, "base_channels": 8,
        "num_classes": 10, "dropout": 0.1
    })

    model = build_model(cfg)
    print(model)

def test_register_data():
    pass