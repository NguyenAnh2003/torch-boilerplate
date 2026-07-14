import torch
from omegaconf import OmegaConf

from modules.utils.registry import build_model


def test_simple_cnn_forward_shape():
    cfg = OmegaConf.create({
        "target": "simple_cnn", "in_channels": 3, "base_channels": 8,
        "num_classes": 10, "dropout": 0.1,
    })
    model = build_model(cfg)
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10)


def test_resnet_forward_shape():
    cfg = OmegaConf.create({
        "target": "resnet", "variant": "resnet18", "num_classes": 10, "pretrained": False,
    })
    model = build_model(cfg)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    assert out.shape == (2, 10)


def test_unknown_model_raises():
    cfg = OmegaConf.create({"target": "does_not_exist"})
    try:
        build_model(cfg)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_model_is_trainable():
    cfg = OmegaConf.create({
        "target": "simple_cnn", "in_channels": 3, "base_channels": 8,
        "num_classes": 10, "dropout": 0.0,
    })
    model = build_model(cfg)
    x = torch.randn(2, 3, 32, 32)
    y = torch.randint(0, 10, (2,))
    out = model(x)
    loss = torch.nn.functional.cross_entropy(out, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
