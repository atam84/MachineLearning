"""CNN de départ : formes, apprentissage minimal, sauvegarde et rechargement."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="PyTorch absent : uv sync --extra cpu")
pytestmark = pytest.mark.torch

from ml_lab.device import resolve_device  # noqa: E402
from ml_lab.models.cnn import SmallCNN, load_model, save_model  # noqa: E402


def test_forward_shape() -> None:
    model = SmallCNN().eval()
    with torch.no_grad():
        out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)
    assert torch.isfinite(out).all()


def test_short_training_reduces_loss() -> None:
    """Sur-apprentissage volontaire de 16 images : la perte doit nettement baisser."""
    torch.manual_seed(0)
    model = SmallCNN(dropout=0.0)
    x, y = torch.randn(16, 1, 28, 28), torch.randint(0, 10, (16,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    first = loss_fn(model(x), y).item()
    for _ in range(30):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5


def test_save_and_reload_give_same_predictions(tmp_path) -> None:
    torch.manual_seed(1)
    model = SmallCNN(channels=(8, 16), hidden=32).eval()
    x = torch.randn(3, 1, 28, 28)
    with torch.no_grad():
        before = model(x)
    path = tmp_path / "weights.pt"
    save_model(model, str(path))
    reloaded = load_model(str(path)).eval()
    with torch.no_grad():
        after = reloaded(x)
    assert reloaded.config() == model.config()
    torch.testing.assert_close(before, after)


def test_cpu_device_is_always_available() -> None:
    assert resolve_device("cpu").type == "cpu"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="aucun GPU CUDA utilisable")
def test_cuda_forward_matches_cpu() -> None:
    torch.manual_seed(2)
    model = SmallCNN().eval()
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        cpu_out = model(x)
        gpu_out = model.to("cuda")(x.to("cuda")).cpu()
    torch.testing.assert_close(cpu_out, gpu_out, rtol=1e-3, atol=1e-4)
