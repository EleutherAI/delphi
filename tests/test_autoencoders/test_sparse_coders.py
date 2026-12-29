import pytest
import torch
import torch.nn as nn
from sparsify import SparseCoder, SparseCoderConfig
from transformers import PreTrainedModel

from delphi.config import RunConfig

# Import the function to be tested
from delphi.sparse_coders import load_hooks_sparse_coders, load_sparse_coders
from delphi.sparse_coders.load_sparsify import sae_dense_latents


# A simple dummy run configuration for testing.
class DummyRunConfig:
    def __init__(self, sparse_model, hookpoints, random=False):
        self.sparse_model = sparse_model
        self.hookpoints = hookpoints
        self.random = random
        # Additional required fields can be added here if needed.
        self.model = "dummy_model"
        self.hf_token = ""

    @property
    def __class__(self) -> type:  # type: ignore
        return RunConfig


class DummyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Identity()

    def forward(self, x):
        return self.mlp(x)


# A minimal dummy model
class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dtype = torch.float32
        # For the sparsify branch, assume the model has an attribute named as the hook.
        self.layers = nn.ModuleList([DummyLayer() for _ in range(4)])
        # While we force the gemmascope hookpoint in the loader
        self.device = "cpu"

    def forward(self, x):
        return x

    @property
    def __class__(self) -> type:  # type: ignore
        return PreTrainedModel


@pytest.fixture
def dummy_model():
    return DummyModel()


@pytest.fixture
def run_cfg_sparsify():
    # The 'sparse_model' string should NOT start with "google/gemma-scope" in order
    # to trigger the sparsify branch.
    return DummyRunConfig(
        sparse_model="EleutherAI/sae-pythia-70m-32k",
        hookpoints=["layers.4.mlp", "layers.0"],
        random=False,
    )


@pytest.fixture
def run_cfg_gemma():
    # The 'sparse_model' string here starts with "google/gemma-scope" to trigger
    # the gemma branch.
    # The hookpoint must be in the format "layers_{layer}/width_{size}/average_l0_{l0}"
    return DummyRunConfig(
        sparse_model="google/gemma-scope-2b-pt-res/",
        hookpoints=[
            "layer_12/width_131k/average_l0_67",
            "layer_12/width_16k/average_l0_22",
        ],
        random=False,
    )


def test_retrieve_autoencoders_from_sparsify(dummy_model, run_cfg_sparsify):
    """
    Tests that load_hooks_sparse_coders retrieves autoencoders from Sparsify.
    """
    hookpoint_to_sparse_encode, _ = load_hooks_sparse_coders(
        dummy_model, run_cfg_sparsify
    )
    # Verify that we received a dictionary of autoencoders.
    assert (
        isinstance(hookpoint_to_sparse_encode, dict)
        and len(hookpoint_to_sparse_encode) > 0
    ), "No autoencoders retrieved from the Sparsify branch."

    # Validate that at least one autoencoder is callable.
    for key, autoencoder in hookpoint_to_sparse_encode.items():
        dummy_input = torch.randn(2, 512)
        try:
            _ = autoencoder(dummy_input)
        except Exception as e:
            pytest.fail(
                f"Autoencoder '{key}' from the Sparsify branch failed when called:"
                f"\n{repr(e)}"
            )
        # Optionally, further tests can check output shapes or values.


def test_retrieve_autoencoders_from_gemma(dummy_model, run_cfg_gemma):
    """
    Tests that load_hooks_sparse_coders retrieves autoencoders from Gemma.
    """
    hookpoint_to_sparse_encode, transcode = load_hooks_sparse_coders(
        dummy_model, run_cfg_gemma
    )
    # Verify that we received a dictionary of autoencoders.
    assert (
        isinstance(hookpoint_to_sparse_encode, dict)
        and len(hookpoint_to_sparse_encode) > 0
    ), "No autoencoders retrieved from the Gemma branch."

    # Validate that at least one autoencoder is callable.
    for key, autoencoder in hookpoint_to_sparse_encode.items():
        dummy_input = torch.randn(2, 2304)
        try:
            _ = autoencoder(dummy_input)
        except Exception as e:
            pytest.fail(
                f"Autoencoder '{key}' from the Gemma branch failed when called:"
                f"\n{repr(e)}"
            )


def test_load_sparse_coders_forwards_random_and_compile(monkeypatch):
    """Ensure random and compile flags are forwarded for the sparsify path."""
    captured: dict[str, object] = {}

    def fake_loader(name, hookpoints, device, random=False, compile=False):
        captured["name"] = name
        captured["hookpoints"] = hookpoints
        captured["device"] = device
        captured["random"] = random
        captured["compile"] = compile
        return {"layers.0": object()}

    monkeypatch.setattr(
        "delphi.sparse_coders.sparse_model.load_sparsify_sparse_coders",
        fake_loader,
    )

    cfg = DummyRunConfig(
        sparse_model="EleutherAI/sae-pythia-70m-32k",
        hookpoints=["layers.0"],
        random=True,
    )

    result = load_sparse_coders(cfg, device="cpu", compile=True)

    assert isinstance(result, dict)
    assert captured == {
        "name": "EleutherAI/sae-pythia-70m-32k",
        "hookpoints": ["layers.0"],
        "device": "cpu",
        "random": True,
        "compile": True,
    }


def test_load_sparse_coders_requires_random_field():
    """The run config must explicitly provide a random field."""

    class MissingRandomRunConfig:
        sparse_model = "EleutherAI/sae-pythia-70m-32k"
        hookpoints = ["layers.0"]

        @property
        def __class__(self) -> type:  # type: ignore
            return RunConfig

    with pytest.raises(AttributeError):
        load_sparse_coders(MissingRandomRunConfig(), device="cpu")


@pytest.fixture
def local_sparse_coders(tmp_path):
    """A sparsify checkpoint directory, named after the model it was trained on."""
    path = tmp_path / "gemma-3-270m-sae"
    cfg = SparseCoderConfig(num_latents=32, k=4)
    for hookpoint in ("layers.0", "layers.1"):
        SparseCoder(16, cfg).save_to_disk(path / hookpoint)
    return path


@pytest.mark.parametrize("random", [False, True])
def test_local_sparse_coders_are_moved_to_device(local_sparse_coders, random):
    """The meta device stands in for a GPU, to check the placement on any machine."""
    cfg = DummyRunConfig(str(local_sparse_coders), ["layers.0", "layers.1"], random)

    sparse_coders = load_sparse_coders(cfg, device="meta")

    assert list(sparse_coders) == ["layers.0", "layers.1"]
    for sparse_coder in sparse_coders.values():
        assert {p.device.type for p in sparse_coder.parameters()} == {"meta"}


def test_local_directory_named_after_gemma_uses_sparsify(
    dummy_model, local_sparse_coders
):
    cfg = DummyRunConfig(str(local_sparse_coders), ["layers.0"])

    hooks, transcode = load_hooks_sparse_coders(dummy_model, cfg)

    assert not transcode
    assert hooks["layers.0"](torch.randn(2, 3, 16)).shape == (2, 3, 32)


@pytest.mark.parametrize("transcode", [False, True])
@pytest.mark.parametrize("model_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("coder_dtype", [torch.bfloat16, torch.float32])
def test_dense_latents_with_different_dtypes(transcode, model_dtype, coder_dtype):
    """Models are loaded in bfloat16 when possible, whatever the coder's dtype is."""
    cfg = SparseCoderConfig(num_latents=32, k=4, transcode=transcode)
    sparse_coder = SparseCoder(16, cfg, dtype=coder_dtype)
    x = torch.randn(2, 3, 16, dtype=model_dtype)

    latents = sae_dense_latents(x, sparse_coder)

    encoded = sparse_coder.encode(x.to(coder_dtype).reshape(-1, 16))
    expected = torch.zeros(6, 32, dtype=model_dtype).scatter_(
        -1, encoded.top_indices, encoded.top_acts.to(model_dtype)
    )
    assert latents.dtype == model_dtype
    torch.testing.assert_close(latents, expected.reshape(2, 3, 32))
