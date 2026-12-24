import numpy as np
import pytest
import torch
from transformers import PreTrainedTokenizer

from delphi.config import ConstructorConfig
from delphi.latents import ActivatingExample, Latent, LatentRecord
from delphi.latents.constructors import (
    constructor,
    faiss_non_activation_windows,
    pool_centered_activation_windows,
    random_non_activating_windows,
)
from delphi.latents.latents import ActivationData


def record(positives, negatives=()):
    return LatentRecord(
        latent=Latent("test", 0),
        test=positives,
        not_active=list(negatives),
        explanation="test",
    )


class Tokenizer(PreTrainedTokenizer):
    def __init__(self):
        pass

    @property
    def vocab(self):
        return {"zero": 0, "one": 1}

    def batch_decode(self, tokens):
        return [str(int(token)) for token in tokens]


def test_one_available_negative_window_retains_batch_dimension():
    examples = random_non_activating_windows(
        torch.tensor([0]), torch.tensor([[1, 2, 3]]), 1, Tokenizer()
    )
    assert len(examples) == 1
    assert examples[0].tokens.shape == (3,)


def test_random_negatives_do_not_duplicate_windows():
    examples = random_non_activating_windows(
        torch.arange(20), torch.arange(40).reshape(20, 2), 20, Tokenizer()
    )
    assert len({tuple(e.tokens.tolist()) for e in examples}) == 20


@pytest.mark.parametrize("center", [False, True])
def test_center_flag_selects_documented_constructor_branch(monkeypatch, center):
    import importlib

    module = importlib.import_module("delphi.latents.constructors")
    calls = []

    def pool(name):
        def run(**kwargs):
            calls.append(name)
            return torch.tensor([[1, 2, 3, 4]]), torch.tensor([[0.0, 1.0, 0.0, 0.0]])

        return run

    monkeypatch.setattr(module, "pool_max_activation_windows", pool("windows"))
    monkeypatch.setattr(module, "pool_centered_activation_windows", pool("centered"))
    constructor(
        record([]),
        ActivationData(torch.tensor([[0, 1, 0]]), torch.tensor([1.0])),
        ConstructorConfig(
            example_ctx_len=4,
            min_examples=0,
            n_non_activating=0,
            center_examples=center,
        ),
        torch.arange(8).reshape(1, 8),
        Tokenizer(),
    )
    assert calls == ["centered" if center else "windows"]


def test_constructor_with_exactly_one_nonactivating_window():
    item = constructor(
        record([]),
        ActivationData(torch.tensor([[0, 1, 0]]), torch.tensor([1.0])),
        ConstructorConfig(example_ctx_len=4, min_examples=0, n_non_activating=1),
        torch.arange(8).reshape(1, 8),
        Tokenizer(),
    )
    assert len(item.not_active) == 1
    assert item.not_active[0].tokens.tolist() == [4, 5, 6, 7]


def test_negative_sampling_does_not_reset_global_torch_rng():
    state = torch.random.get_rng_state().clone()
    random_non_activating_windows(
        torch.arange(3), torch.arange(6).reshape(3, 2), 2, Tokenizer()
    )
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize("center, expected_peak", [(False, 2), (True, 6)])
def test_centering_changes_the_actual_peak_offset(center, expected_peak):
    item = constructor(
        record([]),
        ActivationData(torch.tensor([[0, 10, 0]]), torch.tensor([1.0])),
        ConstructorConfig(
            example_ctx_len=8,
            min_examples=1,
            n_non_activating=0,
            center_examples=center,
        ),
        torch.arange(32).reshape(1, 32),
        Tokenizer(),
    )
    assert item.examples[0].activations.argmax().item() == expected_peak
    assert item.examples[0].tokens[expected_peak].item() == 10


def test_centered_constructor_without_interior_windows_returns_none():
    item = constructor(
        record([]),
        ActivationData(torch.tensor([[0, 1, 0]]), torch.tensor([1.0])),
        ConstructorConfig(
            example_ctx_len=4, min_examples=1, n_non_activating=0, center_examples=True
        ),
        torch.arange(4).reshape(1, 4),
        Tokenizer(),
    )
    assert item is None


def test_centered_windows_keep_activations_of_neighbouring_edge_windows():
    # Four windows of four tokens form one batch, so windows 0 and 3 sit at the
    # batch edges and cannot be centred themselves, but their activations still
    # fall inside the centred windows built around windows 1 and 2.
    tokens = torch.arange(16).reshape(4, 4)
    ctx_indices = torch.tensor([0, 1, 2])
    index_within_ctx = torch.tensor([3, 1, 0])
    activations = torch.tensor([2.0, 5.0, 3.0])
    token_windows, activation_windows = pool_centered_activation_windows(
        activations, tokens, 4, ctx_indices, index_within_ctx, 4
    )
    assert token_windows.tolist() == [[2, 3, 4, 5], [5, 6, 7, 8]]
    assert activation_windows.tolist() == [[0, 2, 0, 5], [5, 0, 0, 3]]


def test_faiss_cache_is_not_shared_between_latents(monkeypatch, tmp_path):
    import importlib

    module = importlib.import_module("delphi.latents.constructors")

    class Embedder:
        def encode(self, texts, **kwargs):
            return np.array([[float(text[0])] for text in texts], dtype=np.float32)

    monkeypatch.setattr(module, "get_model", lambda name: Embedder())
    monkeypatch.delenv("DELPHI_CACHE_DIR", raising=False)

    # Window i holds the token i. Both latents are inactive in 9 of the 10 windows and
    # share the first, middle and last of them.
    tokens = torch.arange(10).unsqueeze(1).expand(10, 2).contiguous()
    query = record([])
    query.examples = [ActivatingExample(torch.tensor([3, 3]), torch.ones(2))]

    def hard_negative(active_window):
        (example,) = faiss_non_activation_windows(
            available_indices=torch.tensor(
                [i for i in range(10) if i != active_window]
            ),
            record=query,
            tokens=tokens,
            ctx_len=2,
            tokenizer=Tokenizer(),
            n_not_active=1,
            cache_dir=str(tmp_path),
        )
        return example.tokens.tolist()

    assert hard_negative(active_window=1) == [3, 3]
    assert hard_negative(active_window=4) == [3, 3]
