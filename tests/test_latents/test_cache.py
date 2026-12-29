import json
import os
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file

from delphi.latents.cache import check_single_feature, generate_statistics_cache


def test_latent_locations(cache_setup: dict[str, Any]):
    """
    Test that the latent locations generated in memory have the expected
    shape and values.
    """
    cache = cache_setup["cache"]
    locations = cache.cache.latent_locations["layers.1"]
    max_values, _ = locations.max(axis=0)
    # Expected values based on the cache run
    assert max_values[0] == 5, "Expected first dimension max value to be 5"
    assert max_values[1] == 15, "Expected token ids to go up to 15"
    assert max_values[2] > 32700, "Expected latent dimension around 32768"


def test_split_files_created(cache_setup: dict[str, Any]):
    """
    Test that exactly 5 cache split files have been created.
    """
    save_dir = cache_setup["temp_dir"] / "layers.1"
    cache_files = [f for f in os.listdir(save_dir) if f.endswith(".safetensors")]
    assert len(cache_files) == 5, "Expected 5 split files in the cache directory"


def test_split_file_contents(cache_setup: dict[str, Any]):
    """
    Test that one of the split files (loaded via safetensors) holds convincing data:
    - latent locations and activations have the same number of entries,
    - tokens were correctly stored and match the input tokens.
    - latent max values are as expected.
    """
    save_dir = cache_setup["temp_dir"] / "layers.1"
    tokens = cache_setup["tokens"]
    # The directory also contains config.json; only tensor files are valid.
    cache_files = sorted(save_dir.glob("*.safetensors"))
    assert cache_files, "No safetensors cache splits found"
    saved_cache = load_file(str(cache_files[0]))

    locations = saved_cache["locations"]
    activations = saved_cache["activations"]
    saved_tokens = saved_cache["tokens"]

    assert len(locations) == len(
        activations
    ), "Mismatch between locations & activations entries"

    np.testing.assert_array_equal(
        saved_tokens,
        tokens[: len(saved_tokens)],
        err_msg="Tokens saved do not match the input tokens",
    )
    max_values = locations.max(axis=0)
    assert max_values[0] == 5, "Max batch index mismatch in saved file"
    assert max_values[1] == 15, "Max token value mismatch in saved file"
    assert max_values[2] > 6499, "Latent dimension mismatch in saved file"


def test_config_file(cache_setup: dict[str, Any]):
    """
    Test that the saved configuration file contains the correct parameters.
    """
    config_path = cache_setup["temp_dir"] / "layers.1" / "config.json"
    with open(config_path, "r") as f:
        config = json.load(f)
    cache_cfg = cache_setup["cache_cfg"]
    assert config["batch_size"] == cache_cfg.batch_size, "Config batch_size mismatch"
    assert config["cache_ctx_len"] == cache_cfg.cache_ctx_len, "ctx_len mismatch"
    assert config["n_tokens"] == cache_cfg.n_tokens, "Config n_tokens mismatch"


def interleave(n: int, every: int, common: int = 7) -> torch.Tensor:
    """`n` tokens which are all `common`, except for one in `every`."""
    tokens = torch.full((n,), common)
    tokens[every - 1 :: every] = torch.arange(100, 100 + n // every)
    return tokens


@pytest.mark.parametrize(
    "strong_tokens, weak_tokens, expected",
    [
        # (weak, strong) single token latent
        pytest.param(torch.full((200,), 7), torch.arange(200), (0, 1), id="strong"),
        pytest.param(torch.arange(200), torch.full((200,), 7), (0, 0), id="weakest"),
        # 95% of the activations are on one token, but not next to each other
        pytest.param(interleave(200, 20), torch.arange(200), (0, 1), id="spread"),
        # Only the 50 strongest activations are on one token
        pytest.param(
            torch.cat([torch.full((50,), 7), torch.arange(150)]),
            torch.arange(200),
            (1, 0),
            id="top_only",
        ),
    ],
)
def test_check_single_feature(strong_tokens, weak_tokens, expected):
    """Single token latents are determined by their strongest activations."""
    torch.manual_seed(0)
    tokens = torch.cat([strong_tokens, weak_tokens])
    activations = torch.linspace(10, 1, len(tokens))
    # Activations are cached in the order of the dataset
    order = torch.randperm(len(tokens))

    assert check_single_feature(activations[order], tokens[order]) == expected


def test_single_token_statistics():
    """Latent 0 fires on token 7, and weakly on others. Latent 1 only on others."""
    tokens = torch.arange(1000, 1400).reshape(4, 100)
    tokens[:, ::2] = 7
    batch, position = torch.meshgrid(torch.arange(4), torch.arange(100), indexing="ij")
    batch, position = batch.flatten(), position.flatten()
    is_common = position % 2 == 0
    latent_0 = torch.where(is_common, 5.0, 1.0)
    everywhere = torch.stack([batch, position, torch.zeros_like(batch)], dim=1)
    elsewhere = everywhere[~is_common] + torch.tensor([0, 0, 1])
    locations = torch.cat([everywhere, elsewhere])
    activations = torch.cat([latent_0, torch.ones(len(elsewhere))])

    statistics = generate_statistics_cache(tokens, locations, activations, width=4)

    assert statistics.frac_alive == 0.5
    assert statistics.frac_strong_single_token == 0.5
    assert statistics.frac_weak_single_token == 0
