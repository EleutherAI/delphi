import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import PreTrainedTokenizer

from delphi.config import ConstructorConfig, SamplerConfig
from delphi.latents.loader import LatentDataset


class _DummyTokenizer(PreTrainedTokenizer):
    def __init__(self):
        pass

    @property
    def vocab(self):
        return {"a": 0}

    def batch_decode(self, tokens):
        return [str(int(t)) for t in tokens]


def _write_two_shard_cache(root: Path) -> Path:
    raw_dir = root / "latents"
    mod_dir = raw_dir / "layer0"
    neighbours_dir = root / "neighbours"
    mod_dir.mkdir(parents=True)
    neighbours_dir.mkdir(parents=True)

    tokens = np.arange(32, dtype=np.int64).reshape(4, 8)
    # Shard 0_1 holds latent 0 active in window 0 (batch 0, pos 1).
    save_file(
        {
            "locations": np.array([[0, 1, 0]], dtype=np.int64),
            "activations": np.array([3.0], dtype=np.float32),
            "tokens": tokens,
        },
        str(mod_dir / "0_1.safetensors"),
    )
    # Shard 2_3 holds latent 2 (relative index 0) active in window 2 (batch 2, pos 3).
    save_file(
        {
            "locations": np.array([[2, 3, 0]], dtype=np.int64),
            "activations": np.array([7.0], dtype=np.float32),
            "tokens": tokens,
        },
        str(mod_dir / "2_3.safetensors"),
    )
    (mod_dir / "config.json").write_text(json.dumps({"model_name": "dummy"}))
    # Latent 0's neighbour is latent 2, which lives in the other shard.
    (neighbours_dir / "layer0-co-occurrence.json").write_text(
        json.dumps({"0": [[0.25, 2]]})
    )
    return raw_dir


def test_selected_latents_load_cross_shard_neighbours(tmp_path: Path):
    raw_dir = _write_two_shard_cache(tmp_path)

    dataset = LatentDataset(
        raw_dir=raw_dir,
        sampler_cfg=SamplerConfig(n_examples_train=1, n_examples_test=0),
        constructor_cfg=ConstructorConfig(
            example_ctx_len=8,
            min_examples=1,
            n_non_activating=1,
            non_activating_source="neighbours",
            neighbours_type="co-occurrence",
        ),
        tokenizer=_DummyTokenizer(),
        modules=["layer0"],
        latents={"layer0": torch.tensor([0])},
    )

    assert dataset.all_data["layer0"] is not None
    assert set(dataset.all_data["layer0"].keys()) == {0, 2}

    records = list(dataset)
    assert len(records) == 1
    assert len(records[0].not_active) == 1
    neg = records[0].not_active[0]
    assert neg.distance == -0.25
    assert neg.tokens.tolist() == list(range(16, 24))
    assert neg.activations[3].item() == 7.0


def test_selected_latents_preserve_buffer_filter_after_loading_all_data(
    tmp_path: Path,
):
    raw_dir = _write_two_shard_cache(tmp_path)

    dataset = LatentDataset(
        raw_dir=raw_dir,
        sampler_cfg=SamplerConfig(n_examples_train=1, n_examples_test=0),
        constructor_cfg=ConstructorConfig(
            example_ctx_len=8,
            min_examples=1,
            n_non_activating=1,
            non_activating_source="neighbours",
            neighbours_type="co-occurrence",
        ),
        tokenizer=_DummyTokenizer(),
        modules=["layer0"],
        latents={"layer0": torch.tensor([0])},
    )

    assert len(dataset.buffers) == 1
    assert dataset.buffers[0].latents is not None
    assert dataset.buffers[0].latents.tolist() == [0]
