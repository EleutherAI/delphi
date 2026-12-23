import torch

from delphi.config import CacheConfig, ConstructorConfig, SamplerConfig
from delphi.latents import LatentCache, LatentDataset
from delphi.latents import loader as loader_module

HOOKPOINT = "layers.0"
CTX_LEN = 8
WIDTH = 10


def save_cache(save_dir, tokens: torch.Tensor, save_tokens: bool) -> CacheConfig:
    """Write a small cache to disk without running a model."""
    torch.manual_seed(0)
    latents = torch.rand(tokens.shape[0], CTX_LEN, WIDTH)
    latents[latents < 0.5] = 0.0

    cache_cfg = CacheConfig(batch_size=tokens.shape[0], cache_ctx_len=CTX_LEN)
    cache = LatentCache(
        None,  # type: ignore
        {},
        batch_size=cache_cfg.batch_size,
    )
    cache.cache.add(latents, tokens, 0, HOOKPOINT)
    cache.cache.save()
    cache.width = WIDTH

    cache.save_splits(n_splits=2, save_dir=save_dir, save_tokens=save_tokens)
    cache.save_config(save_dir, cache_cfg, "dummy-model")
    return cache_cfg


def test_dataset_reloads_tokens_when_cache_has_none(tmp_path, monkeypatch):
    """
    `save_splits(save_tokens=False)` leaves the tokens out of the cache, so the
    dataset has to tokenize the cached dataset again from the saved config.
    """
    tokens = torch.arange(4 * CTX_LEN).reshape(4, CTX_LEN)
    cache_cfg = save_cache(tmp_path, tokens, save_tokens=False)

    calls = []

    def fake_load_tokenized_data(ctx_len, tokenizer, *args, **kwargs):
        calls.append((ctx_len, args, kwargs))
        return tokens

    monkeypatch.setattr(loader_module, "load_tokenized_data", fake_load_tokenized_data)

    dataset = LatentDataset(
        raw_dir=tmp_path,
        sampler_cfg=SamplerConfig(),
        constructor_cfg=ConstructorConfig(),
        tokenizer=object(),  # type: ignore
        modules=[HOOKPOINT],
    )

    assert dataset.tokens is not None, "Tokens were not reloaded from the dataset"
    assert torch.equal(dataset.tokens, tokens)

    assert len(calls) == 1
    ctx_len, args, kwargs = calls[0]
    assert ctx_len == cache_cfg.cache_ctx_len
    assert args == (
        cache_cfg.dataset_repo,
        cache_cfg.dataset_split,
        cache_cfg.dataset_name,
    )
    assert kwargs == {"column_name": cache_cfg.dataset_column}


def test_dataset_uses_cached_tokens_when_present(tmp_path, monkeypatch):
    """Tokens stored in the cache stay the source of truth; nothing is reloaded."""
    tokens = torch.arange(4 * CTX_LEN).reshape(4, CTX_LEN)
    save_cache(tmp_path, tokens, save_tokens=True)

    def fail(*args, **kwargs):
        raise AssertionError("Tokens should come from the cache")

    monkeypatch.setattr(loader_module, "load_tokenized_data", fail)

    dataset = LatentDataset(
        raw_dir=tmp_path,
        sampler_cfg=SamplerConfig(),
        constructor_cfg=ConstructorConfig(),
        tokenizer=object(),  # type: ignore
        modules=[HOOKPOINT],
    )

    assert dataset.tokens is not None
    assert torch.equal(dataset.tokens, tokens)
