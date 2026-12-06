import random
from typing import Literal

from transformers import (
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from delphi import logger
from delphi.utils import decode_per_token

from ..config import SamplerConfig
from .latents import ActivatingExample, LatentRecord


def normalize_activations(
    examples: list[ActivatingExample], max_activation: float, eps: float = 1e-6
) -> list[ActivatingExample]:
    max_activation = max(max_activation, eps)
    for example in examples:
        example.normalized_activations = (
            (example.activations * 10 / max_activation).ceil().clamp(0, 10)
        )
    return examples


def split_quantiles(
    examples: list[ActivatingExample],
    n_quantiles: int,
    n_samples: int,
    seed: int = 22,
    exclude: list[ActivatingExample] | None = None,
) -> list[ActivatingExample]:
    """
    Randomly select n_samples examples spread over the quantiles, skipping the
    examples in `exclude`.

    Each quantile contributes n_samples // n_quantiles, and the remainder is
    spread over the quantiles so the total is n_samples rather than the nearest
    multiple below it. A request smaller than n_quantiles therefore takes one
    example from that many quantiles instead of none from any.

    The examples are split with the same cumulative bounds, so the
    len(examples) % n_quantiles weakest examples belong to a quantile instead
    of to none, and fewer examples than n_quantiles still leave some to sample.
    """
    random.seed(seed)

    excluded_ids = {id(example) for example in exclude or []}
    n_examples = len(examples)
    samples: list[ActivatingExample] = []
    for i in range(n_quantiles):
        # Cumulative counts, so the n_samples % n_quantiles extra samples land in
        # quantiles spaced across the range instead of bunching at the top.
        samples_per_quantile = (n_samples * (i + 1)) // n_quantiles - (
            n_samples * i
        ) // n_quantiles

        # Take an evenly spaced slice of the examples for the quantile. The
        # cumulative bounds make the slices cover every example.
        start = (n_examples * i) // n_quantiles
        end = (n_examples * (i + 1)) // n_quantiles
        quantile = [
            example
            for example in examples[start:end]
            if id(example) not in excluded_ids
        ]

        # Take a random sample of the examples.
        if len(quantile) < samples_per_quantile:
            sample = quantile
            logger.info(
                f"Quantile {i} has fewer than {samples_per_quantile} samples, using all"
            )
        else:
            sample = random.sample(quantile, samples_per_quantile)
        # set the quantile index
        for example in sample:
            example.quantile = i
        samples.extend(sample)

    return samples


def train(
    examples: list[ActivatingExample],
    max_activation: float,
    n_train: int,
    train_type: Literal["top", "random", "quantiles", "mix"],
    n_quantiles: int = 10,
    seed: int = 22,
    ratio_top: float = 0.2,
):
    match train_type:
        case "top":
            selected_examples = examples[:n_train]
            selected_examples = normalize_activations(selected_examples, max_activation)
            return selected_examples
        case "random":
            random.seed(seed)
            n_sample = min(n_train, len(examples))
            if n_sample < n_train:
                logger.warning(
                    "n_train is greater than the number of examples, using all examples"
                )
                selected_examples = examples
            else:
                selected_examples = random.sample(examples, n_train)
            selected_examples = normalize_activations(selected_examples, max_activation)
            return selected_examples
        case "quantiles":
            selected_examples = split_quantiles(examples, n_quantiles, n_train)
            selected_examples = normalize_activations(selected_examples, max_activation)
            return selected_examples
        case "mix":
            n_top = int(n_train * ratio_top)
            top_examples = examples[:n_top]
            quantiles_examples = split_quantiles(
                examples[n_top:],
                n_quantiles,
                n_train - n_top,
            )
            selected_examples = top_examples + quantiles_examples
            selected_examples = normalize_activations(selected_examples, max_activation)
            return selected_examples


def test(
    examples: list[ActivatingExample],
    max_activation: float,
    n_test: int,
    n_quantiles: int,
    test_type: Literal["quantiles"],
    exclude: list[ActivatingExample] | None = None,
):
    match test_type:
        case "quantiles":
            selected_examples = split_quantiles(
                examples, n_quantiles, n_test, exclude=exclude
            )
            selected_examples = normalize_activations(selected_examples, max_activation)
            return selected_examples


def sampler(
    record: LatentRecord,
    cfg: SamplerConfig,
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
):
    examples = record.examples
    max_activation = record.max_activation
    _train = train(
        examples,
        max_activation,
        cfg.n_examples_train,
        cfg.train_type,
        n_quantiles=cfg.n_quantiles,
        ratio_top=cfg.ratio_top,
    )
    # Moved tokenization to sampler to avoid tokenizing
    # examples that are not going to be used
    for example in _train:
        example.str_tokens = decode_per_token(tokenizer, example.tokens)
    record.train = _train
    if cfg.n_examples_test > 0:
        # Score the explanation on examples the explainer was not shown
        _test = test(
            examples,
            max_activation,
            cfg.n_examples_test,
            cfg.n_quantiles,
            cfg.test_type,
            exclude=_train,
        )
        for example in _test:
            example.str_tokens = decode_per_token(tokenizer, example.tokens)
        record.test = _test
    return record
