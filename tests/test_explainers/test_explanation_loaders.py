import json

import pytest

from delphi.explainers import random_explanation_loader
from delphi.latents import Latent, LatentRecord


def save_explanations(directory, latents):
    for latent in latents:
        (directory / f"{latent}.txt").write_text(json.dumps(f"label of {latent}"))


@pytest.mark.asyncio
async def test_random_explanation_is_never_the_latents_own(tmp_path):
    latents = [Latent("layers.0", 1), Latent("layers.0", 2)]
    save_explanations(tmp_path, latents)
    record = LatentRecord(latent=latents[0])

    labels = {
        (await random_explanation_loader(record, str(tmp_path))).explanation
        for _ in range(50)
    }

    assert labels == {f"label of {latents[1]}"}


@pytest.mark.asyncio
async def test_random_explanation_without_another_latent(tmp_path):
    latent = Latent("layers.0", 1)
    save_explanations(tmp_path, [latent])

    result = await random_explanation_loader(LatentRecord(latent=latent), str(tmp_path))

    assert result.explanation == "No explanation found"
