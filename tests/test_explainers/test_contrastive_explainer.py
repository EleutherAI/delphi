import pytest
import torch

from delphi.clients.client import Client, Response
from delphi.explainers import ContrastiveExplainer
from delphi.latents import ActivatingExample, Latent, LatentRecord, NonActivatingExample


class RecordingClient(Client):
    def __init__(self):
        super().__init__("fake")
        self.prompts = []

    async def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return Response(text="[EXPLANATION]: cats")


@pytest.mark.asyncio
async def test_explains_record_with_non_activating_examples():
    record = LatentRecord(Latent("layers.0", 0))
    record.train = [
        ActivatingExample(
            tokens=torch.tensor([1, 2]),
            activations=torch.tensor([0.0, 1.0]),
            normalized_activations=torch.tensor([0.0, 10.0]),
            str_tokens=["the", " cat"],
        )
    ]
    record.not_active = [
        NonActivatingExample(
            tokens=torch.tensor([3, 4]),
            activations=torch.tensor([0.0, 0.0]),
            str_tokens=["the", " car"],
        )
    ]
    client = RecordingClient()

    result = await ContrastiveExplainer(client)(record)

    assert result.explanation == "cats"
    prompt = client.prompts[0][-1]["content"]
    assert "NON-ACTIVATING EXAMPLES:\nExample 1:  the car" in prompt
