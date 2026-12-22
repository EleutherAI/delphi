import asyncio
import math
from types import SimpleNamespace

import numpy as np

from delphi.explainers.orchestration import score_value
from delphi.latents.latents import Latent, LatentRecord
from delphi.scorers.scorer import ScorerResult
from delphi.scorers.simulator.simulation.data_models import ActivationRecord
from delphi.scorers.simulator.simulation.scoring import simulate_and_score
from delphi.scorers.simulator.simulation.simulator import NeuronSimulator
from delphi.scorers.simulator.simulation.types import SequenceSimulation


class _FixedSimulator(NeuronSimulator):
    """Returns a fixed prediction per sequence; None means the simulation failed."""

    def __init__(self, predictions):
        self.predictions = predictions

    async def simulate(self, tokens):
        predicted = self.predictions[tuple(tokens)]
        return SequenceSimulation(
            tokens=list(tokens),
            expected_activations=[float(x) for x in predicted or [0] * len(tokens)],
            activation_scale=None,
            failed=predicted is None,
        )


class _Client:
    def __init__(self, text=None):
        self.text = text

    async def generate(self, prompt, **kwargs):
        if self.text is None:
            raise RuntimeError("server unavailable")
        return SimpleNamespace(text=self.text)


def _simulate(client, use_logprobs=False):
    simulator = NeuronSimulator(client, "numbers", use_logprobs=use_logprobs)
    return asyncio.run(simulator.simulate(["a", "b"]))


def test_a_failed_simulation_is_marked_failed():
    assert _simulate(_Client(), use_logprobs=True).failed
    for reply in (
        "not json",
        '{"other": []}',
        '{"activations": [{"token": "a", "activation": 1}]}',
        '{"activations": [{"token": "a", "activation": 1}, {"token": "b"}]}',
        '{"activations": [{"token": "a", "activation": 1},'
        ' {"token": "b", "activation": 11}]}',
    ):
        assert _simulate(_Client(reply)).failed, reply


def test_a_valid_json_simulation_is_not_failed():
    result = _simulate(
        _Client(
            '{"activations": [{"token": "a", "activation": 0},'
            ' {"token": "b", "activation": 7.5}]}'
        )
    )
    assert not result.failed
    assert result.expected_activations == [0.0, 7.5]


def test_failed_sequences_are_left_out_of_the_correlation():
    scored_on = {
        ("a", "b", "c"): ([0, 10, 0], [0, 9, 1]),
        ("d", "e", "f"): ([10, 0, 0], None),
        ("g", "h", "i"): ([0, 0, 0], [1, 0, 0]),
        ("j", "k", "l"): ([0, 0, 0], None),
    }
    simulator = _FixedSimulator({t: p for t, (_, p) in scored_on.items()})
    active = [
        ActivationRecord(list(t), [float(x) for x in scored_on[t][0]], quantile=0)
        for t in list(scored_on)[:2]
    ]
    inactive = [
        ActivationRecord(list(t), [float(x) for x in scored_on[t][0]], quantile=-1)
        for t in list(scored_on)[2:]
    ]
    results = asyncio.run(simulate_and_score(simulator, active, inactive))
    overall = next(r for r in results if r.distance == 0)

    expected = np.corrcoef([0, 10, 0, 0, 0, 0], [0, 9, 1, 1, 0, 0])[0, 1]
    assert overall.ev_correlation_score == float(expected)
    assert overall.failed_count == 2
    quantile = next(r for r in results if r.distance == 1)
    assert quantile.failed_count == 1
    failed = [s for s in overall.scored_sequence_simulations if s.simulation.failed]
    assert [s.ev_correlation_score for s in failed] == ["nan", "nan"]


def test_a_group_where_every_simulation_failed_has_no_correlation():
    simulator = _FixedSimulator({("a", "b"): None, ("c", "d"): None})
    active = [ActivationRecord(["a", "b"], [0.0, 10.0], quantile=0)]
    inactive = [ActivationRecord(["c", "d"], [0.0, 0.0], quantile=-1)]
    results = asyncio.run(simulate_and_score(simulator, active, inactive))
    assert all(r.ev_correlation_score == "nan" for r in results)
    assert {r.distance: r.failed_count for r in results} == {0: 2, 1: 1}


def test_explanation_search_rejects_a_score_with_failed_simulations():
    record = LatentRecord(Latent("layers.0", 0))
    ok = SimpleNamespace(distance=0, ev_correlation_score=0.7, failed_count=0)
    failed = SimpleNamespace(distance=0, ev_correlation_score=0.9, failed_count=1)
    assert score_value(ScorerResult(record, [ok])) == 0.7
    assert score_value(ScorerResult(record, [failed])) == -math.inf
