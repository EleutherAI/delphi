import asyncio

from delphi.clients.client import Client, Response
from delphi.scorers.classifier.intruder import IntruderScorer, IntruderSentence


class _Client(Client):
    def __init__(self, text=None):
        super().__init__("fake")
        self.text = text

    async def generate(self, prompt, **kwargs):
        if self.text is None:
            raise RuntimeError("server unavailable")
        return Response(text=self.text)


def _sample():
    return IntruderSentence(
        examples=["a", "b", "c"],
        intruder_index=2,
        chosen_quantile=0,
        activations=[[1.0], [1.0], [0.0]],
        tokens=[["a"], ["b"], ["c"]],
        intruder_distance=-1.0,
    )


def _judge(client):
    scorer = IntruderScorer(client, n_examples_shown=3)
    return asyncio.run(scorer._generate(_sample()))


def test_no_usable_answer_is_neither_right_nor_wrong():
    for client in (_Client(), _Client("no marker"), _Client("[RESPONSE]: 7")):
        result = _judge(client)
        assert result.correct is None
        assert result.prediction is None
        assert result.sample == _sample()
        assert result.correct_index == 2


def test_answers_are_still_scored():
    right = _judge(_Client("the third one [RESPONSE]: 2"))
    wrong = _judge(_Client("the first one [RESPONSE]: 0"))
    assert (right.prediction, right.correct) == (2, True)
    assert (wrong.prediction, wrong.correct) == (0, False)


def test_query_returns_the_unjudged_sample():
    # __call__ returns _query's results unchanged as the ScorerResult score
    scorer = IntruderScorer(_Client(), n_examples_shown=3)
    (result,) = asyncio.run(scorer._query([_sample()]))
    assert result.correct is None
    assert result.sample == _sample()
