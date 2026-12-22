import pytest
import torch
from sparsify import SparseCoder, SparseCoderConfig

from delphi.latents.neighbours import NeighbourCalculator


@pytest.fixture
def autoencoder(monkeypatch):
    # The similarities are computed on the GPU, which the tests can't rely on
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    torch.manual_seed(0)
    return SparseCoder(8, SparseCoderConfig(num_latents=50, k=4))


def limit_memory(monkeypatch, max_rows: int) -> list[int]:
    """Run out of memory on similarity matrices with more than `max_rows` rows."""
    topk, rows = torch.topk, []

    def limited_topk(matrix, *args, **kwargs):
        rows.append(len(matrix))
        if len(matrix) > max_rows:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return topk(matrix, *args, **kwargs)

    monkeypatch.setattr(torch, "topk", limited_topk)
    return rows


@pytest.mark.parametrize("method", ["encoder_similarity", "decoder_similarity"])
@pytest.mark.parametrize("max_rows", [50, 20, 1])
def test_similarity_neighbours_do_not_depend_on_memory(
    autoencoder, monkeypatch, method, max_rows
):
    weights = (
        autoencoder.encoder.weight
        if method == "encoder_similarity"
        else autoencoder.W_dec
    )
    similarity = torch.nn.functional.cosine_similarity(
        weights[:, None], weights[None], dim=-1
    )
    expected = similarity.fill_diagonal_(-2).topk(5, dim=1)
    rows = limit_memory(monkeypatch, max_rows)

    calculator = NeighbourCalculator(autoencoder=autoencoder, number_of_neighbours=5)
    calculator.populate_neighbour_cache(method)

    assert max_rows == 50 or rows[0] > max_rows, "The full matrix is tried first"
    assert sorted(calculator.neighbour_cache) == list(range(50))
    for latent, neighbours in calculator.neighbour_cache.items():
        values, indices = zip(*neighbours)
        assert list(indices) == expected.indices[latent].tolist()
        assert values == pytest.approx(expected.values[latent].tolist(), abs=1e-5)


def test_similarity_neighbours_without_enough_memory(autoencoder, monkeypatch):
    limit_memory(monkeypatch, 0)

    calculator = NeighbourCalculator(autoencoder=autoencoder, number_of_neighbours=5)
    with pytest.raises(ValueError, match="enough memory"):
        calculator.populate_neighbour_cache("encoder_similarity")


def test_other_errors_are_not_reported_as_missing_memory(autoencoder):
    # More neighbours than latents
    calculator = NeighbourCalculator(autoencoder=autoencoder, number_of_neighbours=50)
    with pytest.raises(RuntimeError, match="out of range"):
        calculator.populate_neighbour_cache("encoder_similarity")
