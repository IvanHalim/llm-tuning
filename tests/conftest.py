import pytest
import torch

from llm_tuning.data import Corpus
from llm_tuning.model import ModelConfig


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


@pytest.fixture
def corpus():
    return Corpus({"train": [{"text": "red red red"}, {"text": "blue blue blue"}, {"text": "green green"}],
                   "validation": [{"text": "red green red"}, {"text": "blue red"}],
                   "test": [{"text": "green blue red"}]})


@pytest.fixture
def model_config():
    return ModelConfig(width=16, heads=2, layers=1, block_size=16, dropout=0.0)
