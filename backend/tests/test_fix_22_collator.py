import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import pytest


class FakeLanguageModelingCollator:
    def __init__(self, tokenizer, mlm=False):
        self.tokenizer = tokenizer
        self.mlm = mlm

    def torch_call(self, examples):
        input_ids = np.array(examples)
        labels = input_ids.copy()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {"input_ids": input_ids, "labels": labels}


@pytest.fixture
def collator_class():
    transformers = ModuleType("transformers")
    transformers.DataCollatorForLanguageModeling = FakeLanguageModelingCollator
    path = Path(__file__).parents[1] / "finetuning" / "completion_collator.py"
    spec = importlib.util.spec_from_file_location("fix_22_completion_collator", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"transformers": transformers}):
        spec.loader.exec_module(module)
    return module.DataCollatorForCompletionOnlyLM


def make_collator(collator_class, instruction_template, ignore_index=-100):
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=99, decode=str)
    return collator_class(
        response_template=[2, 3],
        instruction_template=instruction_template,
        tokenizer=tokenizer,
        ignore_index=ignore_index,
    )


@pytest.mark.parametrize("instruction_template", [None, [1]])
def test_rejects_batch_with_missing_response_markers(collator_class, instruction_template):
    collator = make_collator(collator_class, instruction_template)
    with pytest.warns(UserWarning, match="Could not find response key"):
        with pytest.raises(ValueError, match="no trainable response tokens"):
            collator.torch_call([[1, 5, 6], [1, 7, 8]])


@pytest.mark.parametrize("instruction_template", [None, [1]])
@pytest.mark.parametrize("ignore_index", [-100, -1])
def test_rejects_response_marker_without_response_tokens(collator_class, instruction_template, ignore_index):
    collator = make_collator(collator_class, instruction_template, ignore_index)
    with pytest.raises(ValueError, match="no trainable response tokens"):
        collator.torch_call([[1, 2, 3, 0]])


def test_rejects_batch_with_missing_instruction_markers(collator_class):
    collator = make_collator(collator_class, [1])
    with pytest.warns(UserWarning, match="Could not find instruction key"):
        with pytest.raises(ValueError, match="no trainable response tokens"):
            collator.torch_call([[4, 2, 3, 5]])


@pytest.mark.parametrize("instruction_template", [None, [1]])
def test_mixed_batch_keeps_valid_response_labels(collator_class, instruction_template):
    collator = make_collator(collator_class, instruction_template)
    with pytest.warns(UserWarning, match="Could not find response key"):
        batch = collator.torch_call([[1, 2, 3, 5, 0], [1, 4, 5, 6, 0]])
    assert batch["labels"].tolist() == [
        [-100, -100, -100, 5, -100],
        [-100, -100, -100, -100, -100],
    ]


def test_multiturn_batch_preserves_only_response_labels(collator_class):
    collator = make_collator(collator_class, [1])
    batch = collator.torch_call([[1, 4, 2, 3, 5, 1, 6, 2, 3, 7]])
    assert batch["labels"].tolist() == [[-100, -100, -100, -100, 5, -100, -100, -100, -100, 7]]
