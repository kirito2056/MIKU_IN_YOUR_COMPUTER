import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from finetuning import train_lora_gemma4 as training


class FakeDataset(list):
    column_names = ["text"]

    @classmethod
    def from_list(cls, rows):
        return cls(rows)

    def map(self, function, batched, remove_columns):
        result = function({"text": [row["text"] for row in self]})
        return FakeDataset([{"input_ids": token_ids} for token_ids in result["input_ids"]])


class FakeTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"

    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"{item['role']}={item['content']}\n" for item in messages)

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[ord(character) for character in text] for text in texts]}

    def decode(self, token_ids, **kwargs):
        return "".join(chr(token_id) for token_id in token_ids)


@pytest.fixture
def records():
    return [
        {"messages": [{"role": "user", "content": "hello"}]},
        {"messages": [
            {"role": "system", "content": "existing"},
            {"role": "user", "content": "hello"},
        ]},
    ]


@pytest.fixture
def dataset_dependencies(monkeypatch, records):
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=FakeDataset))

    def load_records(path, sources=None):
        if sources is not None:
            sources.extend(["first", "second"])
        return records

    monkeypatch.setattr(training, "load_chat_records", load_records)
    return FakeTokenizer()


@pytest.mark.parametrize("ratio", [-0.1, 1.1, 50, float("nan"), float("inf")])
def test_invalid_system_prompt_ratio_is_rejected(dataset_dependencies, ratio):
    with pytest.raises(ValueError):
        training.load_and_prepare_dataset("unused", dataset_dependencies, system_prompt_ratio=ratio)


@pytest.mark.parametrize("ratio, injected", [(0, 0), (1, 1)])
def test_prompt_reporting_counts_insertions_and_existing_messages(
    dataset_dependencies, capsys, ratio, injected
):
    dataset = training.load_and_prepare_dataset(
        "unused", dataset_dependencies, max_seq_length=10000, system_prompt_ratio=ratio
    )
    text = [dataset_dependencies.decode(row["input_ids"]) for row in dataset]
    assert (training.MIKU_SYSTEM_PROMPT in text[0]) == bool(injected)
    assert "system=existing" in text[1]
    output = capsys.readouterr().out
    assert f"{injected}/2" in output
    assert "기존 시스템 메시지: 1개" in output
    assert f"시스템 메시지 없음: {1 - injected}개" in output


@pytest.fixture
def main_dependencies(monkeypatch, tmp_path, dataset_dependencies):
    rng = random.Random()
    events = []
    fractions = []
    arguments = []
    cuda = SimpleNamespace(
        is_available=lambda: False,
        device_count=lambda: 2,
        get_device_properties=lambda device: SimpleNamespace(total_memory=(8 + 8 * device) * 1024**3),
        get_device_name=lambda device: f"GPU {device}",
        set_per_process_memory_fraction=lambda fraction, device: fractions.append((fraction, device)),
        is_bf16_supported=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=cuda, bfloat16="bfloat16", float16="float16", float32="float32"
    ))

    def set_seed(seed):
        events.append(("seed", seed))
        rng.seed(seed)

    def get_peft_model(model, config):
        events.append(("lora", rng.random()))
        return model

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        LoraConfig=lambda **kwargs: kwargs,
        get_peft_model=get_peft_model,
        prepare_model_for_kbit_training=lambda model, **kwargs: model,
    ))

    def training_arguments(**kwargs):
        arguments.append(kwargs)
        return SimpleNamespace(**kwargs)

    class FakeTrainer:
        def __init__(self, **kwargs):
            self.args = kwargs["args"]

        def train(self):
            pass

        def save_model(self):
            Path(self.args.output_dir).mkdir(parents=True, exist_ok=True)

    processor = SimpleNamespace(tokenizer=dataset_dependencies, save_pretrained=Mock())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForMultimodalLM=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: SimpleNamespace(config=SimpleNamespace())
        ),
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kwargs: processor),
        BitsAndBytesConfig=lambda **kwargs: kwargs,
        Trainer=FakeTrainer,
        TrainingArguments=training_arguments,
        set_seed=set_seed,
    ))
    monkeypatch.setattr(training, "BACKEND_DIR", tmp_path)
    monkeypatch.setattr(training, "resolve_backend_path", lambda path: tmp_path / path)
    monkeypatch.setattr(training, "resolve_model_path", lambda path: tmp_path / path)
    monkeypatch.setattr(training, "build_collator", lambda tokenizer: None)
    monkeypatch.setattr(training, "print_trainable_parameters", lambda model: None)
    return SimpleNamespace(cuda=cuda, events=events, fractions=fractions, arguments=arguments)


def run_main(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["train_lora_gemma4.py", "--max_seq_length", "10000", *arguments])
    training.main()


def test_cpu_uses_torch_optimizer_and_seeds_before_lora(monkeypatch, main_dependencies):
    run_main(monkeypatch, "--seed", "123")
    assert main_dependencies.arguments[0]["optim"] == "adamw_torch"
    assert main_dependencies.events[0] == ("seed", 123)
    assert main_dependencies.events[1][0] == "lora"
    assert main_dependencies.events[1][1] == random.Random(123).random()


def test_vram_limit_applies_to_every_gpu(monkeypatch, main_dependencies):
    main_dependencies.cuda.is_available = lambda: True
    run_main(monkeypatch, "--max_vram_gb", "4")
    assert {device for _, device in main_dependencies.fractions} == {0, 1}
    allocated_budget = 0
    for fraction, device in main_dependencies.fractions:
        total_memory = main_dependencies.cuda.get_device_properties(device).total_memory
        assert 0 < fraction <= 1
        allocated_budget += fraction * total_memory
    assert allocated_budget == pytest.approx(4 * 1024**3)
    assert main_dependencies.arguments[0]["optim"] == "paged_adamw_8bit"


def test_explicit_default_output_path_is_preserved(monkeypatch, tmp_path, main_dependencies):
    run_main(monkeypatch, "--output_dir", "models/outputs/miku_gemma4")
    output_dir = tmp_path / "models/outputs/miku_gemma4"
    assert main_dependencies.arguments[0]["output_dir"] == str(output_dir)
    assert json.loads((output_dir / "metadata.json").read_text())["seed"] == 42


def test_omitted_output_path_is_versioned(monkeypatch, tmp_path, main_dependencies):
    run_main(monkeypatch)
    assert main_dependencies.arguments[0]["output_dir"] == str(tmp_path / "models/outputs/miku_gemma4_v1")


def test_preview_reuses_training_prompt_choice(monkeypatch, main_dependencies, capsys):
    run_main(monkeypatch, "--system_prompt_ratio", "0")
    output = capsys.readouterr().out
    preview = output.split("채팅 템플릿 샘플 (학습 전 확인):", 1)[1].split("📥 모델 로딩 중...", 1)[0]
    assert "user=hello" in preview
    assert "system=" not in preview


def test_invalid_cli_ratio_exits_before_loading(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_lora_gemma4.py", "--system_prompt_ratio", "50"])
    with pytest.raises(SystemExit) as error:
        training.main()
    assert error.value.code == 2
