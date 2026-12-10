import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from finetuning import test_model as model_test


@pytest.fixture
def loader_dependencies(monkeypatch, tmp_path):
    torch = ModuleType("torch")
    torch.float16 = "float16"
    torch.bfloat16 = "bfloat16"
    torch.float32 = "float32"
    torch.cuda = SimpleNamespace(
        is_available=Mock(return_value=True),
        is_bf16_supported=Mock(return_value=True),
        get_device_properties=Mock(return_value=SimpleNamespace(total_memory=8 * 1024**3)),
    )
    tokenizer = SimpleNamespace(pad_token=None, eos_token="<eos>")
    processor = SimpleNamespace(tokenizer=tokenizer)
    base_model = SimpleNamespace()
    adapted_model = SimpleNamespace(base_model=base_model)
    empty_model = SimpleNamespace(tie_weights=Mock(), _no_split_modules=["DecoderLayer"])
    transformers = ModuleType("transformers")
    transformers.AutoModelForMultimodalLM = SimpleNamespace(
        from_pretrained=Mock(return_value=base_model),
        from_config=Mock(return_value=empty_model),
    )
    transformers.AutoConfig = SimpleNamespace(from_pretrained=Mock(return_value=object()))
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=Mock(return_value=processor))
    transformers.BitsAndBytesConfig = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
    peft = ModuleType("peft")
    peft.PeftModel = SimpleNamespace(from_pretrained=Mock(return_value=adapted_model))
    accelerate = ModuleType("accelerate")
    accelerate.init_empty_weights = Mock(side_effect=nullcontext)
    accelerate.infer_auto_device_map = Mock(
        return_value={"model.layers.0": 0, "model.layers.1": "cpu", "lm_head": "disk"}
    )
    psutil = ModuleType("psutil")
    psutil.virtual_memory = Mock(return_value=SimpleNamespace(available=8 * 1024**3))
    for name, module in {
        "torch": torch,
        "transformers": transformers,
        "peft": peft,
        "accelerate": accelerate,
        "psutil": psutil,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(model_test.tempfile, "gettempdir", lambda: str(tmp_path))
    return SimpleNamespace(
        torch=torch,
        model_loader=transformers.AutoModelForMultimodalLM.from_pretrained,
        processor_loader=transformers.AutoProcessor.from_pretrained,
        adapter_loader=peft.PeftModel.from_pretrained,
        quantization=transformers.BitsAndBytesConfig,
        infer_device_map=accelerate.infer_auto_device_map,
        empty_model=empty_model,
        base_model=base_model,
        adapted_model=adapted_model,
        tokenizer=tokenizer,
        processor=processor,
    )


@pytest.mark.parametrize("bf16_supported, expected_dtype", [(True, "bfloat16"), (False, "float16")])
def test_quantization_matches_training_precision(loader_dependencies, bf16_supported, expected_dtype):
    dependencies = loader_dependencies
    dependencies.torch.cuda.is_bf16_supported.return_value = bf16_supported

    model_test.load_model_and_tokenizer("base", None)

    kwargs = dependencies.model_loader.call_args.kwargs
    quantization = kwargs["quantization_config"]
    assert quantization.load_in_4bit is True
    assert quantization.bnb_4bit_quant_type == "nf4"
    assert quantization.bnb_4bit_compute_dtype == expected_dtype
    assert quantization.bnb_4bit_use_double_quant is True
    assert kwargs["dtype"] == expected_dtype


def test_gpu_retry_allows_cpu_and_disk_offload(loader_dependencies):
    dependencies = loader_dependencies
    dependencies.model_loader.side_effect = [
        ValueError("Some modules are dispatched on the CPU or the disk"),
        dependencies.base_model,
    ]

    model_test.load_model_and_tokenizer("base", None)

    assert dependencies.model_loader.call_count == 2
    kwargs = dependencies.model_loader.call_args.kwargs
    assert kwargs["device_map"] == dependencies.infer_device_map.return_value
    assert dependencies.infer_device_map.call_args.kwargs["no_split_module_classes"] == ["DecoderLayer"]
    dependencies.empty_model.tie_weights.assert_called_once_with()
    assert Path(kwargs["offload_folder"]).is_dir()
    quantization = kwargs["quantization_config"]
    assert quantization.llm_int8_enable_fp32_cpu_offload is True
    assert quantization.bnb_4bit_use_double_quant is True
    assert quantization.bnb_4bit_compute_dtype == "bfloat16"


def test_cpu_loading_can_dispatch_layers_to_disk(loader_dependencies):
    dependencies = loader_dependencies
    dependencies.torch.cuda.is_available.return_value = False

    model_test.load_model_and_tokenizer("base", None)

    kwargs = dependencies.model_loader.call_args.kwargs
    assert kwargs["device_map"] == "auto"
    assert kwargs["dtype"] == "float32"
    assert Path(kwargs["offload_folder"]).is_dir()
    assert "quantization_config" not in kwargs
    assert dependencies.quantization.call_count == 0
    assert kwargs["max_memory"] == {"cpu": 8 * 1024**3}


def test_cpu_adapter_uses_model_offload_directory(loader_dependencies, tmp_path):
    dependencies = loader_dependencies
    dependencies.torch.cuda.is_available.return_value = False
    adapter = tmp_path / "adapter"
    adapter.mkdir()

    model, _, _ = model_test.load_model_and_tokenizer("base", adapter)

    folder = dependencies.model_loader.call_args.kwargs["offload_folder"]
    dependencies.adapter_loader.assert_called_once_with(
        dependencies.base_model, str(adapter), offload_folder=folder
    )
    assert model is dependencies.adapted_model
    assert Path(folder).is_dir()


@pytest.mark.parametrize("metadata", ["processor_config.json", "tokenizer_config.json"])
def test_saved_adapter_processor_is_used(loader_dependencies, tmp_path, metadata):
    dependencies = loader_dependencies
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / metadata).write_text("{}", encoding="utf-8")

    result = model_test.load_model_and_tokenizer("base", adapter)

    assert str(dependencies.processor_loader.call_args.args[0]) == str(adapter)
    dependencies.adapter_loader.assert_called_once_with(dependencies.base_model, str(adapter))
    assert result == (dependencies.adapted_model, dependencies.tokenizer, dependencies.processor)
    assert dependencies.tokenizer.pad_token == dependencies.tokenizer.eos_token


def test_adapter_without_processor_metadata_uses_base(loader_dependencies, tmp_path):
    adapter = tmp_path / "legacy_adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    model_test.load_model_and_tokenizer("base", adapter)

    assert loader_dependencies.processor_loader.call_args.args[0] == model_test.resolve_model_path("base")


def test_no_adapter_uses_base_processor(loader_dependencies):
    dependencies = loader_dependencies

    result = model_test.load_model_and_tokenizer("base", None)

    assert dependencies.processor_loader.call_args.args[0] == model_test.resolve_model_path("base")
    dependencies.adapter_loader.assert_not_called()
    assert result == (dependencies.base_model, dependencies.tokenizer, dependencies.processor)


def test_saved_processor_load_error_is_not_silently_ignored(loader_dependencies, tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "processor_config.json").write_text("{}", encoding="utf-8")
    loader_dependencies.processor_loader.side_effect = ValueError("invalid saved processor")

    with pytest.raises(ValueError, match="invalid saved processor"):
        model_test.load_model_and_tokenizer("base", adapter)

    assert loader_dependencies.processor_loader.call_count == 1
    assert str(loader_dependencies.processor_loader.call_args.args[0]) == str(adapter)
