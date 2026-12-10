import argparse
import re
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from finetuning.model_utils import resolve_backend_path, resolve_model_path
from services.persona import MIKU_SYSTEM_PROMPT

DEFAULT_LORA_PATH = "models/outputs/miku_gemma4_v6"


def load_model_and_tokenizer(
    base_model_name: str,
    lora_path,
    use_4bit: bool = True,
    trust_remote_code: bool = False,
):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    model_path = resolve_model_path(base_model_name)

    print(f"📥 베이스 모델 로딩: {base_model_name} (경로: {model_path})")

    has_gpu = torch.cuda.is_available()
    if not has_gpu:
        print("⚠️  GPU를 찾을 수 없습니다. CPU 모드로 실행됩니다.")
        use_4bit = False

    load_kwargs = {"trust_remote_code": trust_remote_code, "device_map": "auto"}
    offload_directory = None
    if has_gpu:
        dtype = torch.float16
        if use_4bit:
            gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            quantization_kwargs = dict(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["quantization_config"] = BitsAndBytesConfig(**quantization_kwargs)
            print(f"   ✅ GPU VRAM: {gpu_vram_gb:.1f}GB")
        load_kwargs["dtype"] = dtype
        load_kwargs["attn_implementation"] = "eager"
    else:
        from psutil import virtual_memory

        offload_directory = tempfile.TemporaryDirectory(prefix="model_offload_")
        load_kwargs.update(
            dtype=torch.float32,
            max_memory={"cpu": virtual_memory().available},
            low_cpu_mem_usage=True,
            offload_folder=offload_directory.name,
        )
        print(f"💾 디스크 오프로드 폴더: {offload_directory.name}")

    try:
        base_model = AutoModelForMultimodalLM.from_pretrained(model_path, **load_kwargs)
    except (ValueError, RuntimeError, MemoryError) as e:
        error_msg = str(e)
        if "CPU or the disk" in error_msg and use_4bit and has_gpu:
            from accelerate import infer_auto_device_map, init_empty_weights
            from transformers import AutoConfig

            print("⚠️  GPU 메모리 부족으로 CPU 오프로드 모드로 전환합니다.")
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
            with init_empty_weights():
                empty_model = AutoModelForMultimodalLM.from_config(
                    config, dtype=dtype, trust_remote_code=trust_remote_code, attn_implementation="eager"
                )
            empty_model.tie_weights()
            device_map = infer_auto_device_map(
                empty_model, dtype=dtype, no_split_module_classes=list(empty_model._no_split_modules or ())
            )
            del empty_model
            offload_directory = tempfile.TemporaryDirectory(prefix="model_offload_")
            load_kwargs.update(
                quantization_config=BitsAndBytesConfig(
                    **quantization_kwargs,
                    llm_int8_enable_fp32_cpu_offload=True,
                ),
                device_map=device_map,
                offload_folder=offload_directory.name,
            )
            base_model = AutoModelForMultimodalLM.from_pretrained(model_path, **load_kwargs)
        elif "out of memory" in error_msg.lower() or "killed" in error_msg.lower() or isinstance(e, MemoryError):
            print("\n❌ 메모리 부족 오류 발생!")
            print("\n💡 해결 방법:")
            print("   1. 더 작은 모델 사용 (예: google/gemma-4-E2B-it)")
            print("   2. GPU가 있는 환경에서 실행")
            print("   3. 모델을 양자화하여 사용")
            print("   4. 시스템 RAM을 늘리거나 스왑 공간 확보")
            raise RuntimeError(
                "모델이 너무 커서 현재 시스템 메모리로 로드할 수 없습니다. "
                "더 작은 모델을 사용하거나 GPU가 있는 환경에서 실행하세요."
            )
        else:
            raise

    processor_path = model_path
    if lora_path and any(
        (Path(lora_path) / filename).is_file()
        for filename in ("processor_config.json", "preprocessor_config.json", "tokenizer_config.json")
    ):
        processor_path = str(lora_path)
    processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=trust_remote_code)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    adapter_kwargs = {}
    if offload_directory is not None:
        base_model._offload_directory = offload_directory
        adapter_kwargs["offload_folder"] = offload_directory.name
    if lora_path:
        print(f"📥 LoRA 어댑터 로딩: {lora_path}")
        model = PeftModel.from_pretrained(base_model, str(lora_path), **adapter_kwargs)
    else:
        print("   베이스 모델만 사용합니다 (LoRA 없음)")
        model = base_model

    return model, tokenizer, processor


def generate_response(
    model,
    tokenizer,
    user_message: str,
    processor=None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    history=None,
):
    import torch

    messages = [
        {"role": "system", "content": MIKU_SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content": user_message},
    ]
    if processor is None:
        processor = tokenizer
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    )

    if hasattr(model, "device"):
        device = model.device
    elif hasattr(model, "hf_device_map") and model.hf_device_map:
        device = next(iter(model.hf_device_map.values()))
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if isinstance(inputs, dict):
        inputs = {k: v.to(device) for k, v in inputs.items()}
    else:
        inputs = inputs.to(device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    with torch.no_grad():
        try:
            outputs = model.generate(**inputs, **gen_kwargs)
        except RuntimeError as e:
            if "TensorCompare.cu" not in str(e):
                raise
            print("\n[내부 경고] Gemma 4 커널 충돌 감지됨. 안전 모드로 재시도합니다...")
            inputs.pop("token_type_ids", None)
            outputs = model.generate(**inputs, **gen_kwargs)

    input_len = inputs["input_ids"].shape[-1]
    response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
    if hasattr(processor, "parse_response"):
        parsed = processor.parse_response(response)
        if isinstance(parsed, dict):
            return (parsed.get("content") or "").strip()
    response = re.sub(r"<\|channel>thought\b.*?(?:<channel\|>|$)", "", response, flags=re.DOTALL)
    if "<|turn>model" in response:
        response = response.split("<|turn>model")[-1]
    return response.replace("<turn|>", "").strip()


def test_personality(model, tokenizer, processor=None):
    test_cases = [
        "너는 누구야?",
        "나를 뭐라고 불러야 해?",
        "다른 미쿠들은?",
        "비싼 거 사려고 해",
        "술 마셨어",
        "잘 자",
        "안녕",
    ]

    print("\n" + "=" * 60)
    print("🧪 성격 테스트 시작")
    print("=" * 60 + "\n")

    for i, test_case in enumerate(test_cases, 1):
        print(f"[테스트 {i}/{len(test_cases)}]")
        print(f"👤 사용자: {test_case}")
        print("🤖 미쿠: ", end="", flush=True)
        print(generate_response(model, tokenizer, test_case, processor=processor))
        print()


def interactive_chat(model, tokenizer, processor=None):
    print("\n" + "=" * 60)
    print("💬 대화형 모드 (종료: 'quit' 또는 'exit')")
    print("=" * 60 + "\n")

    history = []
    while True:
        try:
            user_input = input("👤 당신: ").strip()
            if user_input.lower() in ["quit", "exit", "종료"]:
                print("\n👋 대화를 종료합니다.")
                break
            if not user_input:
                continue
            print("🤖 미쿠: ", end="", flush=True)
            response = generate_response(model, tokenizer, user_input, processor=processor, history=history)
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": response})
            print(response)
            print()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 대화를 종료합니다.")
            break
        except Exception as e:
            print(f"\n❌ 오류 발생: {e}")
            print()


def main():
    parser = argparse.ArgumentParser(description="파인튜닝된 모델 테스트")
    parser.add_argument(
        "--base_model",
        type=str,
        default="models/Gemma4_12B",
        help="베이스 모델 경로 (backend 기준 상대경로 또는 절대경로)",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=DEFAULT_LORA_PATH,
        help=f"LoRA 어댑터 경로 (backend 기준, 기본: {DEFAULT_LORA_PATH})",
    )
    parser.add_argument("--no_lora", action="store_true", help="LoRA 어댑터 사용 안 함")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["test", "chat"],
        default="test",
        help="실행 모드: test (성격 테스트) 또는 chat (대화형)",
    )
    parser.add_argument(
        "--use_4bit",
        action="store_true",
        default=True,
        help="4-bit 양자화 사용 (GPU가 없으면 자동으로 비활성화)",
    )
    parser.add_argument(
        "--no_4bit",
        action="store_false",
        dest="use_4bit",
        help="4-bit 양자화 비활성화 (CPU 모드에서 유용)",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="모델 폴더에 든 사용자 정의 Python 코드 실행을 허용한다. 출처를 믿는 모델에만 쓸 것.",
    )
    args = parser.parse_args()

    lora_path = None
    if not args.no_lora:
        lora_path = resolve_backend_path(args.lora_path)
        if not lora_path.exists():
            parser.error(f"LoRA 경로가 없습니다: {lora_path} (--no_lora 로 베이스 모델만 쓸 수 있음)")

    print("🚀 파인튜닝된 모델 테스트 시작!")
    print(f"   베이스 모델: {args.base_model}")
    print(f"   LoRA 경로: {lora_path or '(없음)'}")
    print(f"   모드: {args.mode}")

    model, tokenizer, processor = load_model_and_tokenizer(
        args.base_model,
        lora_path,
        use_4bit=args.use_4bit,
        trust_remote_code=args.trust_remote_code,
    )

    print("\n✅ 모델 로딩 완료!\n")

    if args.mode == "test":
        test_personality(model, tokenizer, processor=processor)
    else:
        interactive_chat(model, tokenizer, processor=processor)


if __name__ == "__main__":
    main()
