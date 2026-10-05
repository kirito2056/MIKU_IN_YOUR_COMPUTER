import argparse
import os
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from finetuning.model_utils import is_gemma4_model, resolve_backend_path, resolve_model_path
from services.persona import MIKU_SYSTEM_PROMPT

DEFAULT_LORA_PATH = "models/outputs/miku_gemma4_v6"


def load_model_and_tokenizer(
    base_model_name: str,
    lora_path,
    use_4bit: bool = True,
    gemma4: bool = False,
):
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForMultimodalLM,
        AutoProcessor,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    model_path = resolve_model_path(base_model_name)
    gemma4 = gemma4 or is_gemma4_model(model_path)

    print(f"📥 베이스 모델 로딩: {base_model_name} (경로: {model_path}, gemma4={gemma4})")

    has_gpu = torch.cuda.is_available()
    if not has_gpu:
        print("⚠️  GPU를 찾을 수 없습니다. CPU 모드로 실행됩니다.")
        use_4bit = False

    bnb_config = None
    if use_4bit and has_gpu:
        gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False,
            llm_int8_enable_fp32_cpu_offload=False,
        )
        print(f"   ✅ GPU VRAM: {gpu_vram_gb:.1f}GB")

    dtype_key = "dtype" if gemma4 else "torch_dtype"
    model_cls = AutoModelForMultimodalLM if gemma4 else AutoModelForCausalLM
    try:
        load_kwargs = {"trust_remote_code": True}
        if has_gpu:
            load_kwargs[dtype_key] = torch.float16
            load_kwargs["device_map"] = "auto"
            load_kwargs["attn_implementation"] = "eager" if gemma4 else "sdpa"
            if bnb_config:
                load_kwargs["quantization_config"] = bnb_config
        else:
            load_kwargs[dtype_key] = torch.float32
            load_kwargs["device_map"] = "cpu"
            load_kwargs["low_cpu_mem_usage"] = True
            offload_folder = os.path.join(tempfile.gettempdir(), "model_offload")
            os.makedirs(offload_folder, exist_ok=True)
            load_kwargs["offload_folder"] = offload_folder
            print(f"💾 디스크 오프로드 폴더: {offload_folder}")

        base_model = model_cls.from_pretrained(model_path, **load_kwargs)
    except (ValueError, RuntimeError, MemoryError) as e:
        error_msg = str(e)
        if "CPU or the disk" in error_msg and use_4bit and has_gpu:
            print("⚠️  GPU 메모리 부족으로 CPU 오프로드 모드로 전환합니다.")
            retry_kw = {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    llm_int8_enable_fp32_cpu_offload=True,
                ),
                "device_map": {"": 0},
                "trust_remote_code": True,
            }
            if gemma4:
                retry_kw["attn_implementation"] = "eager"
            base_model = model_cls.from_pretrained(model_path, **retry_kw)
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

    if gemma4:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    else:
        processor = None
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if lora_path:
        print(f"📥 LoRA 어댑터 로딩: {lora_path}")
        model = PeftModel.from_pretrained(base_model, str(lora_path))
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
):
    import torch

    if processor is not None:
        messages = [
            {"role": "system", "content": MIKU_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
    else:
        input_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(input_text, return_tensors="pt")
        if "token_type_ids" not in inputs:
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])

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

    if processor is not None:
        input_len = inputs["input_ids"].shape[-1]
        response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        if hasattr(processor, "parse_response"):
            parsed = processor.parse_response(response)
            if isinstance(parsed, dict) and parsed.get("content"):
                return parsed["content"].strip()
        if "<|turn>model" in response:
            response = response.split("<|turn>model")[-1]
        return response.replace("<turn|>", "").strip()

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "assistant" in response.lower():
        response = response.split("assistant")[-1].strip()
    return response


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

    while True:
        try:
            user_input = input("👤 당신: ").strip()
            if user_input.lower() in ["quit", "exit", "종료"]:
                print("\n👋 대화를 종료합니다.")
                break
            if not user_input:
                continue
            print("🤖 미쿠: ", end="", flush=True)
            print(generate_response(model, tokenizer, user_input, processor=processor))
            print()
        except KeyboardInterrupt:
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
        "--gemma4",
        action="store_true",
        help="Gemma 4 모델 로딩 (config.json 자동 감지도 가능)",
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
        gemma4=args.gemma4,
    )

    print("\n✅ 모델 로딩 완료!\n")

    if args.mode == "test":
        test_personality(model, tokenizer, processor=processor)
    else:
        interactive_chat(model, tokenizer, processor=processor)


if __name__ == "__main__":
    main()
