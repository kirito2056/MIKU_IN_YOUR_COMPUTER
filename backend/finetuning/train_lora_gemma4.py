import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import atexit
import json
import random
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from finetuning.model_utils import (
    is_hf_gated_or_auth_error,
    load_chat_records,
    print_hf_gated_model_hint,
    print_trainable_parameters,
    resolve_backend_path,
    resolve_model_path,
)
from services.persona import MIKU_SYSTEM_PROMPT

MODEL_TURN = "<|turn>model\n"
EMPTY_THOUGHT_CHANNEL = "<|channel>thought\n<channel|>"
GEMMA4_RESPONSE_TEMPLATE = MODEL_TURN + EMPTY_THOUGHT_CHANNEL
GEMMA4_INSTRUCTION_TEMPLATE = "<|turn>user\n"

V6_DEFAULTS = {
    "model_name": "models/Gemma4_12B",
    "dataset_path": "finetuning/datasets/miku_chat",
    "num_epochs": 2,
    "batch_size": 1,
    "grad_accum": 8,
    "learning_rate": 2e-4,
    "lora_r": 32,
    "lora_alpha": 64,
    "max_seq_length": 384,
    "system_prompt_ratio": 0.5,
    "seed": 42,
}


def format_messages(example: dict, inject_system: bool = True) -> list:
    messages = example["messages"]
    formatted = []
    has_system = any(msg.get("role") == "system" for msg in messages)
    if inject_system and not has_system:
        formatted.append({"role": "system", "content": MIKU_SYSTEM_PROMPT})
    formatted.extend(messages)
    return formatted


def render_training_text(tokenizer, messages: list) -> str:
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    if EMPTY_THOUGHT_CHANNEL in text:
        raise ValueError("학습 텍스트에 이미 thought 채널이 들어 있습니다.")
    return text.replace(MODEL_TURN, GEMMA4_RESPONSE_TEMPLATE)


def validate_system_prompt_ratio(ratio: float) -> None:
    if not 0 <= ratio <= 1:
        raise ValueError("--system_prompt_ratio는 0 이상 1 이하여야 합니다.")


def load_and_prepare_dataset(
    dataset_path: str,
    tokenizer,
    max_seq_length: int = V6_DEFAULTS["max_seq_length"],
    system_prompt_ratio: float = V6_DEFAULTS["system_prompt_ratio"],
    seed: int = V6_DEFAULTS["seed"],
):
    validate_system_prompt_ratio(system_prompt_ratio)
    from datasets import Dataset

    sources = []
    data = load_chat_records(Path(dataset_path), sources)
    if not data:
        raise ValueError(f"학습할 대화 레코드가 없습니다: {dataset_path}")

    rng = random.Random(seed)
    n_injected = 0
    n_existing = 0
    texts = []
    for item in data:
        inject = rng.random() < system_prompt_ratio
        messages = format_messages(item, inject_system=inject)
        if len(messages) > len(item["messages"]):
            n_injected += 1
        elif any(msg.get("role") == "system" for msg in messages):
            n_existing += 1
        texts.append(render_training_text(tokenizer, messages))

    print(
        f"   시스템 프롬프트 주입: {n_injected}/{len(data)} "
        f"(대상 샘플의 목표 비율 {system_prompt_ratio:.0%}), 기존 시스템 메시지: {n_existing}개, "
        f"시스템 메시지 없음: {len(data) - n_injected - n_existing}개"
    )

    lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    over = [(sources[i], n) for i, n in enumerate(lengths) if n > max_seq_length]
    if over:
        lines = "\n".join(f"     {n} 토큰  {src}" for src, n in over[:50])
        more = f"\n     ... 외 {len(over) - 50}개" if len(over) > 50 else ""
        sys.exit(
            f"❌ max_seq_length={max_seq_length} 초과 샘플 {len(over)}개 "
            f"(최대 {max(n for _, n in over)} 토큰). 샘플을 줄이거나 쪼개세요:\n{lines}{more}"
        )

    dataset = Dataset.from_list([{"text": t} for t in texts])

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            add_special_tokens=False,
            truncation=False,
            max_length=max_seq_length,
            padding="max_length",
            return_tensors=None,
        )

    train_dataset = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)
    print(f"   학습 샘플 수: {len(train_dataset)}")
    sample_text = texts[0]
    print("\n📝 채팅 템플릿 샘플 (학습 전 확인):")
    print(sample_text[:400] + ("..." if len(sample_text) > 400 else ""))
    return train_dataset


def build_collator(tokenizer):
    from finetuning.completion_collator import DataCollatorForCompletionOnlyLM

    return DataCollatorForCompletionOnlyLM(
        response_template=GEMMA4_RESPONSE_TEMPLATE,
        instruction_template=GEMMA4_INSTRUCTION_TEMPLATE,
        tokenizer=tokenizer,
        mlm=False,
    )


def remove_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def next_output_dir(backend_dir: Path) -> Path:
    outputs_dir = backend_dir / "models" / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    versions = []
    for d in outputs_dir.iterdir():
        if d.is_dir() and d.name.startswith("miku_gemma4_v"):
            try:
                versions.append(int(d.name.split("_v")[-1]))
            except ValueError:
                pass

    next_v = max(versions) + 1 if versions else 1
    while True:
        output_dir = outputs_dir / f"miku_gemma4_v{next_v}"
        try:
            output_dir.mkdir()
        except FileExistsError:
            next_v += 1
            continue
        atexit.register(remove_if_empty, output_dir)
        return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 12B QLoRA 파인튜닝 (기본값 = v6 설정)")
    parser.add_argument("--model_name", type=str, default=V6_DEFAULTS["model_name"])
    parser.add_argument("--dataset_path", type=str, default=V6_DEFAULTS["dataset_path"])
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--num_epochs", type=int, default=V6_DEFAULTS["num_epochs"])
    parser.add_argument("--batch_size", type=int, default=V6_DEFAULTS["batch_size"])
    parser.add_argument("--grad_accum", type=int, default=V6_DEFAULTS["grad_accum"])
    parser.add_argument("--learning_rate", type=float, default=V6_DEFAULTS["learning_rate"])
    parser.add_argument("--lora_r", type=int, default=V6_DEFAULTS["lora_r"])
    parser.add_argument("--lora_alpha", type=int, default=V6_DEFAULTS["lora_alpha"])
    parser.add_argument("--max_seq_length", type=int, default=V6_DEFAULTS["max_seq_length"])
    parser.add_argument("--seed", type=int, default=V6_DEFAULTS["seed"])
    parser.add_argument(
        "--system_prompt_ratio",
        type=float,
        default=V6_DEFAULTS["system_prompt_ratio"],
        help="기존 시스템 메시지가 없는 샘플에 미쿠 시스템 프롬프트를 주입할 확률(0~1).",
    )
    parser.add_argument("--use_4bit", action="store_true", default=True)
    parser.add_argument("--no_4bit", action="store_false", dest="use_4bit")
    parser.add_argument(
        "--max_vram_gb",
        type=float,
        default=14.0,
        help="이 프로세스가 사용할 VRAM 상한(GB). 초과 시 시스템 freeze 대신 OOM 에러로 종료된다. 0이면 미적용.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="모델 폴더에 든 사용자 정의 Python 코드 실행을 허용한다. 출처를 믿는 모델에만 쓸 것.",
    )
    args = parser.parse_args()
    try:
        validate_system_prompt_ratio(args.system_prompt_ratio)
    except ValueError as e:
        parser.error(str(e))

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForMultimodalLM,
        AutoProcessor,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    model_path = resolve_model_path(args.model_name)
    dataset_path = resolve_backend_path(args.dataset_path)

    if args.output_dir is None:
        args.output_dir = str(next_output_dir(BACKEND_DIR))
    else:
        args.output_dir = str(resolve_backend_path(args.output_dir))

    print("🚀 미쿠 Gemma 4 QLoRA 파인튜닝 시작!")
    print(f"   모델: {args.model_name} (경로: {model_path})")
    print(f"   데이터셋: {dataset_path}")
    print(f"   출력 디렉토리: {args.output_dir}")

    has_gpu = torch.cuda.is_available()
    device_map = "auto" if has_gpu else "cpu"
    if has_gpu:
        devices = range(torch.cuda.device_count())
        total_vram_gb = 0.0
        for device in devices:
            vram_gb = torch.cuda.get_device_properties(device).total_memory / 1024**3
            total_vram_gb += vram_gb
            print(f"   GPU {device}: {torch.cuda.get_device_name(device)} ({vram_gb:.2f} GB)")

        if args.max_vram_gb and args.max_vram_gb > 0:
            fraction = min(args.max_vram_gb / total_vram_gb, 1.0)
            for device in devices:
                torch.cuda.set_per_process_memory_fraction(fraction, device)
            print(
                f"   VRAM 상한: {args.max_vram_gb:.1f} GB "
                f"(전체의 {fraction*100:.0f}%) — 초과 시 freeze 대신 OOM 에러로 종료"
            )
    else:
        print("   ⚠️  GPU를 찾을 수 없습니다. CPU 모드로 실행됩니다.")
        args.use_4bit = False

    train_bf16 = bool(has_gpu and torch.cuda.is_bf16_supported())
    train_fp16 = bool(has_gpu and not train_bf16)
    bnb_compute_dtype = torch.bfloat16 if train_bf16 else torch.float16
    if has_gpu:
        print(f"   학습 정밀도: {'bfloat16' if train_bf16 else 'float16'}")

    print("\n📥 프로세서/토크나이저 로딩 중...")
    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=args.trust_remote_code)
    except Exception as e:
        if is_hf_gated_or_auth_error(e):
            print_hf_gated_model_hint()
        raise

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\n📚 데이터셋 로딩 중...")
    train_dataset = load_and_prepare_dataset(
        str(dataset_path),
        tokenizer,
        max_seq_length=args.max_seq_length,
        system_prompt_ratio=args.system_prompt_ratio,
        seed=args.seed,
    )

    bnb_config = None
    if args.use_4bit and has_gpu:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=bnb_compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    print("📥 모델 로딩 중...")
    load_kw = dict(
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        dtype=bnb_compute_dtype if has_gpu else torch.float32,
    )

    set_seed(args.seed)
    model = AutoModelForMultimodalLM.from_pretrained(model_path, **load_kw)

    print("🔧 LoRA 설정 중...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    if args.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    print_trainable_parameters(model)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        bf16=train_bf16,
        fp16=train_fp16,
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        optim="paged_adamw_8bit" if has_gpu else "adamw_torch",
        lr_scheduler_type="cosine",
        warmup_steps=20,
        report_to="none",
        seed=args.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=build_collator(tokenizer),
    )

    print("\n🎓 학습 시작!")
    trainer.train()

    print("\n💾 모델 저장 중...")
    trainer.save_model()
    processor.save_pretrained(args.output_dir)

    metadata = {
        "gemma_version": 4,
        "base_model": args.model_name,
        "dataset_path": args.dataset_path,
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_seq_length": args.max_seq_length,
        "system_prompt_ratio": args.system_prompt_ratio,
        "seed": args.seed,
        "use_4bit": args.use_4bit,
        "response_template": GEMMA4_RESPONSE_TEMPLATE,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    metadata_path = Path(args.output_dir) / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 파인튜닝 완료! LoRA 어댑터: {args.output_dir}")
    print("\n💡 다음 단계:")
    print(f"   python finetuning/test_model.py --base_model {args.model_name} --lora_path {args.output_dir} --mode test")


if __name__ == "__main__":
    main()
