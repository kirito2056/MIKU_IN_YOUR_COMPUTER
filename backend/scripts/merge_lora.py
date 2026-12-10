import argparse
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from finetuning.model_utils import resolve_backend_path


def merge_lora(base_model_path: str, lora_path: str, output_path: str, trust_remote_code: bool = False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    print("LoRA Merge Start!")

    base_model_path = str(resolve_backend_path(base_model_path))
    lora_path = str(resolve_backend_path(lora_path))
    output_path = str(resolve_backend_path(output_path))
    print(f"Base model: {base_model_path}")
    print(f"LoRA path: {lora_path}")
    print(f"Output path: {output_path}")

    for label, path in (("베이스 모델", base_model_path), ("LoRA", lora_path)):
        if not Path(path).exists():
            raise FileNotFoundError(f"{label} 경로가 없습니다: {path}")

    print("\n1. Loading base model... (using RAM)")
    base_model = AutoModelForMultimodalLM.from_pretrained(
        base_model_path,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        dtype=torch.float16,
        attn_implementation="eager",
    )

    print("2. Loading processor...")
    processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=trust_remote_code)

    print(f"3. Applying LoRA adapter... ({lora_path})")
    peft_model = PeftModel.from_pretrained(base_model, lora_path, device_map="cpu")

    print("4. Merging weights... (This may take a few minutes)")
    merged_model = peft_model.merge_and_unload()

    print(f"5. Saving merged model... ({output_path})")
    os.makedirs(output_path, exist_ok=True)
    merged_model.save_pretrained(
        output_path,
        safe_serialization=True,
        max_shard_size="2GB",
    )
    processor.save_pretrained(output_path)

    print("\nMerge completed! Ready for GGUF conversion.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA 어댑터를 베이스 모델에 병합 (경로는 backend 기준)")
    parser.add_argument("--base_model", default="models/Gemma4_12B", help="베이스 모델 경로")
    parser.add_argument("--lora", default="models/outputs/miku_gemma4_v6", help="학습된 LoRA 경로")
    parser.add_argument("--output", default="models/miku_Gemma4_12B_merged", help="병합된 모델을 저장할 경로")
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="모델 폴더에 든 사용자 정의 Python 코드 실행을 허용한다. 출처를 믿는 모델에만 쓸 것.",
    )

    args = parser.parse_args()
    merge_lora(args.base_model, args.lora, args.output, args.trust_remote_code)
