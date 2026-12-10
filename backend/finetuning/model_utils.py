import json
import math
import os
import re
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def resolve_backend_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else BACKEND_DIR / p


def resolve_model_path(model_name: str) -> str:
    if os.path.isabs(model_name) or model_name.startswith("google/"):
        return model_name
    return str(BACKEND_DIR / model_name)


def load_chat_records(dataset_path: Path, sources: list | None = None) -> list:
    records = []

    def take_from_loaded(data, src: str):
        if not isinstance(data, list):
            raise ValueError(f"{src}: 루트는 JSON 배열이어야 합니다.")
        for i, item in enumerate(data):
            if isinstance(item, dict) and "messages" in item:
                messages = item["messages"]
                if not isinstance(messages, list) or not messages:
                    print(f"  [경고] {src} 항목 {i} 건너뜀 (messages는 비어 있지 않은 배열이어야 함)")
                    continue
                if any(
                    not isinstance(message, dict) or not all(
                        isinstance(message.get(key), str) for key in ("role", "content")
                    )
                    for message in messages
                ):
                    print(f"  [경고] {src} 항목 {i} 건너뜀 (메시지의 role과 content는 문자열이어야 함)")
                    continue
                records.append(item)
                if sources is not None:
                    sources.append(f"{src}#{i}")
            else:
                print(f"  [경고] {src} 항목 {i} 건너뜀 (messages 없음)")

    if dataset_path.is_file():
        with open(dataset_path, "r", encoding="utf-8") as f:
            take_from_loaded(json.load(f), str(dataset_path))
        return records

    if dataset_path.is_dir():
        for fp in sorted(dataset_path.rglob("*.json")):
            if fp.name.startswith("_"):
                continue
            with open(fp, "r", encoding="utf-8") as f:
                take_from_loaded(json.load(f), str(fp))
        return records

    raise FileNotFoundError(f"데이터 경로 없음: {dataset_path}")


def print_trainable_parameters(model) -> None:
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        num_params = param.numel()
        if type(param).__name__ == "Params4bit" and getattr(param, "bnb_quantized", True):
            quant_state = getattr(param, "quant_state", None)
            if quant_state is not None:
                num_params = math.prod(quant_state.shape)
            else:
                num_params *= 2 * param.element_size()
        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params
    print(
        f"학습 가능한 파라미터: {trainable_params:,} || "
        f"전체 파라미터: {all_param:,} || "
        f"학습 비율: {100 * trainable_params / all_param:.4f}%"
    )


def print_hf_gated_model_hint() -> None:
    print(
        "\n💡 Hugging Face 게이트 모델(401): hf.co에서 약관 동의 후 `huggingface-cli login` 하거나,\n"
        "   config.json·토크나이저가 있는 폴더를 로컬 경로로 넘기면 됩니다.\n"
        "   (backend 기준 상대경로)  --model_name models/Gemma4_12B\n"
        "   (절대경로 예)          --model_name D:/Models/gemma-4-12B-it\n"
        f"   현재 해석된 경로: {BACKEND_DIR} / <인자>\n"
    )


def is_hf_gated_or_auth_error(exc: BaseException) -> bool:
    if isinstance(exc, FileNotFoundError):
        return False
    t = type(exc).__name__
    s = str(exc).lower()
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    unauthorized = re.search(
        r"\b401\s+(?:client error|unauthorized)\b|\b(?:http(?:\s+error)?|status(?:\s+code)?)\b\s*[:=]?\s*401\b",
        s,
    )
    if "gatedrepo" in t.lower() or "gated" in s or status_code == 401 or unauthorized or "authenticate" in s:
        return True
    try:
        from huggingface_hub.errors import GatedRepoError

        return isinstance(exc, GatedRepoError)
    except ImportError:
        return False
