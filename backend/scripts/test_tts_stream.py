#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.tts_service import TTSService, TTSServiceError

ROOT = Path(__file__).resolve().parent.parent.parent


def test_tts(
    text: str,
    base_url: str = None,
    streaming: bool = True,
    ref_path: str = None,
    prompt_text: str = None,
    output_file: str = None,
    text_language: str = None,
):
    service = TTSService.from_env()
    if base_url is not None:
        service.base_url = base_url.rstrip("/")
    if ref_path is not None or prompt_text is not None:
        service.ref_wav_path = ref_path
        service.prompt_text = prompt_text
    if text_language is not None:
        service.text_language = text_language

    if not service.is_configured():
        print("⚠️ 참조 음원을 찾을 수 없습니다. TTS_REF_WAV_PATH·TTS_PROMPT_TEXT 또는 voice/datasets/asr/sliced.list 확인")
        return 1

    ref_path_resolved, _ = service.resolve_ref()
    print(f"📡 요청: {service.base_url}/")
    print(f"   텍스트: {text[:50]}{'...' if len(text) > 50 else ''}")
    print(f"   참조: {Path(ref_path_resolved).name}")
    print(f"   스트리밍: {streaming}")
    print()

    try:
        chunks = []
        total = 0
        for chunk in service.synthesize_stream(text):
            chunks.append(chunk)
            total += len(chunk)
            if streaming:
                print(f"\r   수신 중... {total:,} bytes", end="", flush=True)

        audio_data = b"".join(chunks)
        if not audio_data:
            raise TTSServiceError("수신한 오디오가 비어 있습니다.")
        print(f"\n✅ 수신 완료: {len(audio_data):,} bytes")

        if output_file:
            out_path = Path(output_file)
        else:
            ext = "ogg" if streaming else "wav"
            out_path = ROOT / "output" / f"tts_test.{ext}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(audio_data)
        print(f"   저장: {out_path}")
        if out_path.suffix.lower() in (".ogg", ".wav"):
            print("   재생: 윈도우에서 더블클릭 또는 media player로 열기")
        return 0

    except TTSServiceError as e:
        print(f"❌ 오류: {e}")
        print("   API 서버가 실행 중인지 확인하세요. (backend/scripts/sovits_v3_api.py)")
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="TTS 스트리밍 테스트",
        epilog=(
            "GPT-SoVITS v3 API 서버를 먼저 실행해야 한다: "
            "backend/models/GPT-SoVITS-v3/venv 의 python으로 backend/scripts/sovits_v3_api.py 실행. "
            "참조 음원은 -r·-pt, TTS_REF_WAV_PATH·TTS_PROMPT_TEXT, voice/datasets/asr/sliced.list 순으로 고른다."
        ),
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="합성할 텍스트 (기본: 일어 인사)",
    )
    parser.add_argument("-u", "--url", help="API Base URL")
    parser.add_argument("--no-stream", action="store_true", help="스트리밍 비활성화 (wav 전체)")
    parser.add_argument("-o", "--output", help="출력 파일 경로")
    parser.add_argument("-r", "--ref", help="참조 오디오 경로 (-pt와 함께 지정, 기본: 백엔드 TTS 설정)")
    parser.add_argument("-pt", "--prompt-text", help="참조 오디오 전사문 (-r과 함께 지정)")
    parser.add_argument("--text-language", help="합성 언어 (기본 인사: ja, 입력 텍스트: TTS_TEXT_LANGUAGE 또는 ko)")
    args = parser.parse_args()
    if (args.ref is None) != (args.prompt_text is None):
        parser.error("-r와 -pt는 함께 지정해야 합니다.")

    return test_tts(
        text=args.text if args.text is not None else "こんにちは、初音ミクです。よろしくね。",
        base_url=args.url,
        streaming=not args.no_stream,
        ref_path=args.ref,
        prompt_text=args.prompt_text,
        output_file=args.output,
        text_language=args.text_language or ("ja" if args.text is None else None),
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
