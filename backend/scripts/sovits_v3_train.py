import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import soundfile as sf
import yaml

SOVITS_ROOT = Path(__file__).resolve().parents[1] / "models" / "GPT-SoVITS-v3"
PRETRAINED = SOVITS_ROOT / "GPT_SoVITS" / "pretrained_models"
PYTHONPATH = os.pathsep.join([str(SOVITS_ROOT), str(SOVITS_ROOT / "GPT_SoVITS")])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--manifest-format", choices=("auto", "text", "text-unit"), default="auto",
        help="Use text for path|text, text-unit for path|text|unit, or auto to recognize story collector rows.",
    )
    parser.add_argument("--exp-name", default="miku_pjsk")
    parser.add_argument("--speaker", default="miku")
    parser.add_argument("--language", default="ja")
    parser.add_argument("--min-sec", type=float, default=1.0)
    parser.add_argument("--max-sec", type=float, default=12.0)
    parser.add_argument("--s2-epochs", type=int, default=4)
    parser.add_argument("--s2-batch", type=int, default=4)
    parser.add_argument("--lora-rank", default="32")
    parser.add_argument("--s1-epochs", type=int, default=10)
    parser.add_argument("--s1-batch", type=int, default=8)
    parser.add_argument("--steps", default="prep,1a,1b,1c,s2,s1")
    return parser.parse_args()


def build_filelist(args: argparse.Namespace, opt_dir: Path) -> Path:
    out = opt_dir / "filelist.list"
    manifest = Path(args.manifest)
    manifest_format = getattr(args, "manifest_format", "auto")
    kept, dropped = [], 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if "|" not in line:
            continue
        path, text = line.split("|", 1)
        transcript, separator, unit = text.rpartition("|")
        collector_row = manifest.name == "story_manifest.list" or (
            "__" in Path(path).stem and unit == Path(path).stem.rsplit("_", 1)[-1]
        )
        if separator and (manifest_format == "text-unit" or (manifest_format == "auto" and collector_row)):
            text = transcript
        text = text.strip()
        if not text or not Path(path).exists():
            dropped += 1
            continue
        try:
            info = sf.info(path)
            duration = info.frames / info.samplerate
        except (RuntimeError, OSError, ValueError, ZeroDivisionError):
            dropped += 1
            continue
        if not args.min_sec <= duration <= args.max_sec:
            dropped += 1
            continue
        kept.append(f"{Path(path).resolve()}|{args.speaker}|{args.language}|{text}")
    if not kept:
        raise ValueError("No valid audio files remain after filtering")
    out.write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"filelist: kept={len(kept)} dropped={dropped} -> {out}", flush=True)
    return out


def run(script: str, env: dict) -> None:
    full_env = {**os.environ, "PYTHONPATH": PYTHONPATH, **env, "i_part": "0", "all_parts": "1", "_CUDA_VISIBLE_DEVICES": "0", "version": "v3"}
    print(f"run: {script}", flush=True)
    subprocess.run([sys.executable, script], cwd=SOVITS_ROOT, env=full_env, check=True)


def merge_part(opt_dir: Path, part_name: str, final_name: str, header: str | None = None) -> None:
    part = opt_dir / part_name
    lines = part.read_text(encoding="utf-8").strip("\n").split("\n")
    if header:
        lines = [header] + lines
    (opt_dir / final_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    part.unlink()


def train_s2(args: argparse.Namespace, opt_dir: Path) -> None:
    data = json.loads((SOVITS_ROOT / "GPT_SoVITS/configs/s2.json").read_text(encoding="utf-8"))
    train = data["train"]
    train.update(
        batch_size=args.s2_batch,
        epochs=args.s2_epochs,
        text_low_lr_rate=0.4,
        pretrained_s2G=str(PRETRAINED / "s2Gv3.pth"),
        pretrained_s2D=str(PRETRAINED / "s2Dv3.pth"),
        if_save_latest=True,
        if_save_every_weights=True,
        save_every_epoch=1,
        gpu_numbers="0",
        grad_ckpt=False,
        lora_rank=args.lora_rank,
    )
    data["model"]["version"] = "v3"
    data["data"]["exp_dir"] = data["s2_ckpt_dir"] = str(opt_dir)
    data["save_weight_dir"] = "SoVITS_weights_v3"
    data["name"] = args.exp_name
    data["version"] = "v3"
    (opt_dir / "logs_s2_v3").mkdir(parents=True, exist_ok=True)
    config = opt_dir / "tmp_s2.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    subprocess.run(
        [sys.executable, "GPT_SoVITS/s2_train_v3_lora.py", "--config", str(config)],
        cwd=SOVITS_ROOT, env={**os.environ, "PYTHONPATH": PYTHONPATH, "version": "v3"}, check=True,
    )


def train_s1(args: argparse.Namespace, opt_dir: Path) -> None:
    data = yaml.safe_load((SOVITS_ROOT / "GPT_SoVITS/configs/s1longer-v2.yaml").read_text(encoding="utf-8"))
    data["train"].update(
        batch_size=args.s1_batch,
        epochs=args.s1_epochs,
        save_every_n_epoch=1,
        if_save_every_weights=True,
        if_save_latest=True,
        if_dpo=False,
        half_weights_save_dir="GPT_weights_v3",
        exp_name=args.exp_name,
    )
    data["pretrained_s1"] = str(PRETRAINED / "s1v3.ckpt")
    data["train_semantic_path"] = str(opt_dir / "6-name2semantic.tsv")
    data["train_phoneme_path"] = str(opt_dir / "2-name2text.txt")
    data["output_dir"] = str(opt_dir / "logs_s1_v3")
    (opt_dir / "logs_s1_v3").mkdir(parents=True, exist_ok=True)
    config = opt_dir / "tmp_s1.yaml"
    config.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("sovits_v3_s1_single_gpu.py")), "GPT_SoVITS/s1_train.py", "--config_file", str(config)],
        cwd=SOVITS_ROOT,
        env={**os.environ, "PYTHONPATH": PYTHONPATH, "_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz", "version": "v3"},
        check=True,
    )


def main() -> None:
    args = parse_args()
    steps = {step.strip() for step in args.steps.split(",")}
    unknown_steps = steps - {"prep", "1a", "1b", "1c", "s2", "s1"}
    if unknown_steps:
        raise ValueError(f"Unknown steps: {', '.join(repr(step) for step in sorted(unknown_steps))}")
    opt_dir = SOVITS_ROOT / "logs" / args.exp_name
    opt_dir.mkdir(parents=True, exist_ok=True)
    filelist = opt_dir / "filelist.list"
    if "prep" in steps or not filelist.exists():
        filelist = build_filelist(args, opt_dir)
    common = {"inp_text": str(filelist), "inp_wav_dir": "", "exp_name": args.exp_name, "opt_dir": str(opt_dir)}
    if "1a" in steps:
        run("GPT_SoVITS/prepare_datasets/1-get-text.py", {**common, "bert_pretrained_dir": str(PRETRAINED / "chinese-roberta-wwm-ext-large"), "is_half": "True"})
        merge_part(opt_dir, "2-name2text-0.txt", "2-name2text.txt")
    if "1b" in steps:
        run("GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py", {**common, "cnhubert_base_dir": str(PRETRAINED / "chinese-hubert-base"), "is_half": "True"})
    if "1c" in steps:
        run("GPT_SoVITS/prepare_datasets/3-get-semantic.py", {**common, "pretrained_s2G": str(PRETRAINED / "s2Gv3.pth"), "s2config_path": "GPT_SoVITS/configs/s2.json", "is_half": "True"})
        merge_part(opt_dir, "6-name2semantic-0.tsv", "6-name2semantic.tsv", "item_name\tsemantic_audio")
    if "s2" in steps:
        train_s2(args, opt_dir)
    if "s1" in steps:
        train_s1(args, opt_dir)


if __name__ == "__main__":
    main()
