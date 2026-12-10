import argparse
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def train():
    soundfile = ModuleType("soundfile")
    soundfile.info = Mock(return_value=SimpleNamespace(frames=32000, samplerate=16000))
    path = Path(__file__).resolve().parents[1] / "scripts" / "sovits_v3_train.py"
    spec = importlib.util.spec_from_file_location("fix_26_train", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", {"soundfile": soundfile, "yaml": ModuleType("yaml")}):
        spec.loader.exec_module(module)
    return module


def filelist_args(tmp_path, lines):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("\n".join(lines), encoding="utf-8")
    return argparse.Namespace(
        manifest=str(manifest), speaker="miku", language="ja", min_sec=1, max_sec=12
    )


@pytest.mark.parametrize(
    "bad_metadata",
    [RuntimeError("corrupt audio"), OSError("unreadable audio"), SimpleNamespace(frames=10, samplerate=0)],
)
def test_filelist_skips_bad_metadata_and_keeps_following_audio(train, tmp_path, bad_metadata, capsys):
    broken = tmp_path / "broken.wav"
    valid = tmp_path / "valid.wav"
    broken.touch()
    valid.touch()
    train.sf.info.side_effect = [bad_metadata, SimpleNamespace(frames=32000, samplerate=16000)]
    args = filelist_args(tmp_path, [f"{broken}|broken", f"{valid}|valid"])

    filelist = train.build_filelist(args, tmp_path)

    assert filelist.read_text(encoding="utf-8") == f"{valid}|miku|ja|valid\n"
    assert "kept=1 dropped=1" in capsys.readouterr().out


def test_filelist_preserves_pipes_in_transcript(train, tmp_path):
    audio = tmp_path / "valid.wav"
    audio.touch()
    args = filelist_args(tmp_path, [f"{audio}| first | second | third "])

    filelist = train.build_filelist(args, tmp_path)

    assert filelist.read_text(encoding="utf-8") == f"{audio}|miku|ja|first | second | third\n"


@pytest.mark.parametrize("manifest_name", ["story_manifest.list", "manifest.list"])
def test_collector_filelist_omits_unit_and_preserves_transcript_pipes(train, tmp_path, manifest_name):
    audio = tmp_path / "scenario__voice_01_piapro.wav"
    audio.touch()
    args = filelist_args(tmp_path, [f"{audio}|first | second|piapro"])
    manifest = tmp_path / manifest_name
    Path(args.manifest).rename(manifest)
    args.manifest = str(manifest)

    filelist = train.build_filelist(args, tmp_path)

    assert filelist.read_text(encoding="utf-8") == f"{audio}|miku|ja|first | second\n"


def test_known_collector_manifest_omits_unit_with_renamed_audio(train, tmp_path):
    audio = tmp_path / "renamed.wav"
    audio.touch()
    args = filelist_args(tmp_path, [f"{audio}|first | second|piapro"])
    manifest = tmp_path / "story_manifest.list"
    Path(args.manifest).rename(manifest)
    args.manifest = str(manifest)

    filelist = train.build_filelist(args, tmp_path)

    assert filelist.read_text(encoding="utf-8") == f"{audio}|miku|ja|first | second\n"


@pytest.mark.parametrize(
    ("manifest_format", "filename", "expected"),
    [("text", "scenario__voice_01_piapro.wav", "first | second|piapro"), ("text-unit", "renamed.wav", "first | second")],
)
def test_explicit_manifest_format_resolves_ambiguous_pipes(train, tmp_path, manifest_format, filename, expected):
    audio = tmp_path / filename
    audio.touch()
    args = filelist_args(tmp_path, [f"{audio}|first | second|piapro"])
    args.manifest_format = manifest_format

    filelist = train.build_filelist(args, tmp_path)

    assert filelist.read_text(encoding="utf-8") == f"{audio}|miku|ja|{expected}\n"


@pytest.mark.parametrize("existing", [False, True])
def test_empty_filelist_fails_without_overwriting(train, tmp_path, existing):
    audio = tmp_path / "short.wav"
    audio.touch()
    train.sf.info.return_value = SimpleNamespace(frames=100, samplerate=16000)
    args = filelist_args(tmp_path, [f"{audio}|short"])
    filelist = tmp_path / "filelist.list"
    if existing:
        filelist.write_text("previous\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No valid audio files"):
        train.build_filelist(args, tmp_path)

    if existing:
        assert filelist.read_text(encoding="utf-8") == "previous\n"
    else:
        assert not filelist.exists()


def test_steps_strip_whitespace_and_run_both_stages(train, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "SOVITS_ROOT", tmp_path)
    args = argparse.Namespace(steps="s2, s1 ", exp_name="miku")
    monkeypatch.setattr(train, "parse_args", lambda: args)
    opt_dir = tmp_path / "logs" / "miku"
    opt_dir.mkdir(parents=True)
    (opt_dir / "filelist.list").write_text("existing\n", encoding="utf-8")
    s2 = Mock()
    s1 = Mock()
    monkeypatch.setattr(train, "train_s2", s2)
    monkeypatch.setattr(train, "train_s1", s1)

    train.main()

    s2.assert_called_once_with(args, opt_dir)
    s1.assert_called_once_with(args, opt_dir)


@pytest.mark.parametrize("steps", ["s2,unknown", "s2,", " "])
def test_unknown_steps_fail_before_preparing_or_training(train, tmp_path, monkeypatch, steps):
    monkeypatch.setattr(train, "SOVITS_ROOT", tmp_path)
    monkeypatch.setattr(train, "parse_args", lambda: argparse.Namespace(steps=steps, exp_name="miku"))
    prepare = Mock()
    s2 = Mock()
    monkeypatch.setattr(train, "build_filelist", prepare)
    monkeypatch.setattr(train, "train_s2", s2)

    with pytest.raises(ValueError, match="Unknown steps"):
        train.main()

    prepare.assert_not_called()
    s2.assert_not_called()
    assert not (tmp_path / "logs").exists()
