import io
import json
import runpy
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pjsk" / "scan_miku.py"


def prepare_scan(tmp_path, monkeypatch):
    master = tmp_path / "master"
    master.mkdir()
    data = {
        "character2ds": [{"id": 100, "characterId": 21}],
        "unitStories": [{"chapters": [{"assetbundleName": "chapter", "episodes": [
            {"scenarioId": "first"}, {"scenarioId": "second"}
        ]}]}],
        "eventStories": [],
    }
    for name, value in data.items():
        (master / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    output = tmp_path / "output.json"
    monkeypatch.setattr("sys.argv", [str(SCRIPT), str(master), str(output)])
    monkeypatch.setattr("time.sleep", lambda delay: None)
    return output


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("all_failed", [False, True])
def test_failed_scenarios_preserve_output(tmp_path, monkeypatch, existing, all_failed):
    output = prepare_scan(tmp_path, monkeypatch)
    if existing:
        output.write_text("previous output", encoding="utf-8")

    def urlopen(request, timeout):
        if not all_failed and "first.asset" in request.full_url:
            return io.BytesIO(b'{"TalkData": []}')
        raise OSError("unavailable")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT))
    assert error.value.code
    if existing:
        assert output.read_text(encoding="utf-8") == "previous output"
    else:
        assert not output.exists()


def test_successful_scan_writes_collected_lines(tmp_path, monkeypatch):
    output = prepare_scan(tmp_path, monkeypatch)
    scenario = {"TalkData": [{
        "TalkCharacters": [{"Character2dId": 100}],
        "Voices": [{"Character2dId": 100, "VoiceId": "voice"}],
        "Body": "hello\nworld",
    }]}
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: io.BytesIO(json.dumps(scenario).encode()))
    runpy.run_path(str(SCRIPT))
    lines = json.loads(output.read_text(encoding="utf-8"))
    assert [line["scenario"] for line in lines] == ["first", "second"]
    assert all(line["text"] == "helloworld" for line in lines)
