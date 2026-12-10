import os
from dataclasses import replace
from unittest import mock

import pytest
import requests

from services import tagger_service
from services.tagger_service import TaggerService, TaggerServiceError, load_tagger_config


@pytest.mark.parametrize("enabled", ["", "false", " FALSE "])
def test_disabled_tagger_ignores_invalid_numeric_settings(enabled):
    env = {
        "TAGGER_ENABLED": enabled,
        "TAGGER_CTX_SIZE": "typo",
        "TAGGER_NGL": "typo",
        "TAGGER_TIMEOUT_S": "typo",
        "TAGGER_LORA_SCALE": "typo",
    }
    with mock.patch.dict(os.environ, env, clear=True), \
            mock.patch.object(tagger_service, "_tagger_service", None), \
            mock.patch.object(tagger_service, "TaggerService") as service:
        assert tagger_service.get_tagger_service() is None
        service.assert_not_called()


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf", "-inf"])
def test_config_rejects_invalid_request_timeout(timeout):
    with pytest.raises(ValueError):
        load_tagger_config({"TAGGER_ENABLED": "true", "TAGGER_TIMEOUT_S": timeout})


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_direct_config_rejects_invalid_request_timeout(timeout):
    with pytest.raises(ValueError):
        replace(load_tagger_config({}), timeout_s=timeout)


def test_warm_up_uses_configured_request_timeout():
    config = load_tagger_config({"TAGGER_TIMEOUT_S": "0.25"})
    response = mock.Mock()
    response.json.return_value = {
        "choices": [{"message": {"content": "[행동=끄덕 감정=평소]"}}]
    }
    with mock.patch.object(tagger_service, "health_ok", return_value=True), \
            mock.patch.object(tagger_service.requests, "post", return_value=response) as post:
        TaggerService(config).warm_up()
    assert post.call_args.kwargs["timeout"] == 0.25


def test_warm_up_propagates_request_timeout():
    with mock.patch.object(tagger_service, "health_ok", return_value=True), \
            mock.patch.object(tagger_service.requests, "post", side_effect=requests.Timeout("slow")), \
            mock.patch.object(tagger_service.ManagedServer, "stop") as stop:
        with pytest.raises(TaggerServiceError):
            TaggerService(load_tagger_config({})).warm_up()
    stop.assert_called_once()
