import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from services.memory_service import MemoryService


def fact(obj, mode="replace"):
    return {"subject": "마스터", "predicate": "취향", "object": obj, "mode": mode}


def service():
    instance = MemoryService.__new__(MemoryService)
    instance.user_id = "user"
    instance.known_predicates = Mock(return_value=[])
    instance._embedder = SimpleNamespace(embed_documents=Mock(side_effect=lambda texts: [[0.1] for _ in texts]))
    return instance


def test_single_character_and_numeric_values_require_source_evidence():
    instance = service()
    instance._store_facts = Mock(side_effect=lambda facts: facts)
    llm = SimpleNamespace(chat_messages=Mock(return_value=json.dumps([fact("9"), fact("배")], ensure_ascii=False)))
    assert instance.extract_and_store_facts("고양이 두 마리 키워", "", llm) == []
    assert instance.extract_and_store_facts("19마리 키워", "", llm) == []
    assert instance.extract_and_store_facts("9마리 키우고 배 좋아해", "", llm) == [fact("9"), fact("배")]


def test_embedding_failure_prevents_partial_transaction():
    instance = service()
    instance._db = Mock()
    instance._embedder.embed_documents.side_effect = RuntimeError("embedding")
    llm = SimpleNamespace(chat_messages=Mock(return_value=json.dumps([fact("사과"), fact("배")], ensure_ascii=False)))
    with pytest.raises(RuntimeError, match="embedding"):
        instance.extract_and_store_facts("사과와 배 좋아해", "", llm)
    instance._db.assert_not_called()
    instance._embedder.embed_documents.assert_called_once_with(["마스터의 취향: 사과", "마스터의 취향: 배"])


def test_multiple_replacements_preserve_all_new_values_in_one_transaction():
    instance = service()
    cursor = Mock()
    cursor.fetchone.return_value = ("id",)
    instance._db = Mock(side_effect=lambda work: work(cursor))
    llm = SimpleNamespace(chat_messages=Mock(return_value=json.dumps([fact("사과"), fact("배")], ensure_ascii=False)))
    assert instance.extract_and_store_facts("사과와 배 좋아해", "", llm) == [fact("사과"), fact("배")]
    instance._db.assert_called_once()
    statements = cursor.execute.call_args_list
    assert len(statements) == 3
    assert "UPDATE" in statements[0].args[0]
    assert all("INSERT" in call.args[0] for call in statements[1:])


def test_truncated_json_preserves_complete_entries_and_reports_error(capsys):
    instance = service()
    instance._store_facts = Mock(side_effect=lambda facts: facts)
    raw = "[" + json.dumps(fact("사과"), ensure_ascii=False) + ', {"subject":'
    llm = SimpleNamespace(chat_messages=Mock(return_value=raw))
    assert instance.extract_and_store_facts("사과 좋아해", "", llm) == [fact("사과")]
    assert "JSON 파싱 실패" in capsys.readouterr().out


def test_upsert_fact_preserves_boolean_return():
    instance = service()
    instance._store_facts = Mock(return_value=[])
    assert instance.upsert_fact("마스터", "취향", "배", "add", 0.5) is False
    instance._store_facts.assert_called_once_with([fact("배", "add")], 0.5)
