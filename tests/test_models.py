import json
from unittest.mock import patch

import pytest

from backend import models
from backend.errors import ConfigurationError, ValidationFailure


class Response:
    def __init__(self, value):
        self.value = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.value


def test_embedding_adapter_uses_configured_model_and_auth(monkeypatch):
    monkeypatch.setenv('EMBED_MODEL', 'embedding-v1')
    monkeypatch.setenv('EMBED_BASE_URL', 'https://models.invalid/v1')
    monkeypatch.setenv('EMBED_API_KEY', 'private-test-key')
    observed = {}

    def open_request(request, timeout):
        observed['url'] = request.full_url
        observed['auth'] = request.get_header('Authorization')
        observed['body'] = json.loads(request.data)
        observed['timeout'] = timeout
        return Response({'data': [{'embedding': [0.25, 0.75]}]})

    with patch('backend.models.urllib.request.urlopen', open_request):
        assert models.embedding('source paragraph') == [0.25, 0.75]
    assert observed['url'] == 'https://models.invalid/v1/embeddings'
    assert observed['auth'] == 'Bearer private-test-key'
    assert observed['body'] == {'model': 'embedding-v1', 'input': 'source paragraph'}


def test_embedding_adapter_rejects_invalid_dimensions_data(monkeypatch):
    monkeypatch.setenv('EMBED_MODEL', 'embedding-v1')
    monkeypatch.setenv('EMBED_BASE_URL', 'https://models.invalid/v1')
    with patch('backend.models.urllib.request.urlopen', lambda *_args, **_kwargs: Response({'data': [{'embedding': []}]})):
        with pytest.raises(ValidationFailure):
            models.embedding('source')


def test_generation_adapter_is_disabled_without_configuration(monkeypatch):
    monkeypatch.delenv('CHAT_MODEL', raising=False)
    monkeypatch.delenv('CHAT_BASE_URL', raising=False)
    assert models.chat([{'role': 'user', 'content': 'hello'}]) is None
    assert models.embedding('hello') is None
    assert models.rerank('hello', ['world']) is None


def test_configured_model_without_endpoint_is_rejected(monkeypatch):
    monkeypatch.setenv('CHAT_MODEL', 'chat-v1')
    monkeypatch.delenv('CHAT_BASE_URL', raising=False)
    with pytest.raises(ConfigurationError):
        models.chat([])
