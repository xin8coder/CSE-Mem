import json
from pathlib import Path

import pytest

from aec.fleet import load_endpoints
from aec.lean_runner import Endpoint


CONFIG = Path('/home/cks/ParetoMem/configs/runtime/lean-shared-six.json')


def test_pool_excludes_local_gpu1_without_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("configuration loading must not contact models")
    monkeypatch.setattr(Endpoint, "serves", forbidden)
    monkeypatch.setattr(Endpoint, "post", forbidden)
    endpoints = load_endpoints(CONFIG)
    assert [e.base_url.rsplit(':', 1)[-1] for e in endpoints] == [
        '18802', '18803', '18831', '18867', '19845']
    assert [e.limit for e in endpoints] == [32, 32, 16, 16, 16]
    assert sum(e.limit for e in endpoints) == 112  # configured, not observed
    assert all(e.inflight == 0 for e in endpoints)


@pytest.mark.parametrize('change', [
    'duplicate_url', 'duplicate_name', 'zero', 'negative', 'bool', 'too_large',
    'credentials', 'path', 'empty_model', 'empty_endpoints',
])
def test_reject_invalid_configuration(tmp_path, change):
    config = json.loads(CONFIG.read_text())
    row = config['endpoints'][1]
    if change == 'duplicate_url':
        row['base_url'] = config['endpoints'][0]['base_url'] + '/'
    elif change == 'duplicate_name':
        row['name'] = config['endpoints'][0]['name']
    elif change in ('zero', 'negative', 'bool', 'too_large'):
        row['limit'] = {'zero': 0, 'negative': -1, 'bool': True, 'too_large': 129}[change]
    elif change == 'credentials':
        row['base_url'] = 'http://user:password@127.0.0.1:18801'
    elif change == 'path':
        row['base_url'] += '/v1'
    elif change == 'empty_model':
        config['model'] = ''
    else:
        config['endpoints'] = []
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_endpoints(path)
