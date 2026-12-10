import copy
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def check_rows():
    with (ROOT / "data/check.csv").open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


class FakeModel:
    """Модель-заглушка: возвращает заданные ответы по очереди."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def generate(self, row, retry=False, timeout=20):
        r = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)


@pytest.fixture(scope="session")
def base_tutor():
    from app.tutor import Tutor
    return Tutor("rule")


@pytest.fixture
def tutor_with(base_tutor):
    def make(*replies):
        t = copy.copy(base_tutor)
        t.backend, t.stats = FakeModel(*replies), dict.fromkeys(base_tutor.stats, 0)
        return t
    return make


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.server import app
    return TestClient(app)
