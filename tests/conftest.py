from __future__ import annotations

import pytest

from gtm_intelligence.constants import TINY
from gtm_intelligence.engine import Engine


@pytest.fixture(scope="session")
def engine() -> Engine:
    return Engine.build(TINY)
