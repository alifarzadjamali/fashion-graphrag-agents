import pytest

from src.agents.factory import create_deps


@pytest.fixture
def deps():
    """Agent parts with the hashing embedder and the template stylist (no downloads)."""
    return create_deps(embedder="hashing")
