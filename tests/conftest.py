import socket

import pytest

from livestreaming.content import ContentManagement


@pytest.fixture(autouse=True)
def fresh_registry():
    """Reset ContentManagement registry between tests."""
    original = ContentManagement._transforms.copy()
    ContentManagement._transforms = {"default": original["default"]}
    yield
    ContentManagement._transforms = original


@pytest.fixture
def free_port():
    """Find an available TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]
