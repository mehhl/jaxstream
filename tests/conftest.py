import socket

import pytest

from jaxstream.content import ContentManagement
import jaxstream.streamer as _streamer_mod


@pytest.fixture(autouse=True)
def reset_global_streamer():
    """Reset the module-level _global_streamer between tests."""
    original = _streamer_mod._global_streamer
    yield
    _streamer_mod._global_streamer = original


@pytest.fixture(autouse=True)
def fresh_registry():
    """Reset ContentManagement registry between tests."""
    original = ContentManagement._transforms.copy()
    original_counts = ContentManagement._call_counts.copy()
    ContentManagement._transforms = {"default": original["default"]}
    ContentManagement._call_counts = {}
    yield
    ContentManagement._transforms = original
    ContentManagement._call_counts = original_counts


@pytest.fixture
def free_port():
    """Find an available TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]
