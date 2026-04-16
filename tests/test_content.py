import pytest

from livestreaming import register_stream, process
from livestreaming.content import ContentManagement


def test_register_and_process():
    register_stream("double", lambda x: {k: v * 2 for k, v in x.items()})
    result = process({"a": 3, "b": 5}, "double")
    assert result == {"a": 6, "b": 10}


def test_default_stream_passthrough():
    data = {"x": 1, "y": [2, 3]}
    assert process(data) == data


def test_duplicate_registration_raises():
    register_stream("foo", lambda x: x)
    with pytest.raises(ValueError, match="already been registered"):
        register_stream("foo", lambda x: x)


def test_validators_stored():
    raw_check = lambda x: "key" in x
    out_check = lambda x: isinstance(x, dict)
    register_stream("validated", lambda x: x, validate_raw=raw_check, validate=out_check)

    tf = ContentManagement._transforms["validated"]
    assert tf.is_valid_raw({"key": 1}) is True
    assert tf.is_valid_raw({}) is False
    assert tf.is_valid_processed({"a": 1}) is True


def test_module_level_aliases():
    """register_stream() and process() work identically to classmethods."""
    register_stream("alias_test", lambda x: {k: v + 1 for k, v in x.items()})
    assert process({"n": 10}, "alias_test") == {"n": 11}
    assert ContentManagement.process({"n": 10}, "alias_test") == {"n": 11}


def test_process_unknown_stream_raises():
    with pytest.raises(KeyError):
        process({}, "nonexistent")
