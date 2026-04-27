import pytest

from jaxstream import register_stream, process
from jaxstream.content import ContentManagement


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


def test_raw_validator_failure_raises_on_first_call():
    register_stream("bad_raw", lambda x: x, validate_raw=lambda x: False)
    with pytest.raises(ValueError, match="is_valid_raw returned False"):
        process({"a": 1}, "bad_raw")


def test_processed_validator_failure_raises_on_first_call():
    register_stream("bad_out", lambda x: x, validate=lambda x: False)
    with pytest.raises(ValueError, match="is_valid_processed returned False"):
        process({"a": 1}, "bad_out")


def test_raw_validator_runs_before_transform():
    """If raw validation fails, the transform must not run."""
    transform_calls = []
    register_stream(
        "guarded",
        lambda x: transform_calls.append(x) or x,
        validate_raw=lambda x: False,
    )
    with pytest.raises(ValueError):
        process({}, "guarded")
    assert transform_calls == []


def test_validators_sampled_on_powers_of_two():
    """Validators fire on calls 1, 2, 4, 8 — not on 3, 5, 6, 7."""
    raw_calls, out_calls = [], []
    register_stream(
        "sampled",
        lambda x: x,
        validate_raw=lambda x: raw_calls.append(1) or True,
        validate=lambda x: out_calls.append(1) or True,
    )
    for _ in range(8):
        process({}, "sampled")
    assert len(raw_calls) == 4
    assert len(out_calls) == 4


def test_unsampled_failure_does_not_raise():
    """A failing validator on a non-sampled call must not raise."""
    will_fail = [False]
    register_stream(
        "lazy_fail",
        lambda x: x,
        validate_raw=lambda x: not will_fail[0],
    )
    process({}, "lazy_fail")  # call 1, sampled, passes
    process({}, "lazy_fail")  # call 2, sampled, passes
    will_fail[0] = True
    process({}, "lazy_fail")  # call 3, not sampled, no raise despite failing predicate
    with pytest.raises(ValueError):
        process({}, "lazy_fail")  # call 4, sampled, raises


def test_streams_without_validators_unaffected():
    register_stream("plain", lambda x: {k: v + 1 for k, v in x.items()})
    for _ in range(10):
        assert process({"n": 1}, "plain") == {"n": 2}


def test_call_counts_per_stream_independent():
    """Sampling counters must not bleed across streams."""
    a_calls, b_calls = [], []
    register_stream("a", lambda x: x, validate_raw=lambda x: a_calls.append(1) or True)
    register_stream("b", lambda x: x, validate_raw=lambda x: b_calls.append(1) or True)
    process({}, "a")  # a@1 sampled
    process({}, "a")  # a@2 sampled
    process({}, "a")  # a@3 not sampled
    process({}, "b")  # b@1 sampled
    assert len(a_calls) == 2
    assert len(b_calls) == 1
