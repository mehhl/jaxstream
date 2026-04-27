from dataclasses import dataclass
from typing import Callable, Optional

from . import Content, Livestream


def register_stream(
    name: Livestream,
    transform: Callable[[Content], Content],
    validate_raw: Optional[Callable[[Content], bool]] = None,
    validate: Optional[Callable[[Content], bool]] = None,
) -> None:
    """An alias for `ContentManagement.register_stream`."""
    ContentManagement.register_stream(name, transform, validate_raw, validate)
    return


def process(raw: Content, stream: Livestream = "default") -> Content:
    """An alias for `ContentManagement.process_to_serializable`."""
    return ContentManagement.process(raw, stream)


def _is_sampled_call(n: int) -> bool:
    """True iff `n` (1-indexed call count) is a power of two.

    Validation fires on calls 1, 2, 4, 8, 16, ... — frequent early, sparse later.
    The premise is that uniform-rate validation past the first few thousand calls
    gets tuned out, so we taper instead.
    """
    return n > 0 and (n & (n - 1)) == 0


class ContentManagement:
    """Singleton registry for streams and their transforms."""

    @dataclass(frozen=True)
    class LivestreamTransform:
        """A function that processes `Content`,
        uniquely identifiable within `ContentManagement` by `stream`.

        A StreamTransform defines notions of 'raw' and 'processed' content.
        Raw content is a `Content` that is valid input to the stream transform,
        and processed content is a `Content` that is its valid output.
        Optionally, validation can be done with `is_valid_raw`
        and `is_valid_processed` member methods."""

        stream: Livestream
        """An identifier for this Stream."""

        process: Callable[[Content], Content]
        """A function that processes `Content`."""

        is_valid_raw: Optional[Callable[[Content], bool]] = None
        """A function that returns True iff input is valid input for `process`.

        Sampled by `ContentManagement.process` on a power-of-two schedule;
        a False return on a sampled call raises `ValueError`."""

        is_valid_processed: Optional[Callable[[Content], bool]] = None
        """A function that returns True iff input is valid output from `process`.

        Sampled by `ContentManagement.process` on a power-of-two schedule;
        a False return on a sampled call raises `ValueError`."""

    _transforms: dict[Livestream, LivestreamTransform] = {"default": LivestreamTransform("default", lambda x: x)}
    _call_counts: dict[Livestream, int] = {}

    def __init__(self):
        raise TypeError(f"{self.__class__.__name__} can't be instantiated")

    @classmethod
    def register_stream(
        cls,
        name: Livestream,
        transform: Callable[[Content], Content],
        valid_raw_fn: Optional[Callable[[Content], bool]] = None,
        valid_processed_fn: Optional[Callable[[Content], bool]] = None,
    ) -> None:
        """Register a stream and return it."""
        if name in cls._transforms:
            raise ValueError(
                "A StreamTransform has already been registered under this name: "
                f"{cls._transforms[name]}"
            )
        stream_tf = cls.LivestreamTransform(name, transform, valid_raw_fn, valid_processed_fn)
        cls._transforms |= {name: stream_tf}
        cls._call_counts[name] = 0

    @classmethod
    def process(cls, raw: Content, stream: Livestream = "default") -> Content:
        """Process content according to the transformation with id `stream`.

        On a power-of-two-indexed call (1st, 2nd, 4th, 8th, ...) any registered
        `is_valid_raw` / `is_valid_processed` predicates are evaluated; a False
        return raises `ValueError`. Other calls skip validation entirely.
        """
        tf = cls._transforms[stream]
        cls._call_counts[stream] = cls._call_counts.get(stream, 0) + 1
        sampled = _is_sampled_call(cls._call_counts[stream])

        if sampled and tf.is_valid_raw is not None and not tf.is_valid_raw(raw):
            raise ValueError(
                f"is_valid_raw returned False for stream {stream!r}"
            )

        result = tf.process(raw)

        if sampled and tf.is_valid_processed is not None and not tf.is_valid_processed(result):
            raise ValueError(
                f"is_valid_processed returned False for stream {stream!r}"
            )

        return result
