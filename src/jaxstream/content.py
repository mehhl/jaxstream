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
        """A function that returns True iff input is valid input for `process`."""

        is_valid_processed: Optional[Callable[[Content], bool]] = None
        """A function that returns True iff input is valid output from `process`."""

    _transforms: dict[Livestream, LivestreamTransform] = {"default": LivestreamTransform("default", lambda x: x)}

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

    @classmethod
    def process(cls, raw: Content, stream: Livestream = "default") -> Content:
        """Process content according to the transformation with id `stream`."""
        return cls._transforms[stream].process(raw)
