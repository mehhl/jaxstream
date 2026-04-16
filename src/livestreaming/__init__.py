from typing import Hashable

from jaxtyping import ArrayLike, PyTree, Shaped

type Content = PyTree[Shaped[ArrayLike, "..."]]

type Livestream = Hashable

type Serializable = (int | None | bool | float | str | PyTree[Serializable])
"""Alias for types considered serializable by `livestreaming`."""

from .content import ContentManagement, register_stream, process
from .streamer import WebsocketStreamer, livestream
