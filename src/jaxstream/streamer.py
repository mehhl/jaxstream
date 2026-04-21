import asyncio
import logging
import queue
import threading
from time import time_ns

from jax import Array as _JaxArray
import msgpack
from numpy import generic as _NumpyScalar, ndarray as _NumpyArray
import websockets.asyncio.server
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedError,
    ConnectionClosedOK,
)

from . import Content, Livestream, Serializable
from .content import process


class WebsocketStreamer:
    """Lightweight WebSocket server for streaming data."""

    @classmethod
    def init_packer(cls) -> msgpack.Packer:
        """Provides a new `msgpack.Packer` for `WebsocketStreamer`."""

        def default(obj: object) -> Serializable:
            """Try to convert a non-serializable `obj` to a serializable."""

            if isinstance(obj, _JaxArray | _NumpyArray | _NumpyScalar):
                return obj.tolist()
            else:
                raise TypeError(
                    f"Encountered object of type {type(obj)} for which "
                    f"{cls.__name__} has no default conversion to serializable"
                )

        return msgpack.Packer(default=default)

    def __init__(self, port: int = 8765):
        self.port = port
        self._clients = set()
        self._message_queue = queue.Queue()
        self._server_thread = None
        self._packer = self.init_packer()

    def start(self):
        """Start the streamer in a background thread."""
        if self._server_thread is not None:
            logging.info(f"WebSocket streamer already running on port {self.port}")
            return

        logging.info(f"Starting WebSocket streamer on port {self.port}...")
        self._server_thread = threading.Thread(target=self._run_server, daemon=True)
        self._server_thread.start()
        logging.info(f"WebSocket streamer thread started on port {self.port}")

    def broadcast(self, stream: Livestream, raw: Content, metadata: dict | None = None) -> None:
        """Queue content for broadcast to all connected clients."""
        self._message_queue.put((stream, raw, metadata or {}))

    def _run_server(self):
        """Run the async server in its own event loop."""
        try:
            logging.info(
                f"WebSocket server thread running, binding to 0.0.0.0:{self.port}"
            )
            asyncio.run(self._async_server())
        except Exception as e:
            logging.error(f"WebSocket streamer error: {e}", exc_info=True)

    async def _async_server(self):
        """The actual WebSocket server."""

        async def handler(websocket):
            self._clients.add(websocket)
            try:
                # Just keep the connection alive
                await websocket.wait_closed()
            finally:
                self._clients.discard(websocket)

        async def broadcast_loop():
            """Send queued messages to all clients."""
            while True:
                if not self._message_queue.empty():
                    stream, raw, metadata = self._message_queue.get()
                    message = {stream: process(raw, stream=stream)}
                    message |= metadata
                    message |= {"processed_time": _msgpack_time_now()}
                    message = self._packer.pack(message)

                    # Snapshot for safe iteration (avoids concurrent modification)
                    clients_snapshot = list(self._clients)

                    disconnected = []
                    for client in clients_snapshot:
                        try:
                            await client.send(message)
                        except (ConnectionClosed, ConnectionClosedError, ConnectionClosedOK) as e:
                            # WebSocket-specific disconnect exceptions
                            logging.debug(f"Client disconnected: {e}")
                            disconnected.append(client)
                        except Exception as e:
                            # Log unexpected errors but still disconnect
                            logging.warning(f"Unexpected error sending to client: {e}")
                            disconnected.append(client)

                    # Clean up disconnected clients
                    if disconnected:
                        self._clients.difference_update(disconnected)

                await asyncio.sleep(0.001)

        # Start both the server and stream loop
        async with websockets.asyncio.server.serve(
            handler, "0.0.0.0", self.port, compression=None
        ):
            await broadcast_loop()


_global_streamer = None


def _msgpack_time_now() -> msgpack.Timestamp:
    return msgpack.Timestamp((ns := time_ns()) // int(1e9), ns % int(1e9))


def _ensure_global_streamer():
    global _global_streamer
    if _global_streamer is None:
        streamer = WebsocketStreamer()
        streamer.start()
        _global_streamer = streamer


def livestream(streams: dict[Livestream, Content]):
    _ensure_global_streamer()
    sourced_time = _msgpack_time_now()
    for stream, raw in streams.items():
        _global_streamer.broadcast(  # pyright: ignore[reportOptionalMemberAccess]
            stream, raw, metadata={"sourced_time": sourced_time}
        )
