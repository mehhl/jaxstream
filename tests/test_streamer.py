import asyncio
import statistics
import time

import jax.numpy as jnp
import msgpack
import numpy as np
import pytest
import websockets

from livestreaming.streamer import WebsocketStreamer, livestream
import livestreaming.streamer as _streamer_mod


@pytest.fixture
async def streamer(free_port):
    """Start a WebsocketStreamer on a free port."""
    s = WebsocketStreamer(port=free_port)
    s.start()
    await asyncio.sleep(0.1)  # let the server bind
    yield s


async def _connect_and_receive(port, timeout=2.0):
    """Connect to streamer, receive one message, return unpacked dict."""
    async with websockets.connect(f"ws://localhost:{port}") as ws:
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        return msgpack.unpackb(raw, timestamp=3)


@pytest.mark.asyncio
async def test_start_and_connect(streamer, free_port):
    async with websockets.connect(f"ws://localhost:{free_port}") as ws:
        assert ws.protocol.state.name == "OPEN"


@pytest.mark.asyncio
async def test_broadcast_to_client(streamer, free_port):
    async with websockets.connect(f"ws://localhost:{free_port}") as ws:
        await asyncio.sleep(0.05)
        streamer.broadcast("default", {"val": 42})
        raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
        data = msgpack.unpackb(raw, timestamp=3)
        assert data["default"] == {"val": 42}
        assert "processed_time" in data


@pytest.mark.asyncio
async def test_broadcast_numpy_array(streamer, free_port):
    async with websockets.connect(f"ws://localhost:{free_port}") as ws:
        await asyncio.sleep(0.05)
        streamer.broadcast("default", {"arr": np.array([1.0, 2.0, 3.0])})
        raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
        data = msgpack.unpackb(raw, timestamp=3)
        assert data["default"] == {"arr": [1.0, 2.0, 3.0]}


@pytest.mark.asyncio
async def test_broadcast_jax_array(streamer, free_port):
    async with websockets.connect(f"ws://localhost:{free_port}") as ws:
        await asyncio.sleep(0.05)
        streamer.broadcast("default", {"arr": jnp.array([4.0, 5.0, 6.0])})
        raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
        data = msgpack.unpackb(raw, timestamp=3)
        assert data["default"] == {"arr": [4.0, 5.0, 6.0]}


@pytest.mark.asyncio
async def test_broadcast_no_clients(streamer, free_port):
    """Broadcasting with no connected clients should not raise."""
    streamer.broadcast("default", {"val": 1})
    await asyncio.sleep(0.1)  # let the broadcast loop process it


@pytest.mark.asyncio
async def test_client_disconnect(streamer, free_port):
    ws1 = await websockets.connect(f"ws://localhost:{free_port}")
    ws2 = await websockets.connect(f"ws://localhost:{free_port}")
    await asyncio.sleep(0.05)

    # Disconnect ws1
    await ws1.close()
    await asyncio.sleep(0.05)

    # Broadcast should still reach ws2
    streamer.broadcast("default", {"val": 99})
    raw = await asyncio.wait_for(ws2.recv(), timeout=2.0)
    data = msgpack.unpackb(raw, timestamp=3)
    assert data["default"] == {"val": 99}

    await ws2.close()


@pytest.mark.asyncio
async def test_livestream_convenience(free_port):
    """End-to-end test of the global livestream() function."""
    # Inject a streamer on our free port into the global slot
    # (reset_global_streamer autouse fixture handles cleanup)
    s = WebsocketStreamer(port=free_port)
    s.start()
    _streamer_mod._global_streamer = s
    await asyncio.sleep(0.1)

    async with websockets.connect(f"ws://localhost:{free_port}") as ws:
        await asyncio.sleep(0.05)
        livestream({"default": {"data": 1}})
        raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
        data = msgpack.unpackb(raw, timestamp=3)
        assert data["default"]["data"] == 1
        assert "sourced_time" in data
        assert "processed_time" in data


@pytest.mark.asyncio
async def test_broadcast_latency_under_50ms(streamer, free_port):
    """Broadcast-to-receive latency should be under 50ms on localhost."""
    async with websockets.connect(f"ws://localhost:{free_port}") as ws:
        await asyncio.sleep(0.1)

        latencies = []
        for _ in range(20):
            t0 = time.perf_counter()
            streamer.broadcast("default", {"tick": 1})
            await asyncio.wait_for(ws.recv(), timeout=2.0)
            latencies.append((time.perf_counter() - t0) * 1000)  # ms

        median_ms = statistics.median(latencies)
        print(f"Broadcast latency: median={median_ms:.1f}ms, "
              f"min={min(latencies):.1f}ms, max={max(latencies):.1f}ms")
        assert median_ms < 50, f"Median latency {median_ms:.1f}ms exceeds 50ms"


def test_double_start_is_noop(free_port):
    """Calling start() twice should not create a second server thread."""
    s = WebsocketStreamer(port=free_port)
    s.start()
    first_thread = s._server_thread
    s.start()
    assert s._server_thread is first_thread


@pytest.mark.asyncio
async def test_rapid_broadcasts(streamer, free_port):
    """All messages arrive in order under rapid-fire broadcasting."""
    count = 100
    async with websockets.connect(f"ws://localhost:{free_port}") as ws:
        await asyncio.sleep(0.05)
        for i in range(count):
            streamer.broadcast("default", {"i": i})

        received = []
        for _ in range(count):
            raw = await asyncio.wait_for(ws.recv(), timeout=5)
            msg = msgpack.unpackb(raw, timestamp=3)
            received.append(msg["default"]["i"])

        assert received == list(range(count))
