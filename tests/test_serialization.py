import jax.numpy as jnp
import msgpack
import numpy as np
import pytest

from livestreaming.streamer import WebsocketStreamer


def unpack(packed: bytes):
    return msgpack.unpackb(packed, timestamp=3)


@pytest.fixture
def packer():
    return WebsocketStreamer.init_packer()


class TestMsgpackSerialization:
    def test_pack_numpy_array(self, packer):
        data = {"arr": np.array([1, 2, 3])}
        result = unpack(packer.pack(data))
        assert result["arr"] == [1, 2, 3]

    def test_pack_numpy_scalar(self, packer):
        data = {"val": np.float32(3.14)}
        result = unpack(packer.pack(data))
        assert isinstance(result["val"], float)
        assert abs(result["val"] - 3.14) < 0.001

    def test_pack_jax_array(self, packer):
        data = {"arr": jnp.array([10, 20, 30])}
        result = unpack(packer.pack(data))
        assert result["arr"] == [10, 20, 30]

    def test_pack_multidimensional(self, packer):
        data = {"mat": jnp.array([[1, 2], [3, 4]])}
        result = unpack(packer.pack(data))
        assert result["mat"] == [[1, 2], [3, 4]]

    def test_pack_native_types(self, packer):
        data = {
            "int": 42,
            "float": 3.14,
            "str": "hello",
            "bool": True,
            "none": None,
            "list": [1, 2, 3],
            "dict": {"nested": "value"},
        }
        result = unpack(packer.pack(data))
        assert result["int"] == 42
        assert result["float"] == 3.14
        assert result["str"] == "hello"
        assert result["bool"] is True
        assert result["none"] is None
        assert result["list"] == [1, 2, 3]
        assert result["dict"] == {"nested": "value"}

    def test_pack_nested_dict_with_arrays(self, packer):
        data = {
            "jax_arr": jnp.array([1, 2]),
            "nested": {
                "np_arr": np.array([3, 4]),
                "scalar": np.int32(5),
            },
        }
        result = unpack(packer.pack(data))
        assert result["jax_arr"] == [1, 2]
        assert result["nested"]["np_arr"] == [3, 4]
        assert result["nested"]["scalar"] == 5

    def test_pack_unsupported_type_raises(self, packer):
        class Custom:
            pass

        with pytest.raises(TypeError, match="no default conversion"):
            packer.pack({"obj": Custom()})
