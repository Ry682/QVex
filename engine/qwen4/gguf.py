"""GGUF reader: header, metadata and tensor table.

Works on anything indexable as bytes (an mmap of the file, or the first few MB of
it fetched over HTTP), so the same code inspects a remote file and loads a local
one. Tensor data is never copied here: a tensor is (type, shape, absolute offset,
byte size), and the caller slices the mmap it already has.

Format (v3): magic "GGUF", u32 version, u64 n_tensors, u64 n_kv, then n_kv
key/value pairs, then n_tensors tensor infos, then padding to general.alignment,
then the data. Dimensions are listed fastest-varying first (ggml order), the
reverse of numpy/MLX shape order.
"""

import struct
from dataclasses import dataclass

# ggml type id -> (name, values per block, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}

# metadata value types: id -> struct format (None: string / array, handled apart)
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9


@dataclass
class Tensor:
    name: str
    type_id: int
    dims: tuple[int, ...]  # ggml order: fastest-varying first
    offset: int            # absolute offset in the file

    @property
    def type(self) -> str:
        return GGML_TYPES[self.type_id][0]

    @property
    def shape(self) -> tuple[int, ...]:
        """numpy/MLX order (slowest first)."""
        return tuple(reversed(self.dims))

    @property
    def n_values(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        _, block, size = GGML_TYPES[self.type_id]
        return self.n_values // block * size


@dataclass
class GGUF:
    version: int
    meta: dict
    tensors: dict[str, Tensor]
    data_offset: int  # where tensor data starts (tensor offsets are already absolute)


class _Cursor:
    def __init__(self, buf):
        self.buf, self.pos = buf, 0

    def take(self, n: int):
        end = self.pos + n
        if end > len(self.buf):
            raise EOFError(f"header needs more than {len(self.buf)} bytes")
        b = self.buf[self.pos:end]
        self.pos = end
        return b

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return bytes(self.take(self.unpack("<Q"))).decode("utf-8", errors="replace")

    def value(self, vtype: int):
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            itype, n = self.unpack("<I"), self.unpack("<Q")
            if itype in _SCALAR:  # bulk-unpack numeric arrays (token types, scores...)
                fmt = _SCALAR[itype]
                size = struct.calcsize(fmt)
                return list(struct.unpack(f"<{n}{fmt[1]}", self.take(n * size)))
            return [self.value(itype) for _ in range(n)]
        return self.unpack(_SCALAR[vtype])


def parse(buf) -> GGUF:
    """Parse header + tensor table. Raises EOFError if buf is too short."""
    c = _Cursor(buf)
    if bytes(c.take(4)) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = c.unpack("<I")
    if version < 2:
        raise ValueError(f"GGUF v{version} not supported")
    n_tensors, n_kv = c.unpack("<Q"), c.unpack("<Q")

    meta = {}
    for _ in range(n_kv):
        key = c.string()
        meta[key] = c.value(c.unpack("<I"))

    infos = []
    for _ in range(n_tensors):
        name = c.string()
        dims = tuple(c.unpack("<Q") for _ in range(c.unpack("<I")))
        infos.append((name, dims, c.unpack("<I"), c.unpack("<Q")))

    align = meta.get("general.alignment", 32)
    data_offset = (c.pos + align - 1) // align * align
    tensors = {n: Tensor(n, t, d, data_offset + o) for n, d, t, o in infos}
    return GGUF(version, meta, tensors, data_offset)


def open_gguf(path) -> tuple[GGUF, "mmap.mmap"]:
    """Parse a local file; returns the header and the read-only mmap backing it."""
    import mmap
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return parse(mm), mm
