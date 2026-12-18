"""Reader for Deadly Premonition ``XMD`` models (magic ``XMD2``/``XMD3``).

An ``XMD`` file may either store the payload directly or wrap it in an ``XZP1``
zlib container.  The payload holds materials, a skeleton, shapes with their
geometry, and per-shape bone palettes.  Shape material IDs index the companion
XPC package's material-block table (``0xFFFF`` means unassigned).  Legacy
``XMD2`` files use a 144-byte header, 64-byte shapes and fixed-point
normals/tangents.

Format notes are based on
https://reshax.com/topic/19384-deadly-premonition-pc-xmd/
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "MeshData",
    "XMDBone",
    "XMDFormatError",
    "XMDModel",
    "XMDShape",
    "parse_xmd",
    "unwrap_xmd",
]

# XMD positions and bone transforms are stored in decimetres.
XMD_UNIT_SCALE = 0.1

_HEADER_SIZE = 172
_XMD2_HEADER_SIZE = 144
_XMD2_SHAPE_SIZE = 64
_SHAPE_SIZE = 80
_BONE_SIZE = 144
_PALETTE_RECORD_SIZE = 80
_PALETTE_DATA_SIZE = 76
_NAME_ENCODING = "cp932"

_XMD_MAGIC = b"XMD3"
_XMD2_MAGIC = b"XMD2"
_XZP_MAGIC = b"XZP1"
_STRIP_ENDER = 0xFFFF


class XMDFormatError(ValueError):
    """Raised when a file does not look like a valid XMD model."""


@dataclass(frozen=True)
class XMDBone:
    """One skeleton bone with its local transform and inverse bind matrix."""

    name: str
    #: Index of the parent bone, or ``None`` for a root bone.
    parent: int | None
    #: Row-major 4x4 local transform (16 floats).
    local_matrix: tuple[float, ...]
    #: Row-major 4x4 inverse bind matrix (16 floats).
    inverse_bind_matrix: tuple[float, ...]


@dataclass(frozen=True)
class XMDShape:
    """One drawable shape (a mesh piece) inside a model."""

    name: str
    #: Material ID into the companion XPC package's material-block table, or
    #: ``None`` for the 0xFFFF sentinel.
    material_index: int | None
    primary_bone: int
    #: Bounding volume stored in the file: centre, half extents and radius.
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    radius: float
    index_count: int
    element_count: int
    index_offset: int
    element_offset: int
    flags: int
    #: Level-of-detail index (0-3) stored in the shape flags word.
    lod: int = 0

    @property
    def palette_index(self) -> int:
        return self.flags & 0xFF


@dataclass(frozen=True)
class MeshData:
    """Geometry for one shape, decoded into render-ready arrays."""

    positions: np.ndarray
    uvs: np.ndarray | None
    normals: np.ndarray | None
    tangents: np.ndarray | None
    colors: np.ndarray | None
    #: Global bone indices for up to four influences per vertex.
    joints: np.ndarray | None
    #: Normalised skin weights matching :attr:`joints`.
    weights: np.ndarray | None
    #: Triangle list as ``(N, 3)`` unsigned integers.
    indices: np.ndarray

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])


def unwrap_xmd(data: bytes) -> bytes:
    """Return the raw XMD payload from a file or ``XZP1`` wrapper."""
    if data[:4] == _XZP_MAGIC:
        if len(data) < 16:
            raise XMDFormatError("truncated XZP1 header")
        _total, compressed_size, uncompressed_size = struct.unpack_from("<III", data, 4)
        start = 16
        end = start + compressed_size if 0 < compressed_size <= len(data) - start else len(data)
        try:
            payload = zlib.decompress(data[start:end])
        except zlib.error as exc:
            raise XMDFormatError(f"cannot decompress XZP1 payload: {exc}") from exc
        if uncompressed_size and len(payload) != uncompressed_size:
            raise XMDFormatError(
                f"XZP1 size mismatch: header says {uncompressed_size}, got {len(payload)}"
            )
        data = payload
    if data[:4] not in (_XMD_MAGIC, _XMD2_MAGIC):
        raise XMDFormatError(f"not an XMD model (magic {data[:4]!r})")
    return data


@dataclass
class XMDModel:
    """A parsed XMD model."""

    size: int
    total_index_count: int
    total_element_count: int
    element_stride: int
    normal_skin_stride: int
    vertex_layout: str
    material_names: list[str]
    bones: list[XMDBone]
    shapes: list[XMDShape]
    bone_palettes: list[list[int]]
    _data: bytes = b""
    _index_base: int = 0
    _element_base: int = 0
    _normal_skin_base: int = 0
    _fixed_normals: bool = False

    @classmethod
    def from_bytes(cls, data: bytes) -> "XMDModel":
        return _parse_xmd(data)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "XMDModel":
        return _parse_xmd(Path(path).read_bytes())

    def mesh_data(self, shape: XMDShape | int) -> MeshData:
        """Decode the geometry buffer for a shape."""
        if isinstance(shape, int):
            shape = self.shapes[shape]
        return _decode_shape(self, shape)

    def iter_meshes(self):
        """Yield ``(shape, mesh_data)`` for every shape in the model."""
        for shape in self.shapes:
            yield shape, self.mesh_data(shape)

    def material_index_for_id(self, material_id: int | None) -> int | None:
        """Resolve an XPC material ID to an index in :attr:`material_names`.

        Models with their own XPC use contiguous material IDs matching the
        local material table.  Models that share a larger XPC (mostly BG
        levels) use sparse IDs into that package's material-block table; in
        that case the local names correspond to the used IDs in ascending
        order.  Return ``None`` when the ID cannot be resolved locally.
        """
        if material_id is None:
            return None
        used_ids = sorted(
            {
                shape.material_index
                for shape in self.shapes
                if shape.material_index is not None
            }
        )
        if not self.material_names:
            return None
        if material_id not in used_ids:
            return None
        if len(used_ids) == len(self.material_names):
            return used_ids.index(material_id)
        if material_id < len(self.material_names):
            return material_id
        return None


def parse_xmd(data: bytes) -> XMDModel:
    """Parse XMD model bytes (optionally wrapped in ``XZP1``)."""
    return XMDModel.from_bytes(data)


def _u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def _vertex_layout(element_stride: int, data: bytes) -> str:
    if element_stride == 24:
        return "float24"
    if element_stride == 20:
        # Unknown_5 is non-zero for models using half-float positions.
        return "float20" if data[52] == 0 else "half20"
    raise XMDFormatError(f"unsupported element stride {element_stride}")


def _parse_xmd(raw: bytes) -> XMDModel:
    data = unwrap_xmd(raw)
    if data[:4] == _XMD2_MAGIC:
        return _parse_xmd2(data)
    if len(data) < _HEADER_SIZE:
        raise XMDFormatError("truncated XMD header")

    resource_size = _u32(data, 4)
    total_index_count = _u32(data, 8)
    total_element_count = _u32(data, 12)
    material_count, bone_count = struct.unpack_from("<HH", data, 40)
    shape_count = _u32(data, 44) & 0xFFFF
    element_stride = data[57]
    normal_skin_stride = data[58]
    palette_count = struct.unpack_from("<H", data, 90)[0]
    material_offset = _u32(data, 100)
    bone_offset = _u32(data, 104)
    shape_offset = _u32(data, 108)
    index_base = _u32(data, 140)
    element_base = _u32(data, 144)
    normal_skin_base = _u32(data, 148)
    palette_offset = _u32(data, 168)

    layout = _vertex_layout(element_stride, data)
    if resource_size and resource_size > len(data):
        raise XMDFormatError(
            f"XMD claims {resource_size} bytes but payload is {len(data)}"
        )

    def _check(offset: int, length: int, what: str) -> None:
        if length < 0 or offset < 0 or offset + length > len(data):
            raise XMDFormatError(f"{what} lies outside the file")

    _check(material_offset, material_count * 16, "material table")
    _check(bone_offset, bone_count * _BONE_SIZE, "bone table")
    _check(shape_offset, shape_count * _SHAPE_SIZE, "shape table")
    _check(palette_offset, palette_count * _PALETTE_RECORD_SIZE, "bone palette table")

    material_names: list[str] = []
    for i in range(material_count):
        start = material_offset + i * 16
        raw_name = data[start : start + 16].split(b"\0", 1)[0]
        material_names.append(raw_name.decode(_NAME_ENCODING, errors="replace"))

    bones: list[XMDBone] = []
    for i in range(bone_count):
        start = bone_offset + i * _BONE_SIZE
        name = data[start : start + 15].split(b"\0", 1)[0].decode(
            _NAME_ENCODING, errors="replace"
        )
        parent_byte = data[start + 15]
        if parent_byte == 0xFF:
            parent = None
        elif parent_byte < bone_count:
            parent = parent_byte
        else:
            raise XMDFormatError(
                f"bone {i} has out-of-range parent index {parent_byte}"
            )
        local = struct.unpack_from("<16f", data, start + 16)
        inverse = struct.unpack_from("<16f", data, start + 80)
        bones.append(XMDBone(name, parent, local, inverse))

    palettes: list[list[int]] = []
    for i in range(palette_count):
        start = palette_offset + i * _PALETTE_RECORD_SIZE
        _prefix, count = struct.unpack_from("<HH", data, start)
        if count > _PALETTE_DATA_SIZE:
            raise XMDFormatError(f"bone palette {i} is too large ({count} entries)")
        palettes.append(list(data[start + 4 : start + 4 + count]))

    shapes: list[XMDShape] = []
    for i in range(shape_count):
        start = shape_offset + i * _SHAPE_SIZE
        name = data[start : start + 14].split(b"\0", 1)[0].decode(
            _NAME_ENCODING, errors="replace"
        )
        raw_material = struct.unpack_from("<H", data, start + 14)[0]
        material_index = None if raw_material == 0xFFFF else raw_material
        _unknown0, primary_bone = struct.unpack_from("<hh", data, start + 16)
        lod = (_u32(data, start + 20) >> 12) & 0x3
        center = struct.unpack_from("<3f", data, start + 24)
        half_extents = struct.unpack_from("<3f", data, start + 36)
        radius = struct.unpack_from("<f", data, start + 48)[0]
        index_count, element_count, index_offset, element_offset, flags = (
            struct.unpack_from("<5I", data, start + 52)
        )
        _check(index_base + index_offset * 2, index_count * 2, f"indices of {name!r}")
        _check(
            element_base + element_offset * element_stride,
            element_count * element_stride,
            f"elements of {name!r}",
        )
        if normal_skin_base:
            _check(
                normal_skin_base + element_offset * normal_skin_stride,
                element_count * normal_skin_stride,
                f"normal/skin data of {name!r}",
            )
        shapes.append(
            XMDShape(
                name=name,
                material_index=material_index,
                primary_bone=primary_bone,
                center=center,
                half_extents=half_extents,
                radius=radius,
                index_count=index_count,
                element_count=element_count,
                index_offset=index_offset,
                element_offset=element_offset,
                flags=flags,
                lod=lod,
            )
        )

    model = XMDModel(
        size=len(data),
        total_index_count=total_index_count,
        total_element_count=total_element_count,
        element_stride=element_stride,
        normal_skin_stride=normal_skin_stride,
        vertex_layout=layout,
        material_names=material_names,
        bones=bones,
        shapes=shapes,
        bone_palettes=palettes,
        _data=data,
        _index_base=index_base,
        _element_base=element_base,
        _normal_skin_base=normal_skin_base,
    )
    return model


def _parse_xmd2(data: bytes) -> XMDModel:
    if len(data) < _XMD2_HEADER_SIZE:
        raise XMDFormatError("truncated XMD header")

    resource_size = _u32(data, 4)
    total_index_count = _u32(data, 8)
    total_element_count = _u32(data, 12)
    material_count, bone_count = struct.unpack_from("<HH", data, 0x14)
    shape_count = _u32(data, 0x18)
    element_stride = data[0x21]
    normal_skin_stride = data[0x22]
    material_offset = _u32(data, 0x4C)
    bone_offset = _u32(data, 0x50)
    shape_offset = _u32(data, 0x54)
    index_base = _u32(data, 0x70)
    element_base = _u32(data, 0x74)
    normal_skin_base = _u32(data, 0x78)

    if element_stride != 24:
        raise XMDFormatError(f"unsupported XMD2 element stride {element_stride}")
    if resource_size and resource_size > len(data):
        raise XMDFormatError(
            f"XMD claims {resource_size} bytes but payload is {len(data)}"
        )

    def _check(offset: int, length: int, what: str) -> None:
        if length < 0 or offset < 0 or offset + length > len(data):
            raise XMDFormatError(f"{what} lies outside the file")

    _check(material_offset, material_count * 16, "material table")
    _check(bone_offset, bone_count * _BONE_SIZE, "bone table")
    _check(shape_offset, shape_count * _XMD2_SHAPE_SIZE, "shape table")

    material_names: list[str] = []
    for i in range(material_count):
        start = material_offset + i * 16
        raw_name = data[start : start + 16].split(b"\0", 1)[0]
        material_names.append(raw_name.decode(_NAME_ENCODING, errors="replace"))

    bones: list[XMDBone] = []
    for i in range(bone_count):
        start = bone_offset + i * _BONE_SIZE
        name = data[start : start + 15].split(b"\0", 1)[0].decode(
            _NAME_ENCODING, errors="replace"
        )
        parent_byte = data[start + 15]
        if parent_byte == 0xFF:
            parent = None
        elif parent_byte < bone_count:
            parent = parent_byte
        else:
            raise XMDFormatError(
                f"bone {i} has out-of-range parent index {parent_byte}"
            )
        local = struct.unpack_from("<16f", data, start + 16)
        inverse = struct.unpack_from("<16f", data, start + 80)
        bones.append(XMDBone(name, parent, local, inverse))

    shapes: list[XMDShape] = []
    for i in range(shape_count):
        start = shape_offset + i * _XMD2_SHAPE_SIZE
        name = data[start : start + 10].split(b"\0", 1)[0].decode(
            _NAME_ENCODING, errors="replace"
        )
        raw_material = struct.unpack_from("<H", data, start + 10)[0]
        material_index = raw_material if raw_material < material_count else None
        index_count, element_count, index_offset, element_offset = struct.unpack_from(
            "<4I", data, start + 48
        )
        _check(index_base + index_offset * 2, index_count * 2, f"indices of {name!r}")
        _check(
            element_base + element_offset * element_stride,
            element_count * element_stride,
            f"elements of {name!r}",
        )
        if normal_skin_base:
            _check(
                normal_skin_base + element_offset * normal_skin_stride,
                element_count * normal_skin_stride,
                f"normal/skin data of {name!r}",
            )
        shapes.append(
            XMDShape(
                name=name,
                material_index=material_index,
                primary_bone=0,
                center=(0.0, 0.0, 0.0),
                half_extents=(0.0, 0.0, 0.0),
                radius=0.0,
                index_count=index_count,
                element_count=element_count,
                index_offset=index_offset,
                element_offset=element_offset,
                flags=0,
            )
        )

    return XMDModel(
        size=len(data),
        total_index_count=total_index_count,
        total_element_count=total_element_count,
        element_stride=element_stride,
        normal_skin_stride=normal_skin_stride,
        vertex_layout="float24",
        material_names=material_names,
        bones=bones,
        shapes=shapes,
        bone_palettes=[list(range(bone_count))],
        _data=data,
        _index_base=index_base,
        _element_base=element_base,
        _normal_skin_base=normal_skin_base,
        _fixed_normals=True,
    )


def _decode_shape(model: XMDModel, shape: XMDShape) -> MeshData:
    data = model._data
    layout = model.vertex_layout
    stride = model.element_stride
    count = shape.element_count
    element_start = model._element_base + shape.element_offset * stride
    raw = data[element_start : element_start + count * stride]
    elements = np.frombuffer(raw, dtype=np.uint8).reshape(count, stride)

    if layout == "half20":
        positions = elements[:, 0:6].copy().view("<f2").reshape(count, 3).astype(np.float32)
        uv_start = 8
        joint_start = 12
        weight_start = 16
        has_weighted_skin = True
    elif layout == "float24":
        positions = elements[:, 0:12].copy().view("<f4").reshape(count, 3)
        uv_start = 12
        joint_start = 16
        weight_start = 20
        has_weighted_skin = True
    else:  # float20
        positions = elements[:, 0:12].copy().view("<f4").reshape(count, 3)
        uv_start = 12
        joint_start = 16
        weight_start = None
        has_weighted_skin = False

    uvs = elements[:, uv_start : uv_start + 4].copy().view("<f2").reshape(count, 2).astype(
        np.float32
    )

    palette = (
        model.bone_palettes[shape.palette_index]
        if shape.palette_index < len(model.bone_palettes)
        else None
    )

    joints: np.ndarray | None = None
    weights: np.ndarray | None = None
    if palette is not None and model.bones:
        palette_array = np.asarray(palette, dtype=np.int64)
        if len(palette_array):
            fallback = int(palette_array[0])
            if has_weighted_skin:
                local_joints = elements[:, joint_start : joint_start + 4].astype(np.int64)
                raw_weights = elements[:, weight_start : weight_start + 4].astype(np.float32)
                totals = raw_weights.sum(axis=1, keepdims=True)
                zero_rows = totals[:, 0] <= 0
                safe_totals = np.where(totals > 0, totals, 1.0)
                weights = raw_weights / safe_totals
                if zero_rows.any():
                    weights[zero_rows, 0] = 1.0
                joints = np.empty((count, 4), dtype=np.uint16)
                for slot in range(4):
                    idx = local_joints[:, slot]
                    valid = (idx >= 0) & (idx < len(palette_array)) & (raw_weights[:, slot] > 0)
                    mapped = np.where(valid, palette_array[np.clip(idx, 0, len(palette_array) - 1)], fallback)
                    if zero_rows.any() and slot == 0:
                        mapped = np.where(zero_rows, fallback, mapped)
                    joints[:, slot] = mapped.astype(np.uint16)
            else:
                local = elements[:, joint_start].astype(np.int64)
                if len(palette_array) == 1:
                    mapped = np.full(count, fallback, dtype=np.int64)
                else:
                    valid = (local >= 0) & (local < len(palette_array))
                    mapped = np.where(
                        valid,
                        palette_array[np.clip(local, 0, len(palette_array) - 1)],
                        fallback,
                    )
                joints = np.zeros((count, 4), dtype=np.uint16)
                joints[:, 0] = mapped.astype(np.uint16)
                weights = np.zeros((count, 4), dtype=np.float32)
                weights[:, 0] = 1.0

    normals: np.ndarray | None = None
    tangents: np.ndarray | None = None
    colors: np.ndarray | None = None
    normal_stride = model.normal_skin_stride
    normal_base = model._normal_skin_base
    if normal_base and normal_stride in (12, 16) and count:
        normal_start = normal_base + shape.element_offset * normal_stride
        if model._fixed_normals:
            ns = np.frombuffer(
                data[normal_start : normal_start + count * normal_stride], dtype="<i2"
            ).reshape(count, normal_stride // 2)
            normals = ns[:, 0:3].astype(np.float32) / 32767.0
            tangents = ns[:, 4:7].astype(np.float32) / 32767.0
        else:
            ns = np.frombuffer(
                data[normal_start : normal_start + count * normal_stride], dtype=np.uint8
            ).reshape(count, normal_stride)
            normals = ns[:, 0:6].copy().view("<f2").reshape(count, 3).astype(np.float32)
            tangents = ns[:, 6:12].copy().view("<f2").reshape(count, 3).astype(np.float32)
            if not np.isfinite(normals).all():
                normals = None
            if not np.isfinite(tangents).all():
                tangents = None
            if normal_stride == 16:
                colors = ns[:, 12:16].copy()

    index_start = model._index_base + shape.index_offset * 2
    raw_indices = np.frombuffer(
        data[index_start : index_start + shape.index_count * 2], dtype="<u2"
    )
    triangles = _triangulate_strips(raw_indices, count)

    return MeshData(
        positions=positions,
        uvs=uvs,
        normals=normals,
        tangents=tangents,
        colors=colors,
        joints=joints,
        weights=weights,
        indices=triangles,
    )


def _triangulate_strips(indices: np.ndarray, vertex_count: int) -> np.ndarray:
    values = np.asarray(indices)
    length = values.size
    if length < 3:
        return np.zeros((0, 3), dtype=np.uint32)

    ends = np.flatnonzero(values == _STRIP_ENDER)
    if ends.size:
        starts = np.concatenate(([0], ends + 1))
        stops = np.concatenate((ends, [length]))
        lengths = stops - starts
        keep = lengths >= 3
        starts = starts[keep]
        lengths = lengths[keep]
    else:
        starts = np.array([0], dtype=np.intp)
        lengths = np.array([length], dtype=np.intp)
    if lengths.size == 0:
        return np.zeros((0, 3), dtype=np.uint32)

    triangle_counts = lengths - 2
    total = int(triangle_counts.sum())
    offsets = np.cumsum(triangle_counts) - triangle_counts
    local = np.arange(total, dtype=np.intp) - np.repeat(offsets, triangle_counts)
    base = np.repeat(starts, triangle_counts) + local

    a = values[base].astype(np.int64)
    b = values[base + 1].astype(np.int64)
    c = values[base + 2].astype(np.int64)

    odd = (local & 1).astype(bool)
    if odd.any():
        swapped = a[odd].copy()
        a[odd] = b[odd]
        b[odd] = swapped

    valid = (
        (a != b)
        & (b != c)
        & (a != c)
        & (a < vertex_count)
        & (b < vertex_count)
        & (c < vertex_count)
    )
    if not valid.all():
        a = a[valid]
        b = b[valid]
        c = c[valid]
    return np.stack((a, b, c), axis=1).astype(np.uint32)
