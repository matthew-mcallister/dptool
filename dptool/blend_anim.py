"""Blender ``.blend`` export for Deadly Premonition animation clips.

An XAM clip becomes a linkable Blender Action whose fcurves address pose bones
by name.  The action is baked relative to a skeleton rest pose: either the rest
pose of a supplied model or, when no model is given, the clip's first sample.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .blend import (
    _BlenderFile,
    _frame_viewports,
    _load_bpy,
    _save_blend,
    _unique_names,
    _Y_UP_TO_Z_UP,
)
from .xam import XAMClip
from .xmd import XMDBone, XMDModel, XMD_UNIT_SCALE

__all__ = [
    "convert_xam_to_blend",
]

#: Playback rate used for tick-based XAM timelines (one tick per frame).
XAM_FPS = 60

_CHANNEL_KINDS = ("scale", "rotation", "translation")
_CHUNK_SAMPLES = 256
_KEY_EPSILON = 1e-5


def _warn(message: str) -> None:
    print(f"dptool: warning: {message}", file=sys.stderr)


# -- transform helpers ----------------------------------------------------


def _quaternion_matrices(quats, *, conjugate: bool = False) -> np.ndarray:
    """Return rotation matrices for XY(Z)W quaternions."""
    q = np.asarray(quats, dtype=np.float64)
    if conjugate:
        q = q.copy()
        q[..., :3] *= -1.0
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.where(norm > 0.0, norm, 1.0)
    q = q / norm
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    result = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    result[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    result[..., 0, 1] = 2.0 * (x * y - z * w)
    result[..., 0, 2] = 2.0 * (x * z + y * w)
    result[..., 1, 0] = 2.0 * (x * y + z * w)
    result[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    result[..., 1, 2] = 2.0 * (y * z - x * w)
    result[..., 2, 0] = 2.0 * (x * z - y * w)
    result[..., 2, 1] = 2.0 * (y * z + x * w)
    result[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return result


def _matrices_to_quaternions(rotations: np.ndarray) -> np.ndarray:
    """Return XY(Z)W quaternions for a batch of rotation matrices."""
    r = np.asarray(rotations, dtype=np.float64)
    shape = r.shape[:-2]
    flat = r.reshape(-1, 3, 3)
    count = flat.shape[0]
    out = np.empty((count, 4), dtype=np.float64)
    if count == 0:
        return out.reshape(shape + (4,))

    m00 = flat[:, 0, 0]
    m11 = flat[:, 1, 1]
    m22 = flat[:, 2, 2]
    trace = m00 + m11 + m22
    choice = np.argmax(
        np.stack((trace, m00, m11, m22), axis=1), axis=1
    )

    def divide(values, divisors):
        return values / np.where(np.abs(divisors) > 1e-12, divisors, 1.0)

    q = np.zeros((count, 4), dtype=np.float64)

    mask = choice == 0
    if mask.any():
        s = np.sqrt(np.maximum(trace[mask] + 1.0, 0.0)) * 2.0
        q[mask, 3] = 0.25 * s
        q[mask, 0] = divide(flat[mask, 2, 1] - flat[mask, 1, 2], s)
        q[mask, 1] = divide(flat[mask, 0, 2] - flat[mask, 2, 0], s)
        q[mask, 2] = divide(flat[mask, 1, 0] - flat[mask, 0, 1], s)
    mask = choice == 1
    if mask.any():
        s = np.sqrt(
            np.maximum(1.0 + m00[mask] - m11[mask] - m22[mask], 0.0)
        ) * 2.0
        q[mask, 3] = divide(flat[mask, 2, 1] - flat[mask, 1, 2], s)
        q[mask, 0] = 0.25 * s
        q[mask, 1] = divide(flat[mask, 0, 1] + flat[mask, 1, 0], s)
        q[mask, 2] = divide(flat[mask, 0, 2] + flat[mask, 2, 0], s)
    mask = choice == 2
    if mask.any():
        s = np.sqrt(
            np.maximum(1.0 + m11[mask] - m00[mask] - m22[mask], 0.0)
        ) * 2.0
        q[mask, 3] = divide(flat[mask, 0, 2] - flat[mask, 2, 0], s)
        q[mask, 0] = divide(flat[mask, 0, 1] + flat[mask, 1, 0], s)
        q[mask, 1] = 0.25 * s
        q[mask, 2] = divide(flat[mask, 1, 2] + flat[mask, 2, 1], s)
    mask = choice == 3
    if mask.any():
        s = np.sqrt(
            np.maximum(1.0 + m22[mask] - m00[mask] - m11[mask], 0.0)
        ) * 2.0
        q[mask, 3] = divide(flat[mask, 1, 0] - flat[mask, 0, 1], s)
        q[mask, 0] = divide(flat[mask, 0, 2] + flat[mask, 2, 0], s)
        q[mask, 1] = divide(flat[mask, 1, 2] + flat[mask, 2, 1], s)
        q[mask, 2] = 0.25 * s

    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(norms > 0.0, norms, 1.0)
    return q.reshape(shape + (4,))


def _fix_quaternion_signs(quats: np.ndarray) -> np.ndarray:
    q = np.array(quats, dtype=np.float64, copy=True)
    if len(q) < 2:
        return q
    dots = np.sum(q[1:] * q[:-1], axis=-1)
    signs = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    q[1:] *= signs[:, None]
    return q


def _invertible(matrix: np.ndarray) -> bool:
    basis = np.asarray(matrix, dtype=np.float64)[:3, :3]
    if not np.isfinite(basis).all():
        return False
    determinant = float(np.linalg.det(basis))
    magnitude = float(np.prod(np.linalg.norm(basis, axis=0)))
    if not np.isfinite(determinant) or magnitude < 1e-18:
        return False
    return abs(determinant) > 1e-6 * magnitude


def _decompose_bases(matrices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split affine matrices into location, XYZW quaternion and scale."""
    m = np.asarray(matrices, dtype=np.float64)
    location = m[:, :3, 3]
    basis = m[:, :3, :3]
    scale = np.linalg.norm(basis, axis=1)
    safe_scale = np.where(scale > 1e-9, scale, 1.0)
    rotation = basis / safe_scale[:, None, :]
    determinant = np.linalg.det(rotation)
    mirrored = determinant < 0.0
    if mirrored.any():
        rotation[mirrored, :, 0] *= -1.0
        scale[mirrored, 0] *= -1.0
    quaternion = _matrices_to_quaternions(rotation)
    return location, quaternion, scale


def _rest_components(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a game rest local matrix into rotation, scale and translation."""
    m = np.asarray(matrix, dtype=np.float64)
    translation = m[:3, 3].copy()
    basis = m[:3, :3]
    scale = np.linalg.norm(basis, axis=0)
    safe_scale = np.where(scale > 1e-9, scale, 1.0)
    rotation = basis / safe_scale[None, :]
    return rotation, scale, translation


def _stored_bone_matrix(matrix_col: np.ndarray) -> tuple[float, ...]:
    """Encode a decoded local matrix as an XMD row-vector bone matrix."""
    stored = np.array(matrix_col, dtype=np.float64).T.copy()
    stored[:3, 3] = 0.0
    stored[3, :3] = matrix_col[:3, 3] / XMD_UNIT_SCALE
    stored[3, 3] = 1.0
    return tuple(float(value) for value in stored.ravel())


# -- clip sampling --------------------------------------------------------


def _sample_layout(clip: XAMClip) -> tuple[list[int], np.ndarray]:
    """Return each block's sample count and the frame of every sample."""
    tps = max(1, clip.ticks_per_sample)
    limit = (
        int(np.ceil(clip.timeline_ticks / tps)) if clip.timeline_ticks else None
    )
    lengths: list[int] = []
    offset = 0
    for block in clip.blocks:
        counts = [
            channel.count
            for track in block.tracks
            for channel in (track.scale, track.rotation, track.translation)
        ]
        biggest = max(counts) if counts else 0
        if biggest > 1:
            length = biggest
        elif 0 < clip.block_sample_capacity < 0xFFFF:
            length = clip.block_sample_capacity
            if limit is not None and limit - offset > 0:
                length = min(length, limit - offset)
        elif limit is not None and limit - offset > 0:
            length = limit - offset
        else:
            length = 1
        length = max(1, length)
        lengths.append(length)
        offset += length
    frames = np.arange(offset, dtype=np.int64) * tps
    return lengths, frames


def _fill_missing(values: np.ndarray) -> np.ndarray:
    present = ~np.isnan(values[:, 0])
    indices = np.where(present, np.arange(len(values)), 0)
    last = np.maximum.accumulate(indices)
    filled = values[last]
    first = int(np.argmax(present))
    filled[:first] = values[first]
    return filled.astype(np.float32)


def _clip_channels(
    clip: XAMClip, lengths: Sequence[int], sample_count: int
) -> list[dict[str, np.ndarray | None]]:
    channels: list[dict[str, np.ndarray | None]] = []
    for node_index in range(clip.node_count):
        node: dict[str, np.ndarray | None] = {}
        for kind in _CHANNEL_KINDS:
            width = 4 if kind == "rotation" else 3
            raw = np.full((sample_count, width), np.nan, dtype=np.float32)
            offset = 0
            for block, block_length in zip(clip.blocks, lengths):
                track = block.tracks[node_index]
                channel = getattr(track, kind)
                if channel.count:
                    values = np.asarray(channel.values, dtype=np.float32)
                    if channel.count == 1:
                        raw[offset : offset + block_length] = values[0]
                    else:
                        count = min(channel.count, block_length)
                        raw[offset : offset + count] = values[:count]
                        if count < block_length:
                            raw[offset + count : offset + block_length] = values[
                                count - 1
                            ]
                offset += block_length
            if np.isnan(raw[:, 0]).all():
                node[kind] = None
                continue
            values = _fill_missing(raw)
            if kind == "rotation":
                norms = np.linalg.norm(values, axis=1, keepdims=True)
                values = values / np.where(norms > 0.0, norms, 1.0)
                values = _fix_quaternion_signs(values).astype(np.float32)
            elif kind == "translation":
                values = (values * XMD_UNIT_SCALE).astype(np.float32)
            node[kind] = values
        channels.append(node)
    return channels


def _topological_order(parents: Sequence[int | None]) -> list[int]:
    count = len(parents)
    order: list[int] = []
    state = [0] * count

    def visit(index: int) -> None:
        if state[index] == 2:
            return
        if state[index] == 1:
            raise ValueError(f"cyclic bone hierarchy at bone {index}")
        state[index] = 1
        parent = parents[index]
        if parent is not None:
            visit(parent)
        state[index] = 2
        order.append(index)

    for index in range(count):
        visit(index)
    return order


def _local_matrices(
    channels: Sequence[dict[str, np.ndarray | None]],
    fallbacks: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    node_index: int,
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build clip node local matrices for a sample range.

    Returns ``(matrices, rotation, scale, translation)`` as batches.
    """
    count = stop - start
    node = channels[node_index]
    if node["rotation"] is not None:
        rotation = _quaternion_matrices(
            node["rotation"][start:stop], conjugate=True
        )
    else:
        rotation = np.broadcast_to(
            fallbacks[node_index][0], (count, 3, 3)
        ).astype(np.float64)
    if node["scale"] is not None:
        scale = np.asarray(node["scale"][start:stop], dtype=np.float64)
    else:
        scale = np.broadcast_to(fallbacks[node_index][1], (count, 3)).astype(
            np.float64
        )
    if node["translation"] is not None:
        translation = np.asarray(
            node["translation"][start:stop], dtype=np.float64
        )
    else:
        translation = np.broadcast_to(
            fallbacks[node_index][2], (count, 3)
        ).astype(np.float64)
    matrices = np.zeros((count, 4, 4), dtype=np.float64)
    matrices[:, :3, :3] = rotation * scale[:, None, :]
    matrices[:, :3, 3] = translation
    matrices[:, 3, 3] = 1.0
    return matrices, rotation, scale, translation


def _invert_local_batch(
    rotation: np.ndarray, scale: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    count = rotation.shape[0]
    safe_scale = np.where(np.abs(scale) > 1e-12, scale, 1.0)
    basis_inverse = rotation.transpose(0, 2, 1) / safe_scale[:, :, None]
    inverse = np.zeros((count, 4, 4), dtype=np.float64)
    inverse[:, :3, :3] = basis_inverse
    inverse[:, :3, 3] = -np.einsum(
        "nij,nj->ni", basis_inverse, translation
    )
    inverse[:, 3, 3] = 1.0
    return inverse


# -- action building ------------------------------------------------------


def _data_path(bone_name: str, property_name: str) -> str:
    escaped = bone_name.replace("\\", "\\\\").replace('"', '\\"')
    return f'pose.bones["{escaped}"].{property_name}'


def _new_action(bpy, name: str):
    action = bpy.data.actions.new(name)
    if not hasattr(action, "slots"):
        return action, None, action.fcurves
    slot = action.slots.new(id_type="OBJECT", name="skeleton")
    layer = action.layers.new("Layer")
    strip = layer.strips.new(type="KEYFRAME")
    channelbag = strip.channelbag(slot, ensure=True)
    return action, slot, channelbag


def _add_fcurve(
    channelbag,
    group,
    data_path: str,
    index: int,
    frames: np.ndarray,
    values: np.ndarray,
) -> None:
    curve = channelbag.fcurves.new(data_path, index=index)
    if group is not None and hasattr(curve, "group"):
        curve.group = group
    count = len(frames)
    curve.keyframe_points.add(count)
    coordinates = np.empty(count * 2, dtype=np.float32)
    coordinates[0::2] = frames
    coordinates[1::2] = values
    curve.keyframe_points.foreach_set("co", coordinates)
    curve.keyframe_points.foreach_set(
        "interpolation", np.ones(count, dtype=np.int32)
    )
    curve.update()


def _reduce_keys(
    frames: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(frames) == 0:
        return frames, values
    if len(frames) == 1:
        return frames, values
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    differences = np.max(np.abs(np.diff(array, axis=0)), axis=1)
    changed = np.nonzero(differences > _KEY_EPSILON)[0] + 1
    keep = np.concatenate(([0], changed))
    return frames[keep], values[keep]


def _write_bone_channels(
    bpy,
    channelbag,
    bone_name: str,
    frames: np.ndarray,
    location: np.ndarray,
    quaternion: np.ndarray,
    scale: np.ndarray,
) -> None:
    quad = _fix_quaternion_signs(quaternion)
    quad_wxyz = np.column_stack(
        (quad[:, 3], quad[:, 0], quad[:, 1], quad[:, 2])
    )

    specs = (
        ("location", 3, location, np.zeros(3)),
        ("rotation_quaternion", 4, quad_wxyz, np.array([1.0, 0.0, 0.0, 0.0])),
        ("scale", 3, scale, np.ones(3)),
    )
    group = None
    for property_name, width, values, default in specs:
        constant_default = all(
            np.max(np.abs(values[:, index] - default[index])) <= _KEY_EPSILON
            for index in range(width)
        )
        if constant_default:
            continue
        if group is None and hasattr(channelbag, "groups"):
            group = channelbag.groups.new(bone_name)
        kept_frames, kept_values = _reduce_keys(frames, values)
        path = _data_path(bone_name, property_name)
        for index in range(width):
            _add_fcurve(
                channelbag,
                group,
                path,
                index,
                kept_frames,
                kept_values[:, index],
            )


def _bake_action(
    bpy,
    clip: XAMClip,
    action_name: str,
    bone_names: Sequence[str],
    parent_indices: Sequence[int | None],
    rest_local_cols: Sequence[np.ndarray],
    rest_globals: Sequence[np.ndarray],
    rest_globals_inv: Sequence[np.ndarray | None],
    rest_valid: Sequence[bool],
    armature_rest: Sequence[np.ndarray],
    node_to_bone: dict[int, int],
    frames: np.ndarray,
    channels: Sequence[dict[str, np.ndarray | None]],
):
    action, slot, channelbag = _new_action(bpy, action_name)

    clip_parents = [node.parent for node in clip.nodes]
    clip_order = _topological_order(clip_parents)
    bone_order = _topological_order(parent_indices)
    identity = np.eye(4)
    world = np.eye(4)
    world[:3, :3] = _Y_UP_TO_Z_UP
    world_inv = world.T

    fallbacks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for node_index in range(clip.node_count):
        bone_index = node_to_bone.get(node_index)
        if bone_index is not None:
            fallbacks.append(_rest_components(rest_local_cols[bone_index]))
        else:
            fallbacks.append(
                (np.eye(3), np.ones(3, dtype=np.float64), np.zeros(3))
            )

    active_bones: dict[int, int] = {}
    for node_index, bone_index in node_to_bone.items():
        if not rest_valid[bone_index]:
            continue
        node = channels[node_index]
        if any(node[kind] is not None for kind in _CHANNEL_KINDS):
            active_bones.setdefault(bone_index, node_index)

    armature_rest_inv = [
        np.linalg.inv(matrix) if _invertible(matrix) else np.eye(4)
        for matrix in armature_rest
    ]

    sample_count = len(frames)
    collected: dict[int, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {
        bone_index: ([], [], []) for bone_index in active_bones
    }

    for start in range(0, sample_count, _CHUNK_SAMPLES):
        stop = min(start + _CHUNK_SAMPLES, sample_count)
        count = stop - start
        locals_batch = []
        loc_inverses = []
        for node_index in range(clip.node_count):
            matrices, rotation, scale, translation = _local_matrices(
                channels, fallbacks, node_index, start, stop
            )
            locals_batch.append(matrices)
            loc_inverses.append(
                _invert_local_batch(rotation, scale, translation)
            )

        clip_globals: list[np.ndarray] = [None] * clip.node_count  # type: ignore[list-item]
        clip_globals_inv: list[np.ndarray] = [None] * clip.node_count  # type: ignore[list-item]
        for node_index in clip_order:
            parent = clip_parents[node_index]
            local = locals_batch[node_index]
            local_inv = loc_inverses[node_index]
            if parent is None:
                clip_globals[node_index] = local
                clip_globals_inv[node_index] = local_inv
            else:
                clip_globals[node_index] = clip_globals[parent] @ local
                clip_globals_inv[node_index] = (
                    local_inv @ clip_globals_inv[parent]
                )

        deformation_inverses: list[np.ndarray | None] = [None] * len(bone_names)
        for bone_index in bone_order:
            parent = parent_indices[bone_index]
            parent_inv = (
                identity
                if parent is None
                else deformation_inverses[parent]
            )
            node_index = active_bones.get(bone_index)
            rest_inverse = rest_globals_inv[bone_index]
            if node_index is None or rest_inverse is None:
                deformation_inverses[bone_index] = parent_inv
                continue

            deformation = (
                world
                @ clip_globals[node_index]
                @ rest_inverse
                @ world_inv
            )
            deformation_inv = (
                world
                @ rest_globals[bone_index]
                @ clip_globals_inv[node_index]
                @ world_inv
            )
            deformation_inverses[bone_index] = deformation_inv

            basis = (
                armature_rest_inv[bone_index]
                @ parent_inv
                @ deformation
                @ armature_rest[bone_index]
            )
            location, quaternion, scale = _decompose_bases(basis)
            locations, quaternions, scales = collected[bone_index]
            locations.append(location.astype(np.float32))
            quaternions.append(quaternion.astype(np.float32))
            scales.append(scale.astype(np.float32))

    for bone_index, (locations, quaternions, scales) in collected.items():
        if not locations:
            continue
        location = np.concatenate(locations, axis=0)
        quaternion = np.concatenate(quaternions, axis=0)
        scale = np.concatenate(scales, axis=0)
        _write_bone_channels(
            bpy,
            channelbag,
            bone_names[bone_index],
            frames,
            location,
            quaternion,
            scale,
        )

    action.use_fake_user = True
    last_frame = int(frames[-1]) if len(frames) else 0
    end_frame = max(last_frame, clip.timeline_ticks - 1)
    if hasattr(action, "use_frame_range"):
        action.use_frame_range = True
        action.frame_start = 0
        action.frame_end = float(max(end_frame, 0))
    return action, slot


# -- conversion -----------------------------------------------------------


def _preview_model(
    clip: XAMClip, channels: Sequence[dict[str, np.ndarray | None]]
) -> tuple[XMDModel, list[np.ndarray]]:
    """Build a stand-in skeleton whose rest pose is the clip's first sample."""
    locals_col: list[np.ndarray] = []
    for node_index in range(clip.node_count):
        node = channels[node_index]
        if node["rotation"] is not None:
            rotation = _quaternion_matrices(
                node["rotation"][0], conjugate=True
            )
        else:
            rotation = np.eye(3)
        scale = (
            np.asarray(node["scale"][0], dtype=np.float64)
            if node["scale"] is not None
            else np.ones(3)
        )
        # A zero scale in the clip's first sample would make the preview rest
        # matrix singular; keep the bone usable and let the action animate it.
        scale = np.where(np.abs(scale) > 1e-9, scale, 1.0)
        translation = (
            np.asarray(node["translation"][0], dtype=np.float64)
            if node["translation"] is not None
            else np.zeros(3)
        )
        matrix = np.eye(4)
        matrix[:3, :3] = rotation * scale[None, :]
        matrix[:3, 3] = translation
        locals_col.append(matrix)

    identity = tuple(float(v) for v in np.eye(4).ravel())
    bones = [
        XMDBone(
            node.name,
            node.parent,
            _stored_bone_matrix(locals_col[index]),
            identity,
        )
        for index, node in enumerate(clip.nodes)
    ]
    model = XMDModel(
        size=0,
        total_index_count=0,
        total_element_count=0,
        element_stride=20,
        normal_skin_stride=12,
        vertex_layout="half20",
        material_names=[],
        bones=bones,
        shapes=[],
        bone_palettes=[],
    )
    return model, locals_col


def _model_rest_locals(model: XMDModel) -> list[np.ndarray]:
    result: list[np.ndarray] = []
    for bone in model.bones:
        matrix = np.asarray(bone.local_matrix, dtype=np.float64).reshape(4, 4).T
        matrix[:3, 3] *= XMD_UNIT_SCALE
        result.append(matrix)
    return result


def _global_rest(
    local: Sequence[np.ndarray], parents: Sequence[int | None]
) -> list[np.ndarray]:
    order = _topological_order(parents)
    globals_: list[np.ndarray] = [np.eye(4)] * len(local)
    for index in order:
        parent = parents[index]
        globals_[index] = (
            local[index] if parent is None else globals_[parent] @ local[index]
        )
    return globals_


def _frame_armature(bpy, armature_object) -> None:
    if armature_object is None:
        _frame_viewports(bpy, (0.0, 0.0, 0.0), 1.0)
        return
    names = [bone.name for bone in armature_object.data.bones]
    if not names:
        _frame_viewports(bpy, (0.0, 0.0, 0.0), 1.0)
        return
    bpy.context.view_layer.update()
    points = []
    for name in names:
        pose_bone = armature_object.pose.bones.get(name)
        if pose_bone is None:
            continue
        points.append(np.asarray(pose_bone.head, dtype=np.float64))
        points.append(np.asarray(pose_bone.tail, dtype=np.float64))
    if not points:
        _frame_viewports(bpy, (0.0, 0.0, 0.0), 1.0)
        return
    array = np.asarray(points)
    low = array.min(axis=0)
    high = array.max(axis=0)
    center = (low + high) / 2.0
    radius = max(float(np.linalg.norm(high - low)) / 2.0, 0.05)
    _frame_viewports(bpy, center, radius)


def convert_xam_to_blend(
    source: XAMClip | str | os.PathLike[str] | bytes,
    destination: str | os.PathLike[str],
    *,
    model: XMDModel | str | os.PathLike[str] | None = None,
    action_name: str | None = None,
) -> Path:
    """Convert an XAM animation clip to a ``.blend`` file.

    The file holds a linkable Action (named after the source by default) and
    an armature built from the model skeleton, or from the clip's first sample
    when no model is supplied.  The action is baked relative to that
    skeleton's rest pose, so it can be reused on any armature with matching
    bone names and rest pose.
    """
    if isinstance(source, XAMClip):
        clip = source
    elif isinstance(source, (bytes, bytearray)):
        clip = XAMClip.from_bytes(bytes(source))
    else:
        clip = XAMClip.from_file(source)

    if model is None:
        model_obj = None
    elif isinstance(model, XMDModel):
        model_obj = model
    else:
        model_obj = XMDModel.from_file(model)

    target = Path(destination)
    bpy = _load_bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    blender_file = _BlenderFile(bpy, target)

    lengths, frames = _sample_layout(clip)
    channels = _clip_channels(clip, lengths, len(frames))

    if model_obj is None:
        rest_model, rest_locals = _preview_model(clip, channels)
    else:
        rest_model = model_obj
        rest_locals = _model_rest_locals(rest_model)

    bone_names = _unique_names(
        [bone.name for bone in rest_model.bones], "bone"
    )
    armature_object = blender_file.armature(rest_model, bone_names)

    parents = [bone.parent for bone in rest_model.bones]
    rest_globals = _global_rest(rest_locals, parents)
    rest_valid = [_invertible(matrix) for matrix in rest_globals]
    rest_globals_inv: list[np.ndarray | None] = [
        np.linalg.inv(matrix) if valid else None
        for matrix, valid in zip(rest_globals, rest_valid)
    ]

    armature_rest: list[np.ndarray] = []
    if armature_object is not None:
        for name in bone_names:
            armature_rest.append(
                np.asarray(
                    armature_object.data.bones[name].matrix_local,
                    dtype=np.float64,
                )
            )
    else:
        armature_rest = [np.eye(4) for _ in bone_names]
    for index, matrix in enumerate(armature_rest):
        if not _invertible(matrix):
            rest_valid[index] = False
            rest_globals_inv[index] = None

    # Map clip nodes to rest-skeleton bones by name.
    name_to_bone: dict[str, int] = {}
    for bone_index, bone in enumerate(rest_model.bones):
        name_to_bone.setdefault(bone.name, bone_index)
    node_to_bone: dict[int, int] = {}
    used_bones: set[int] = set()
    if model_obj is None:
        node_to_bone = {
            index: index for index in range(len(clip.nodes))
        }
    else:
        for node_index, node in enumerate(clip.nodes):
            bone_index = name_to_bone.get(node.name)
            if bone_index is None or bone_index in used_bones:
                continue
            used_bones.add(bone_index)
            node_to_bone[node_index] = bone_index
        if clip.nodes and not node_to_bone:
            _warn(
                f"{target}: animation matches no bones in the model skeleton"
            )

    name = action_name or (
        Path(source).stem if not isinstance(source, XAMClip) else "animation"
    )
    action, slot = _bake_action(
        bpy,
        clip,
        name,
        bone_names,
        parents,
        rest_locals,
        rest_globals,
        rest_globals_inv,
        rest_valid,
        armature_rest,
        node_to_bone,
        frames,
        channels,
    )

    if armature_object is not None:
        armature_object.animation_data_create()
        armature_object.animation_data.action = action
        if slot is not None and hasattr(armature_object.animation_data, "action_slot"):
            armature_object.animation_data.action_slot = slot
        armature_object.hide_set(False)

    scene = bpy.context.scene
    scene.render.fps = XAM_FPS
    scene.render.fps_base = 1.0
    scene.frame_start = 0
    scene.frame_end = max(int(action.frame_end) if hasattr(action, "frame_end") else 0, 0)
    scene.frame_set(0)
    _frame_armature(bpy, armature_object)

    _save_blend(bpy, target)
    return target
