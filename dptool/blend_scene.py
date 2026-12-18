"""Blender ``.blend`` export for Deadly Premonition scene files.

A scene links the converted model and animation ``.blend`` files for each
entity it references rather than copying their data.  Each entity gets its own
collection with local mesh and armature objects whose heavy data blocks stay
linked, and an animation Action linked from the entity's animation blend.
"""

from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .blend import (
    _frame_viewports,
    _load_bpy,
    _save_blend,
    _unique_names,
)
from .blend_anim import XAM_FPS

__all__ = [
    "SceneBlendEntity",
    "convert_scene_to_blend",
]


@dataclass(frozen=True)
class SceneBlendEntity:
    """One scene entity and the converted assets it should use."""

    label: str
    model: str | os.PathLike[str] | None = None
    animation: str | os.PathLike[str] | None = None
    action: str | None = None


@dataclass
class _ModelParts:
    armature_data: object | None
    #: ``(mesh_data, vertex_group_names)`` pairs for the lowest LOD.
    meshes: list[tuple[object, list[str]]]
    #: Linked objects and collections kept alive until local objects exist.
    temp_objects: list[object]
    temp_collections: list[object]


def _warn(message: str) -> None:
    print(f"dptool: warning: {message}", file=sys.stderr)


def _entity_collection_names(labels: Sequence[str]) -> list[str]:
    cleaned: list[str] = []
    for index, label in enumerate(labels):
        name = re.sub(r"\s+", " ", (label or "").strip())
        name = name.replace("/", "_").replace("\\", "_")
        cleaned.append(name or f"entity_{index:03d}")
    return _unique_names(cleaned, "entity")


def _matches_library(bpy, datablock, target: Path) -> bool:
    library = getattr(datablock, "library", None)
    if library is None:
        return False
    try:
        library_path = Path(bpy.path.abspath(library.filepath)).resolve()
    except (OSError, RuntimeError):
        return False
    return library_path == target


def _load_model_parts(bpy, path: Path) -> _ModelParts:
    resolved = Path(path).resolve()
    with bpy.data.libraries.load(str(resolved), link=True) as (src, dst):
        dst.objects = list(src.objects)
        dst.collections = list(src.collections)

    new_objects = [
        obj for obj in bpy.data.objects if _matches_library(bpy, obj, resolved)
    ]
    new_collections = [
        collection
        for collection in bpy.data.collections
        if _matches_library(bpy, collection, resolved)
    ]

    armature_data = None
    for obj in new_objects:
        if obj.type == "ARMATURE":
            armature_data = obj.data
            break

    lod_collections: list[tuple[int, object]] = []
    for collection in new_collections:
        match = re.match(r"LOD(\d+)", collection.name)
        if match:
            lod_collections.append((int(match.group(1)), collection))
    if lod_collections:
        lod_collections.sort(key=lambda item: item[0])
        source_objects = [
            obj for obj in lod_collections[0][1].objects if obj.type == "MESH"
        ]
    else:
        source_objects = [obj for obj in new_objects if obj.type == "MESH"]

    meshes = [
        (obj.data, [group.name for group in obj.vertex_groups])
        for obj in source_objects
    ]

    return _ModelParts(
        armature_data=armature_data,
        meshes=meshes,
        temp_objects=new_objects,
        temp_collections=new_collections,
    )


def _discard_model_temps(bpy, parts: _ModelParts) -> None:
    for obj in parts.temp_objects:
        try:
            bpy.data.objects.remove(obj)
        except (RuntimeError, ReferenceError):
            pass
    for collection in parts.temp_collections:
        try:
            bpy.data.collections.remove(collection)
        except (RuntimeError, ReferenceError):
            pass
    parts.temp_objects.clear()
    parts.temp_collections.clear()


def _new_object(bpy, name: str, data):
    candidate = name or "object"
    suffix = 1
    while candidate in bpy.data.objects:
        candidate = f"{name}.{suffix:03d}"
        suffix += 1
    return bpy.data.objects.new(candidate, data)


def _instantiate_model(bpy, collection, parts: _ModelParts):
    armature_object = None
    if parts.armature_data is not None:
        armature_object = _new_object(bpy, "skeleton", parts.armature_data)
        collection.objects.link(armature_object)
        armature_object.display_type = "WIRE"
        armature_object.show_in_front = True
        try:
            armature_object.hide_set(True)
        except RuntimeError:
            pass

    for mesh_data, group_names in parts.meshes:
        obj = _new_object(bpy, mesh_data.name, mesh_data)
        for group_name in group_names:
            obj.vertex_groups.new(name=group_name)
        if armature_object is not None:
            modifier = obj.modifiers.new(name="Armature", type="ARMATURE")
            modifier.object = armature_object
        collection.objects.link(obj)

    return armature_object


def _link_action(
    bpy, path: Path, action_name: str | None, cache: dict[tuple[str, str | None], object]
):
    key = (str(path), action_name)
    if key in cache:
        return cache[key]

    resolved = Path(path).resolve()
    with bpy.data.libraries.load(str(resolved), link=True) as (src, dst):
        available = list(src.actions)
        chosen: list[str] = []
        if available:
            if action_name and action_name in available:
                chosen = [action_name]
            elif action_name:
                lowered = action_name.lower()
                match = next(
                    (name for name in available if name.lower() == lowered),
                    None,
                )
                chosen = [match or available[0]]
            else:
                chosen = [available[0]]
        dst.actions = chosen

    action = None
    loaded = [
        candidate
        for candidate in bpy.data.actions
        if _matches_library(bpy, candidate, resolved)
    ]
    if loaded:
        if chosen:
            action = next(
                (
                    candidate
                    for candidate in loaded
                    if candidate.name == chosen[0]
                ),
                None,
            )
        if action is None:
            action = loaded[0]
    cache[key] = action
    return action


def _assign_action(bpy, armature_object, action) -> None:
    armature_object.animation_data_create()
    animation_data = armature_object.animation_data
    animation_data.action = action
    if hasattr(animation_data, "action_slot"):
        slots = getattr(action, "slots", None)
        if slots:
            try:
                animation_data.action_slot = slots[0]
            except (AttributeError, TypeError):
                pass


def _scene_bounds(bpy, collections) -> tuple[Sequence[float], float]:
    try:
        from mathutils import Vector

        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        low = None
        high = None
        for collection in collections:
            for obj in collection.objects:
                if obj.type != "MESH":
                    continue
                try:
                    evaluated = obj.evaluated_get(depsgraph)
                    corners = [
                        np.asarray(
                            evaluated.matrix_world @ Vector(corner),
                            dtype=np.float64,
                        )
                        for corner in evaluated.bound_box
                    ]
                except (RuntimeError, ReferenceError):
                    continue
                if not corners:
                    continue
                array = np.asarray(corners)
                corner_low = array.min(axis=0)
                corner_high = array.max(axis=0)
                if low is None:
                    low, high = corner_low, corner_high
                else:
                    low = np.minimum(low, corner_low)
                    high = np.maximum(high, corner_high)
        if low is None:
            return (0.0, 0.0, 0.0), 10.0
        center = (low + high) / 2.0
        radius = max(float(np.linalg.norm(high - low)) / 2.0, 0.05)
        return center, radius
    except Exception:
        return (0.0, 0.0, 0.0), 10.0


def convert_scene_to_blend(
    entities: Sequence[SceneBlendEntity],
    destination: str | os.PathLike[str],
    *,
    fps: int = XAM_FPS,
) -> Path:
    """Convert resolved scene entities to a ``.blend`` file.

    Each entity with a model gets its own collection holding local mesh and
    armature objects whose data blocks link to the model blend.  When an
    animation blend is supplied, its action is linked into the scene and
    assigned to the entity armature.  Models, meshes, materials and actions
    stay linked rather than copied.
    """
    target = Path(destination)
    bpy = _load_bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = 0

    names = _entity_collection_names([entity.label for entity in entities])
    model_cache: dict[Path, _ModelParts] = {}
    action_cache: dict[tuple[str, str | None], object] = {}
    collections = []
    end_frame = 0

    for index, entity in enumerate(entities):
        model_path = Path(entity.model) if entity.model else None
        animation_path = Path(entity.animation) if entity.animation else None
        label = names[index]

        if model_path is None:
            if animation_path is not None:
                _warn(
                    f"{target}: entity {label!r} has an animation but no "
                    f"model; skipping"
                )
            continue
        if not model_path.is_file():
            _warn(
                f"{target}: entity {label!r}: model blend does not exist: "
                f"{model_path}"
            )
            continue

        collection = bpy.data.collections.new(label)
        scene.collection.children.link(collection)
        collections.append(collection)


        resolved_model = model_path.resolve()
        parts = model_cache.get(resolved_model)
        if parts is None:
            parts = _load_model_parts(bpy, resolved_model)
            model_cache[resolved_model] = parts

        armature_object = _instantiate_model(bpy, collection, parts)
        if animation_path is None:
            continue
        if not animation_path.is_file():
            _warn(
                f"{target}: entity {label!r}: animation blend does not "
                f"exist: {animation_path}"
            )
            continue
        if armature_object is None:
            _warn(
                f"{target}: entity {label!r}: model has no armature; cannot "
                f"apply animation {animation_path.name}"
            )
            continue

        action = _link_action(
            bpy, animation_path.resolve(), entity.action, action_cache
        )
        if action is None:
            _warn(
                f"{target}: entity {label!r}: no action in animation blend "
                f"{animation_path}"
            )
            continue
        _assign_action(bpy, armature_object, action)
        try:
            end_frame = max(end_frame, math.ceil(action.frame_range[1]))
        except (AttributeError, TypeError, ValueError):
            pass

    for parts in model_cache.values():
        if parts.temp_objects or parts.temp_collections:
            _discard_model_temps(bpy, parts)

    scene.frame_end = max(1, int(end_frame))
    scene.frame_set(0)
    center, radius = _scene_bounds(bpy, collections)
    _frame_viewports(bpy, center, radius)

    _save_blend(bpy, target)
    return target
