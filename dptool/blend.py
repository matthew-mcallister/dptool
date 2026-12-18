"""Blender ``.blend`` export for Deadly Premonition models.

Geometry, materials and armature are written through ``bpy`` directly.  The
``bpy`` module is imported lazily so that conversion workers each start with a
clean Blender state.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .gltf import MaterialSpec
from .xmd import MeshData, XMDModel, XMD_UNIT_SCALE

__all__ = [
    "convert_xmd_to_blend",
]

_MIN_BONE_LENGTH = 0.004

# XMD/glTF models are Y-up; Blender's world is Z-up.
_Y_UP_TO_Z_UP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def _load_bpy():
    import sys

    try:
        import bpy

        return bpy
    except ModuleNotFoundError as exc:
        if exc.name != "_bpy":
            raise
    # A spawned worker of a process that already imported bpy inherits bpy's
    # script directories ahead of the package, shadowing the extension module
    # that bootstraps Blender.
    sys.path[:] = [
        entry
        for entry in sys.path
        if not (Path(entry) / "bpy" / "__init__.py").is_file()
    ]
    import bpy

    return bpy


def _bone_matrix(values: Sequence[float]) -> np.ndarray:
    """Return a stored row-vector matrix in Blender's column-vector form."""
    matrix = np.asarray(values, dtype=np.float64).reshape(4, 4).T
    matrix[:3, 3] *= XMD_UNIT_SCALE
    return matrix


def _unique_names(names: Sequence[str], fallback: str) -> list[str]:
    used: set[str] = set()
    result: list[str] = []
    for index, raw in enumerate(names):
        base = raw or f"{fallback}_{index}"
        name = base
        suffix = 1
        while name in used:
            name = f"{base}.{suffix:03d}"
            suffix += 1
        used.add(name)
        result.append(name)
    return result


def _global_bone_matrices(model: XMDModel) -> list[np.ndarray]:
    local = [_bone_matrix(bone.local_matrix) for bone in model.bones]
    resolved: list[np.ndarray | None] = [None] * len(model.bones)

    def resolve(index: int, seen: set[int]) -> np.ndarray:
        current = resolved[index]
        if current is not None:
            return current
        if index in seen:
            raise ValueError(f"cyclic bone hierarchy at bone {index}")
        seen.add(index)
        parent = model.bones[index].parent
        matrix = local[index]
        if parent is not None:
            matrix = resolve(parent, seen) @ matrix
        resolved[index] = matrix
        return matrix

    world = np.eye(4)
    world[:3, :3] = _Y_UP_TO_Z_UP
    return [world @ resolve(index, set()) for index in range(len(model.bones))]


def _bone_lengths(model: XMDModel) -> list[float]:
    """Pick display lengths mirroring Blender's glTF armature heuristic."""
    count = len(model.bones)
    local_translation = [
        float(np.linalg.norm(_bone_matrix(bone.local_matrix)[:3, 3]))
        for bone in model.bones
    ]
    children: list[list[int]] = [[] for _ in range(count)]
    for index, bone in enumerate(model.bones):
        if bone.parent is not None:
            children[bone.parent].append(index)

    lengths: list[float | None] = [None] * count

    def resolve(index: int) -> float:
        current = lengths[index]
        if current is not None:
            return current
        child_distances = [
            local_translation[child]
            for child in children[index]
            if local_translation[child] > _MIN_BONE_LENGTH
        ]
        parent = model.bones[index].parent
        if child_distances:
            length = min(child_distances)
        elif parent is not None:
            length = resolve(parent)
        elif local_translation[index] > _MIN_BONE_LENGTH:
            length = local_translation[index]
        else:
            length = 1.0
        lengths[index] = length
        return length

    return [resolve(index) for index in range(count)]


def _bone_segments(
    model: XMDModel,
    matrices: Sequence[np.ndarray],
    lengths: Sequence[float],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return each bone's head and tail in world space.

    A bone points at its child's head, or the average of its children's heads
    when it has several.  Leaf bones continue in their parent's direction, and
    root leaves keep the glTF-style display direction.
    """
    count = len(model.bones)
    children: list[list[int]] = [[] for _ in range(count)]
    for index, bone in enumerate(model.bones):
        if bone.parent is not None:
            children[bone.parent].append(index)

    segments: list[tuple[np.ndarray, np.ndarray] | None] = [None] * count

    def resolve(index: int, seen: set[int]) -> tuple[np.ndarray, np.ndarray]:
        segment = segments[index]
        if segment is not None:
            return segment
        if index in seen:
            raise ValueError(f"cyclic bone hierarchy at bone {index}")
        seen.add(index)

        matrix = matrices[index]
        head = matrix[:3, 3]
        offsets = [
            matrices[child][:3, 3] - head for child in children[index]
        ]
        offsets = [
            offset
            for offset in offsets
            if float(np.linalg.norm(offset)) > _MIN_BONE_LENGTH
        ]
        if offsets:
            tail = head + np.mean(offsets, axis=0)
        else:
            direction = matrix[:3, 1]
            parent = model.bones[index].parent
            if parent is not None:
                parent_head, parent_tail = resolve(parent, seen)
                parent_direction = parent_tail - parent_head
                parent_length = float(np.linalg.norm(parent_direction))
                if parent_length > _MIN_BONE_LENGTH:
                    direction = parent_direction / parent_length
            tail = head + direction * lengths[index]

        segment = (head, tail)
        segments[index] = segment
        return segment

    return [resolve(index, set()) for index in range(count)]


def _material_specs(
    model: XMDModel,
    textures: Mapping[str, str] | None,
    materials: Sequence[MaterialSpec] | None,
) -> list[MaterialSpec]:
    if materials is not None:
        return [
            MaterialSpec(
                name=spec.name or f"material_{index}",
                base_color=spec.base_color,
                normal=spec.normal,
                specular=spec.specular,
                emissive=spec.emissive,
            )
            for index, spec in enumerate(materials)
        ]

    lookup = {
        str(key).upper(): os.fspath(value)
        for key, value in (textures or {}).items()
    }
    specs: list[MaterialSpec] = []
    for index, raw_name in enumerate(model.material_names):
        name = raw_name or f"material_{index}"
        specs.append(
            MaterialSpec(
                name=name,
                base_color=lookup.get(name.upper()),
                normal=lookup.get((name + "_N").upper()),
                specular=lookup.get((name + "_S").upper()),
                emissive=lookup.get((name + "_E").upper()),
            )
        )
    return specs


class _BlenderFile:
    def __init__(self, bpy, destination: Path) -> None:
        self.bpy = bpy
        self.base_dir = destination.parent
        self.images: dict[Path, object] = {}
        self.lod_collections: dict[int, object] = {}

    # -- images ----------------------------------------------------------

    def _image(self, uri: str):
        path = Path(uri)
        if not path.is_absolute():
            path = self.base_dir / path
        path = path.resolve()
        image = self.images.get(path)
        if image is not None:
            return image
        bpy = self.bpy
        if path.is_file():
            image = bpy.data.images.load(str(path), check_existing=True)
        else:
            # Texture jobs may still be running; reference the file and let
            # Blender load it when the blend is opened.
            image = bpy.data.images.new(path.name, 4, 4, alpha=True)
            image.source = "FILE"
            image.filepath = str(path)
        image.name = path.stem
        self.images[path] = image
        return image

    def _image_node(
        self,
        material,
        uri: str,
        label: str,
        location: tuple[float, float],
        *,
        data: bool = False,
    ):
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.label = label
        node.location = location
        image = self._image(uri)
        node.image = image
        if data and image is not None:
            image.colorspace_settings.is_data = True
        return node

    # -- materials -------------------------------------------------------

    def material(self, spec: MaterialSpec):
        bpy = self.bpy
        material = bpy.data.materials.new(spec.name)
        material.use_backface_culling = True
        if hasattr(material, "surface_render_method"):
            material.surface_render_method = "DITHERED"
        else:
            material.blend_method = "HASHED"

        tree = material.node_tree
        nodes = tree.nodes
        links = tree.links
        bsdf = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
        bsdf.location = (0, 0)
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.8

        if spec.base_color:
            texture = self._image_node(
                material, spec.base_color, "Base Color", (-520, 300)
            )
            links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
            links.new(texture.outputs["Alpha"], bsdf.inputs["Alpha"])

        if spec.normal:
            texture = self._image_node(
                material, spec.normal, "Normal", (-820, 0), data=True
            )
            normal_map = nodes.new("ShaderNodeNormalMap")
            normal_map.location = (-360, 0)
            normal_map.inputs["Strength"].default_value = 1.0
            links.new(texture.outputs["Color"], normal_map.inputs["Color"])
            links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

        if spec.specular:
            texture = self._image_node(
                material, spec.specular, "Specular", (-520, -300)
            )
            links.new(texture.outputs["Color"], bsdf.inputs["Specular Tint"])

        if spec.emissive:
            texture = self._image_node(
                material, spec.emissive, "Emissive", (-520, -600)
            )
            bsdf.inputs["Emission Strength"].default_value = 0.0
            links.new(texture.outputs["Color"], bsdf.inputs["Emission Color"])

        return material

    # -- scene objects ---------------------------------------------------

    def collection(self, lod: int):
        collection = self.lod_collections.get(lod)
        if collection is None:
            collection = self.bpy.data.collections.new(f"LOD{lod}")
            self.bpy.context.scene.collection.children.link(collection)
            self.lod_collections[lod] = collection
        return collection

    def armature(self, model: XMDModel, bone_names: Sequence[str]):
        if not model.bones:
            return None
        bpy = self.bpy
        armature = bpy.data.armatures.new("skeleton")
        armature_object = bpy.data.objects.new("skeleton", armature)
        armature_object.display_type = "WIRE"
        armature_object.show_in_front = True
        bpy.context.scene.collection.objects.link(armature_object)

        from mathutils import Vector

        matrices = _global_bone_matrices(model)
        lengths = _bone_lengths(model)
        segments = _bone_segments(model, matrices, lengths)

        bpy.context.view_layer.objects.active = armature_object
        bpy.ops.object.mode_set(mode="EDIT")
        for index, bone in enumerate(model.bones):
            edit_bone = armature.edit_bones.new(bone_names[index])
            edit_bone.use_connect = False
            matrix = matrices[index]
            head, tail = segments[index]
            edit_bone.head = Vector(head)
            edit_bone.tail = Vector(tail)
            edit_bone.align_roll(Vector(matrix[:3, 2]))
        for index, bone in enumerate(model.bones):
            if bone.parent is None:
                continue
            edit_bone = armature.edit_bones[bone_names[index]]
            edit_bone.parent = armature.edit_bones[bone_names[bone.parent]]
        bpy.ops.object.mode_set(mode="OBJECT")
        return armature_object

    def mesh_object(
        self,
        name: str,
        mesh_data: MeshData,
        material,
        lod: int,
        *,
        armature_object=None,
        bone_names: Sequence[str] = (),
    ):
        bpy = self.bpy
        mesh = _build_mesh(bpy, name, mesh_data, material)
        obj = bpy.data.objects.new(name, mesh)
        self.collection(lod).objects.link(obj)

        if (
            armature_object is not None
            and mesh_data.joints is not None
            and mesh_data.weights is not None
            and bone_names
        ):
            _assign_weights(obj, bone_names, mesh_data)
            modifier = obj.modifiers.new(name="Armature", type="ARMATURE")
            modifier.object = armature_object
        return obj


def _build_mesh(bpy, name: str, mesh_data: MeshData, material):
    mesh = bpy.data.meshes.new(name)
    positions = np.ascontiguousarray(mesh_data.positions, dtype=np.float64)
    positions = np.ascontiguousarray(
        (positions @ _Y_UP_TO_Z_UP.T) * XMD_UNIT_SCALE, dtype=np.float32
    )
    triangles = np.ascontiguousarray(mesh_data.indices, dtype=np.int32).reshape(
        -1, 3
    )
    vertex_count = int(positions.shape[0])
    triangle_count = int(triangles.shape[0])
    corners = triangles.ravel()

    mesh.vertices.add(vertex_count)
    mesh.vertices.foreach_set("co", positions.ravel())
    mesh.loops.add(triangle_count * 3)
    mesh.loops.foreach_set("vertex_index", corners)
    mesh.polygons.add(triangle_count)
    mesh.polygons.foreach_set(
        "loop_start", np.arange(0, triangle_count * 3, 3, dtype=np.int32)
    )
    mesh.polygons.foreach_set(
        "loop_total", np.full(triangle_count, 3, dtype=np.int32)
    )
    mesh.update(calc_edges=True)

    if mesh_data.uvs is not None:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        loop_uvs = np.ascontiguousarray(mesh_data.uvs, dtype=np.float32)[
            corners
        ].copy()
        loop_uvs[:, 1] = 1.0 - loop_uvs[:, 1]
        uv_layer.data.foreach_set("uv", loop_uvs.ravel())

    if mesh_data.colors is not None:
        attribute = mesh.color_attributes.new(
            name="Color", type="BYTE_COLOR", domain="CORNER"
        )
        colors = np.ascontiguousarray(mesh_data.colors, dtype=np.float32) / 255.0
        attribute.data.foreach_set("color", colors[corners].ravel())
        if hasattr(mesh.color_attributes, "render_color_index"):
            mesh.color_attributes.render_color_index = 0

    mesh.update()
    normals = mesh_data.normals
    if normals is not None and np.isfinite(normals).all():
        mesh.shade_smooth()
        rotated = np.ascontiguousarray(
            np.asarray(normals, dtype=np.float64) @ _Y_UP_TO_Z_UP.T,
            dtype=np.float32,
        )
        mesh.normals_split_custom_set_from_vertices(rotated)
    else:
        mesh.shade_flat()
    mesh.update()

    if material is not None:
        mesh.materials.append(material)
    return mesh


def _assign_weights(obj, bone_names: Sequence[str], mesh_data: MeshData) -> None:
    joints = np.asarray(mesh_data.joints)
    weights = np.asarray(mesh_data.weights, dtype=np.float32)
    groups: dict[int, object] = {}
    joint_rows = joints.tolist()
    weight_rows = weights.tolist()
    for vertex_index, (joint_row, weight_row) in enumerate(
        zip(joint_rows, weight_rows)
    ):
        for joint, weight in zip(joint_row, weight_row):
            if weight <= 0.0 or not 0 <= joint < len(bone_names):
                continue
            group = groups.get(joint)
            if group is None:
                group = obj.vertex_groups.new(name=bone_names[joint])
                groups[joint] = group
            group.add((vertex_index,), weight, "REPLACE")


def _frame_viewports(bpy, center: Sequence[float], radius: float) -> None:
    """Open the blend with 3D viewports framed on the model."""
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            if space.type != "VIEW_3D":
                continue
            shading = space.shading
            shading.type = "MATERIAL"
            shading.use_scene_lights = False
            shading.use_scene_world = False
            region = space.region_3d
            if region is None:
                continue
            width = max(area.width, 1)
            height = max(area.height, 1)
            aspect = min(width, height) / max(width, height)
            # Assume Blender's default 36 mm sensor width.
            tan_half_fov = (36.0 / (2.0 * max(space.lens, 1e-3))) * aspect
            distance = radius / max(tan_half_fov, 1e-6) * 1.1
            region.view_perspective = "PERSP"
            region.view_location = center
            region.view_distance = distance
            space.clip_end = max(space.clip_end, distance + radius * 2.0)


def _save_blend(bpy, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    with contextlib.redirect_stdout(io.StringIO()):
        result = bpy.ops.wm.save_as_mainfile(
            filepath=str(target.resolve()), relative_remap=True
        )
    if "FINISHED" not in result:
        raise RuntimeError(f"failed to save blend file: {target}")


def _warn_missing_resources(
    specs: Sequence[MaterialSpec], base_dir: Path
) -> None:
    for spec in specs:
        for kind, uri in (
            ("base color", spec.base_color),
            ("normal", spec.normal),
            ("specular", spec.specular),
            ("emissive", spec.emissive),
        ):
            if not uri:
                continue
            path = Path(uri)
            if not path.is_absolute():
                path = base_dir / path
            if not path.is_file():
                print(
                    f"dptool: warning: material {spec.name!r}: {kind} "
                    f"resource does not exist: {uri}",
                    file=sys.stderr,
                )


def convert_xmd_to_blend(
    source: XMDModel | str | os.PathLike[str] | bytes,
    destination: str | os.PathLike[str],
    *,
    textures: Mapping[str, str] | None = None,
    materials: Sequence[MaterialSpec] | None = None,
    material_map: Mapping[int, int] | None = None,
    check_resources: bool = True,
) -> Path:
    """Convert an XMD model to a ``.blend`` file.

    ``textures`` maps texture names (resource stems such as ``CPL0111``,
    ``CPL0111_N``, ``CPL0111_S``) to image paths, and ``materials`` /
    ``material_map`` allow the caller to supply an explicit material list and
    shape material-ID mapping.  Meshes are grouped into ``LODn`` collections
    and skinned meshes use an armature modifier bound to the model skeleton.
    Geometry and bones are scaled to metres.  The saved file opens framed on
    LOD 0 in material preview, with the skeleton and higher LODs hidden.  Image
    paths are stored relative to the saved blend file.
    """
    if isinstance(source, XMDModel):
        model = source
    elif isinstance(source, (bytes, bytearray)):
        model = XMDModel.from_bytes(bytes(source))
    else:
        model = XMDModel.from_file(source)

    target = Path(destination)
    bpy = _load_bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    file = _BlenderFile(bpy, target)
    specs = _material_specs(model, textures, materials)
    if check_resources:
        _warn_missing_resources(specs, target.parent)
    blend_materials = [file.material(spec) for spec in specs]

    for lod in sorted({shape.lod for shape in model.shapes}):
        file.collection(lod)

    bone_names = _unique_names([bone.name for bone in model.bones], "bone")
    armature_object = file.armature(model, bone_names)

    lod0_low = lod0_high = None
    any_low = any_high = None
    created = 0
    for shape in model.shapes:
        mesh_data = model.mesh_data(shape)
        if mesh_data.triangle_count == 0 or mesh_data.vertex_count == 0:
            continue
        positions = (
            np.asarray(mesh_data.positions, dtype=np.float64)
            @ _Y_UP_TO_Z_UP.T
            * XMD_UNIT_SCALE
        )
        low = positions.min(axis=0)
        high = positions.max(axis=0)
        if any_low is None:
            any_low, any_high = low, high
        else:
            any_low = np.minimum(any_low, low)
            any_high = np.maximum(any_high, high)
        if shape.lod == 0:
            if lod0_low is None:
                lod0_low, lod0_high = low, high
            else:
                lod0_low = np.minimum(lod0_low, low)
                lod0_high = np.maximum(lod0_high, high)
        if material_map is not None:
            material_index = (
                material_map.get(shape.material_index)
                if shape.material_index is not None
                else None
            )
        else:
            material_index = model.material_index_for_id(shape.material_index)
        if material_index is not None and not 0 <= material_index < len(
            blend_materials
        ):
            material_index = None
        material = (
            blend_materials[material_index] if material_index is not None else None
        )
        name = shape.name or f"shape_{created}"
        file.mesh_object(
            name,
            mesh_data,
            material,
            shape.lod,
            armature_object=armature_object,
            bone_names=bone_names,
        )
        created += 1

    for lod, collection in file.lod_collections.items():
        collection.hide_viewport = lod != 0
    if armature_object is not None:
        armature_object.hide_set(True)

    if lod0_low is not None:
        low, high = lod0_low, lod0_high
    elif any_low is not None:
        low, high = any_low, any_high
    else:
        low = high = np.zeros(3)
    center = (low + high) / 2.0
    radius = max(float(np.linalg.norm(high - low)) / 2.0, 0.01)
    _frame_viewports(bpy, center, radius)

    _save_blend(bpy, target)
    return target
