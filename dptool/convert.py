"""Discover and schedule conversion of Deadly Premonition assets.

Models (``XMD``/``XZP1``) are exported as ``.gltf`` or ``.blend`` files,
texture packages (``XPC1``/``XPC2``) or loose DDS files become PNG images,
animation clips (``XAM2``) become ``.blend`` files, and scene files (``XPF``)
become ``.blend`` files linking the converted models and animations.
"""

from __future__ import annotations

import os
import re
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Sequence

from .blend import convert_xmd_to_blend
from .blend_anim import convert_xam_to_blend
from .blend_scene import SceneBlendEntity, convert_scene_to_blend
from .errors import ConversionError
from .gltf import MaterialSpec, convert_xmd_to_gltf
from .images import DDS_MAGIC, convert_dds_to_png, dds_to_png
from .scene import (
    AssociationFormatError,
    parse_scene_xpf,
)
from .xam import XAMClip, XAMFormatError
from .xmd import XMDModel
from .xpc import XPCArchive, XPCFormatError, XPCResource

__all__ = [
    "ConversionSettings",
    "ModelOutputFormat",
    "convert_paths",
    "convert_xpc_to_images",
]


class ModelOutputFormat(str, Enum):
    """File format models are converted to."""

    GLTF = "gltf"
    BLEND = "blend"


@dataclass(frozen=True)
class ConversionSettings:
    """Options controlling how converted assets are written."""

    output_format_model: ModelOutputFormat = ModelOutputFormat.GLTF

    def __post_init__(self) -> None:
        if not isinstance(self.output_format_model, ModelOutputFormat):
            object.__setattr__(
                self,
                "output_format_model",
                ModelOutputFormat(self.output_format_model),
            )

_XMD_MAGICS = (b"XMD2", b"XMD3", b"XZP1")
_XPC_MAGICS = (b"XPC1", b"XPC2")
_XAM_MAGICS = (b"XAM2",)


def _warn(message: str) -> None:
    print(f"dptool: warning: {message}", file=sys.stderr)


# -- XPC extraction -------------------------------------------------------


def _sanitise_component(value: str) -> str:
    value = re.sub(r"[\\/]", "_", value)
    value = value.replace("\0", "").strip()
    if value in {"", ".", ".."}:
        value = "resource"
    return value


_SLOT_SUFFIXES = {0: "", 1: "_N", 2: "_S", 3: "_E"}


def _resource_output_stem(archive: XPCArchive, resource: XPCResource) -> str:
    if archive.material_count and resource.material_index is not None:
        base = archive.material_names[resource.material_index]
        if not base:
            base = resource.stem or f"material_{resource.material_index}"
        base = _sanitise_component(base)
        if resource.slot is None:
            suffix = ""
        else:
            suffix = _SLOT_SUFFIXES.get(resource.slot, f"_{resource.slot}")
        return base + suffix
    return _sanitise_component(resource.stem or f"resource_{resource.index}")


def _convert_xpc_resource(
    source: Path, resource: XPCResource, target: Path
) -> Path:
    try:
        payload = XPCArchive.from_file(source).read(resource)
    except XPCFormatError as exc:
        raise ConversionError(f"{source}: {exc}") from exc
    target.write_bytes(dds_to_png(payload))
    return target


def _plan_xpc_resources(
    archive: XPCArchive,
    resources: Sequence[XPCResource],
    out_dir: Path,
    used_names: set[str],
    *,
    by_slot: dict[tuple[int, int], Path] | None = None,
    by_stem: dict[str, Path] | None = None,
) -> list[tuple[XPCResource, Path]]:
    jobs: list[tuple[XPCResource, Path]] = []
    for resource in resources:
        try:
            prefix = archive.read_prefix(resource, len(DDS_MAGIC))
        except XPCFormatError as exc:
            raise ConversionError(str(exc)) from exc
        if prefix != DDS_MAGIC:
            continue
        stem = _resource_output_stem(archive, resource)
        filename = f"{stem}.png"
        counter = 2
        while filename.lower() in used_names:
            filename = f"{stem}_{counter}.png"
            counter += 1
        used_names.add(filename.lower())

        target = out_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((resource, target))
        if (
            by_slot is not None
            and resource.material_index is not None
            and resource.slot is not None
        ):
            by_slot[(resource.material_index, resource.slot)] = target
        if by_stem is not None:
            by_stem.setdefault(resource.stem, target)
    return jobs


def _write_xpc_resources(
    archive: XPCArchive,
    resources: Sequence[XPCResource],
    out_dir: Path,
    used_names: set[str],
    *,
    by_slot: dict[tuple[int, int], Path] | None = None,
    by_stem: dict[str, Path] | None = None,
) -> list[Path]:
    written: list[Path] = []
    for resource, target in _plan_xpc_resources(
        archive,
        resources,
        out_dir,
        used_names,
        by_slot=by_slot,
        by_stem=by_stem,
    ):
        try:
            payload = archive.read(resource)
        except XPCFormatError as exc:
            raise ConversionError(str(exc)) from exc
        target.write_bytes(dds_to_png(payload))
        written.append(target)
    return written


def _convert_xpc_impl(
    archive: XPCArchive, out_dir: Path
) -> tuple[list[Path], dict[str, Path]]:
    stems: dict[str, Path] = {}
    written = _write_xpc_resources(
        archive, archive.resources, out_dir, set(), by_stem=stems
    )
    return written, stems


def convert_xpc_to_images(
    source: XPCArchive | str | os.PathLike[str] | bytes,
    out_dir: str | os.PathLike[str],
) -> list[Path]:
    """Convert every texture in an XPC package to PNG files in ``out_dir``."""
    if isinstance(source, XPCArchive):
        archive = source
    elif isinstance(source, (bytes, bytearray)):
        archive = XPCArchive.from_bytes(bytes(source))
    else:
        archive = XPCArchive.from_file(source)
    written, _stems = _convert_xpc_impl(archive, Path(out_dir))
    return written


# -- discovery and scheduling ---------------------------------------------


def _detect_kind(path: Path, data: bytes | None = None) -> str | None:
    if data is None:
        try:
            with open(path, "rb") as handle:
                data = handle.read(4)
        except OSError:
            return None
    magic = data[:4]
    if magic in _XMD_MAGICS:
        return "xmd"
    if magic in _XPC_MAGICS:
        return "xpc"
    if magic in _XAM_MAGICS and path.suffix.lower() == ".xam":
        return "xam"
    if magic == DDS_MAGIC:
        return "dds"
    if path.suffix.lower() == ".xpf":
        return "xpf"
    return None


@dataclass(frozen=True)
class _XPCMetadata:
    path: Path
    material_names: tuple[str, ...]
    name_set: frozenset[str]
    stem: str
    path_parts: tuple[str, ...]


@dataclass
class _XPCState:
    by_slot: dict[tuple[int, int], Path] = field(default_factory=dict)
    by_stem: dict[str, Path] = field(default_factory=dict)
    blocks: set[int] = field(default_factory=set)
    flat_done: bool = False
    written: list[Path] = field(default_factory=list)


def _common_suffix_len(left: Sequence[str], right: Sequence[str]) -> int:
    count = 0
    for a, b in zip(reversed(left), reversed(right)):
        if a != b:
            break
        count += 1
    return count


def _relative_uri(path: Path, base_dir: Path) -> str:
    return os.path.relpath(path, base_dir).replace(os.sep, "/")


def _mirrored_xpcs(source: Path) -> list[Path]:
    """Find texture packages mirroring a model under sibling archive roots."""
    directory = source.parent
    found: dict[Path, Path] = {}
    for ancestor in (directory, *directory.parents):
        if not ancestor.name.isdigit():
            continue
        try:
            relative = directory.relative_to(ancestor)
        except ValueError:
            continue
        try:
            entries = list(ancestor.parent.iterdir())
        except OSError:
            continue
        for sibling in entries:
            if (
                sibling == ancestor
                or not sibling.name.isdigit()
                or not sibling.is_dir()
            ):
                continue
            mirror = sibling / relative
            if not mirror.is_dir():
                continue
            try:
                candidates = list(mirror.iterdir())
            except OSError:
                continue
            for candidate in candidates:
                if candidate.is_file() and candidate.suffix.lower() == ".xpc":
                    found.setdefault(candidate.resolve(), candidate)
    return list(found.values())


def _reference_tail(stored: str) -> list[str]:
    """Return the lower-case path components below the asset root."""
    parts = [
        part for part in stored.replace("\\", "/").split("/") if part and part != "."
    ]
    if parts and re.fullmatch(r"[A-Za-z]:", parts[0]):
        parts = parts[1:]
    lowered = [part.lower() for part in parts]
    if "updata" in lowered:
        return lowered[lowered.index("updata") + 1 :]
    return lowered


def _path_suffix_score(candidate: Path, tail: Sequence[str]) -> int:
    parts = [part.lower() for part in candidate.parts]
    score = 0
    for expected, actual in zip(reversed(tail), reversed(parts)):
        if expected != actual:
            break
        score += 1
    return score


class _Converter:
    def __init__(
        self,
        output_root: Path,
        submit: Callable[..., None],
        xpc_paths: Sequence[Path] = (),
        settings: ConversionSettings | None = None,
    ) -> None:
        self.output_root = output_root
        self._submit = submit
        self.settings = settings or ConversionSettings()
        self.written: list[Path] = []
        self._seen: set[Path] = set()
        self._xpc_meta: dict[Path, _XPCMetadata] = {}
        self._material_name_index: dict[str, list[Path]] = {}
        self._xpc_state: dict[tuple[Path, Path], _XPCState] = {}
        self._xpc_archives: dict[Path, XPCArchive] = {}
        self._used_names: dict[Path, set[str]] = {}
        self._source_out_dirs: dict[Path, Path] = {}
        self._dir_files: dict[Path, list[Path]] = {}
        self._skeleton_cache: dict[Path, dict[str, str | None]] = {}
        self.models_by_dir: dict[Path, list[Path]] = {}
        self.referenced_resources: list[tuple[Path, Path]] = []
        self._seen_resources: set[tuple[Path, Path]] = set()
        for path in xpc_paths:
            self._index_xpc(path)

    def _reference(self, source: Path, resource: Path) -> None:
        key = (source, resource)
        if key not in self._seen_resources:
            self._seen_resources.add(key)
            self.referenced_resources.append(key)

    def _record(self, path: Path) -> None:
        key = path.resolve()
        if key not in self._seen:
            self._seen.add(key)
            self.written.append(path)

    def register_source_output(self, source: Path, out_dir: Path) -> None:
        self._source_out_dirs[source.resolve()] = out_dir

    def _index_xpc(self, path: Path) -> _XPCMetadata | None:
        try:
            resolved = path.resolve()
        except OSError:
            return None
        meta = self._xpc_meta.get(resolved)
        if meta is not None:
            return meta
        try:
            names = XPCArchive.read_material_names(resolved)
        except (OSError, XPCFormatError):
            return None
        upper_names = frozenset(name.upper() for name in names if name)
        meta = _XPCMetadata(
            path=resolved,
            material_names=tuple(names),
            name_set=upper_names,
            stem=resolved.stem.lower(),
            path_parts=tuple(part.lower() for part in resolved.with_suffix("").parts),
        )
        self._xpc_meta[resolved] = meta
        for name in upper_names:
            self._material_name_index.setdefault(name, []).append(resolved)
        return meta

    def _used_names_for(self, out_dir: Path) -> set[str]:
        return self._used_names.setdefault(out_dir.resolve(), set())

    def _state_for(self, xpc_path: Path, out_dir: Path) -> _XPCState:
        key = (xpc_path.resolve(), out_dir.resolve())
        state = self._xpc_state.get(key)
        if state is None:
            state = _XPCState()
            self._xpc_state[key] = state
        return state

    def _archive_for(self, xpc_path: Path) -> XPCArchive:
        key = xpc_path.resolve()
        archive = self._xpc_archives.get(key)
        if archive is None:
            archive = XPCArchive.from_file(key)
            self._xpc_archives[key] = archive
        return archive

    def _ensure_xpc(
        self, xpc_path: Path, out_dir: Path, blocks: set[int] | None
    ) -> _XPCState:
        state = self._state_for(xpc_path, out_dir)
        if state.flat_done:
            return state
        if blocks is not None and blocks <= state.blocks:
            return state

        archive = self._archive_for(xpc_path)
        partial = bool(archive.material_count and archive.slots_per_material)
        if partial:
            if blocks is None:
                todo = set(range(archive.material_count))
            else:
                todo = set(blocks)
            todo &= set(range(archive.material_count))
            todo -= state.blocks
            if not todo:
                return state
            resources = [
                resource
                for resource in archive.resources
                if resource.material_index in todo
            ]
        else:
            resources = archive.resources

        jobs = _plan_xpc_resources(
            archive,
            resources,
            out_dir,
            self._used_names_for(out_dir),
            by_slot=state.by_slot,
            by_stem=state.by_stem,
        )
        if partial:
            state.blocks |= todo
        else:
            state.flat_done = True
        for resource, target in jobs:
            self._submit(_convert_xpc_resource, xpc_path, resource, target)
            state.written.append(target)
            self._record(target)
        return state

    def _files_in(self, directory: Path) -> list[Path]:
        files = self._dir_files.get(directory)
        if files is None:
            try:
                with os.scandir(directory) as entries:
                    files = [Path(entry.path) for entry in entries if entry.is_file()]
            except OSError:
                files = []
            self._dir_files[directory] = files
        return files

    def _select_xpc(self, source: Path, model: XMDModel) -> Path | None:
        stem = source.stem.upper()
        entries = self._files_in(source.parent)
        for entry in entries:
            if entry.suffix.lower() == ".xpc" and entry.stem.upper() == stem:
                resolved = entry.resolve()
                self._index_xpc(resolved)
                return resolved

        names = {name.upper() for name in model.material_names if name}
        if not names:
            return None

        candidates: set[Path] = set()
        for entry in entries:
            if entry.suffix.lower() == ".xpc":
                resolved = entry.resolve()
                if self._index_xpc(resolved) is not None:
                    candidates.add(resolved)
        for name in names:
            candidates.update(self._material_name_index.get(name, ()))

        source_parts = tuple(
            part.lower() for part in source.resolve().with_suffix("").parts
        )
        source_stem = source.stem.lower()
        best: Path | None = None
        best_key: tuple[int, bool, int] | None = None
        for path in sorted(candidates):
            meta = self._xpc_meta.get(path)
            if meta is None:
                continue
            overlap = len(names & meta.name_set)
            if overlap == 0:
                continue
            key = (
                overlap,
                meta.stem == source_stem,
                _common_suffix_len(source_parts, meta.path_parts),
            )
            if best_key is None or key > best_key:
                best_key = key
                best = path
        return best

    def _local_material_name(self, model: XMDModel, material_id: int) -> str:
        index = model.material_index_for_id(material_id)
        if index is not None and 0 <= index < len(model.material_names):
            name = model.material_names[index]
            if name:
                return name
        return f"material_{material_id}"

    def convert_xpc(
        self, source: Path, out_dir: Path
    ) -> tuple[list[Path], dict[str, Path]]:
        state = self._ensure_xpc(source, out_dir, blocks=None)
        return state.written, state.by_stem

    def convert_xmd(
        self, source: Path, out_dir: Path, destination: Path | None = None
    ) -> Path:
        if self.settings.output_format_model is ModelOutputFormat.BLEND:
            return self._convert_xmd_model(
                source, out_dir, destination, ".blend", convert_xmd_to_blend
            )
        return self._convert_xmd_model(
            source, out_dir, destination, ".gltf", convert_xmd_to_gltf
        )

    def _convert_xmd_model(
        self,
        source: Path,
        out_dir: Path,
        destination: Path | None,
        suffix: str,
        converter: Callable[..., Path],
    ) -> Path:
        model = XMDModel.from_file(source)
        target = destination or (out_dir / f"{source.stem}{suffix}")
        textures: dict[str, str] = {}
        material_specs: Sequence[MaterialSpec] | None = None
        material_map: dict[int, int] | None = None

        xpc_path = self._select_xpc(source, model)
        if xpc_path is not None:
            meta = self._xpc_meta.get(xpc_path) or self._index_xpc(xpc_path)
            material_count = len(meta.material_names) if meta is not None else 0
            xpc_out_dir = self._source_out_dirs.get(xpc_path, out_dir)
            if material_count > 0 and meta is not None:
                used_ids = sorted(
                    {
                        shape.material_index
                        for shape in model.shapes
                        if shape.material_index is not None
                    }
                )
                if used_ids:
                    needed_blocks = {
                        material_id
                        for material_id in used_ids
                        if material_id < material_count
                    }
                    state = self._state_for(xpc_path, xpc_out_dir)
                    if needed_blocks:
                        state = self._ensure_xpc(
                            xpc_path, xpc_out_dir, blocks=needed_blocks
                        )
                    specs: list[MaterialSpec] = []
                    mapping: dict[int, int] = {}
                    for material_id in used_ids:
                        raw_name = (
                            meta.material_names[material_id]
                            if material_id < material_count
                            else ""
                        )
                        name = raw_name or self._local_material_name(
                            model, material_id
                        )
                        base = state.by_slot.get((material_id, 0))
                        normal = state.by_slot.get((material_id, 1))
                        specular = state.by_slot.get((material_id, 2))
                        emissive = state.by_slot.get((material_id, 3))
                        if material_id >= material_count:
                            _warn(
                                f"{source}: material {material_id} referenced "
                                f"by model does not exist in {xpc_path}"
                            )
                        elif not any((base, normal, specular, emissive)):
                            _warn(
                                f"{source}: no texture resources found for "
                                f"material {name!r} in {xpc_path}"
                            )
                        for resource in (base, normal, specular, emissive):
                            if resource is not None:
                                self._reference(source, resource)
                        specs.append(
                            MaterialSpec(
                                name=name,
                                base_color=(
                                    _relative_uri(base, target.parent)
                                    if base is not None
                                    else None
                                ),
                                normal=(
                                    _relative_uri(normal, target.parent)
                                    if normal is not None
                                    else None
                                ),
                                specular=(
                                    _relative_uri(specular, target.parent)
                                    if specular is not None
                                    else None
                                ),
                                emissive=(
                                    _relative_uri(emissive, target.parent)
                                    if emissive is not None
                                    else None
                                ),
                            )
                        )
                        mapping[material_id] = len(specs) - 1
                    material_specs = specs
                    material_map = mapping
            else:
                state = self._ensure_xpc(xpc_path, xpc_out_dir, blocks=None)
                for stem, path in state.by_stem.items():
                    textures[stem] = _relative_uri(path, target.parent)
                    self._reference(source, path)
        else:
            names = [name for name in model.material_names if name]
            if names:
                _warn(
                    f"{source}: no texture package found; referenced "
                    f"resources do not exist for materials: {', '.join(names)}"
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        self._submit(
            converter,
            source,
            target,
            textures=textures or None,
            materials=material_specs,
            material_map=material_map,
            check_resources=False,
        )
        self._record(target)
        return target

    def convert_dds(self, source: Path, out_dir: Path, destination: Path | None = None) -> Path:
        target = destination or (out_dir / f"{_sanitise_component(source.stem)}.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._submit(convert_dds_to_png, source, target)
        self._record(target)
        return target

    def _same_directory_model(self, source: Path) -> Path | None:
        """Find a compatible model next to an animation clip, if any."""
        candidates = self.models_by_dir.get(source.parent.resolve(), [])
        if not candidates:
            return None
        try:
            clip = XAMClip.from_file(source)
        except (OSError, XAMFormatError) as exc:
            raise ConversionError(f"{source}: {exc}") from exc

        def parents_of(model: XMDModel) -> dict[str, str | None]:
            return {
                bone.name: (
                    None
                    if bone.parent is None
                    else model.bones[bone.parent].name
                )
                for bone in model.bones
            }

        def matches(parents: dict[str, str | None], strict: bool) -> bool:
            for node in clip.nodes:
                if node.name not in parents:
                    return False
                if strict:
                    expected = (
                        None
                        if node.parent is None
                        else clip.nodes[node.parent].name
                    )
                    if parents[node.name] != expected:
                        return False
            return True

        fallback: Path | None = None
        for candidate in sorted(candidates):
            key = candidate.resolve()
            parents = self._skeleton_cache.get(key)
            if parents is None:
                try:
                    parents = parents_of(XMDModel.from_file(candidate))
                except (OSError, ValueError):
                    continue
                self._skeleton_cache[key] = parents
            if matches(parents, strict=True):
                return candidate
            if fallback is None and matches(parents, strict=False):
                fallback = candidate
        return fallback

    def convert_xam(
        self,
        source: Path,
        out_dir: Path,
        destination: Path | None = None,
        *,
        model_source: Path | None = None,
    ) -> Path:
        target = destination or (out_dir / f"{source.stem}.blend")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._submit(
            convert_xam_to_blend, source, target, model=model_source
        )
        self._record(target)
        return target

    def convert_scene(
        self,
        source: Path,
        out_dir: Path,
        destination: Path | None,
        entities: Sequence[SceneBlendEntity],
    ) -> Path:
        target = destination or (out_dir / f"{source.stem}.blend")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._submit(convert_scene_to_blend, list(entities), target)
        self._record(target)
        return target

    def convert_file(self, source: Path, out_dir: Path, *, destination: Path | None = None) -> Path:
        kind = _detect_kind(source)
        if kind == "xmd":
            return self.convert_xmd(source, out_dir, destination)
        if kind == "xpc":
            self.convert_xpc(source, out_dir)
            return out_dir
        if kind == "dds":
            return self.convert_dds(source, out_dir, destination)
        if kind == "xam":
            return self.convert_xam(source, out_dir, destination)
        if kind == "xpf":
            raise ConversionError(
                f"{source}: scene files are converted by the scene pipeline"
            )
        raise ConversionError(f"{source}: unsupported file format")


class _TaskPool:
    def __init__(
        self,
        executor: ProcessPoolExecutor,
        max_pending: int,
        on_done: Callable[[Path], None] | None = None,
    ) -> None:
        self._executor = executor
        self._max_pending = max_pending
        self._on_done = on_done
        self._pending: set[Future] = set()

    def submit(
        self, fn: Callable[..., Path], *args: object, **kwargs: object
    ) -> None:
        self._collect_done()
        while len(self._pending) >= self._max_pending:
            self._wait_one()
        self._pending.add(self._executor.submit(fn, *args, **kwargs))

    def _finish(self, future: Future) -> None:
        self._pending.discard(future)
        path = future.result()
        if self._on_done is not None:
            self._on_done(path)

    def _collect_done(self) -> None:
        for future in [future for future in self._pending if future.done()]:
            self._finish(future)

    def _wait_one(self) -> None:
        done, _ = wait(self._pending, return_when=FIRST_COMPLETED)
        for future in done:
            self._finish(future)

    def wait(self) -> None:
        while self._pending:
            self._collect_done()
            if self._pending:
                self._wait_one()

    def cancel(self) -> None:
        for future in self._pending:
            future.cancel()
        self._pending.clear()


_MODEL_SUFFIXES = {
    ModelOutputFormat.GLTF: ".gltf",
    ModelOutputFormat.BLEND: ".blend",
}


def convert_paths(
    inputs: Sequence[str | os.PathLike[str]],
    output: str | os.PathLike[str],
    *,
    on_file: Callable[[Path], None] | None = None,
    jobs: int | None = None,
    settings: ConversionSettings | None = None,
) -> list[Path]:
    """Convert files or directories into ``output``.

    Directories are processed recursively and the output tree mirrors the
    input tree.  Models become ``.gltf`` (or the format chosen in
    ``settings``) and textures become PNG files; animations and scenes become
    ``.blend`` files.  Converting scenes requires the ``blend`` model format.
    ``on_file`` is called with each output path as it is written.
    """
    settings = settings or ConversionSettings()
    if jobs is None:
        workers = os.cpu_count() or 1
    elif jobs < 1:
        raise ValueError("jobs must be at least 1")
    else:
        workers = jobs

    input_paths = [Path(item) for item in inputs]
    output_path = Path(output)

    directory_mode = output_path.is_dir() or not output_path.suffix
    if any(path.is_dir() for path in input_paths):
        directory_mode = True

    single_file_output: Path | None = None
    expanded_files: list[tuple[Path, Path]] = []  # (source, relative parent)

    for item in input_paths:
        if not item.exists():
            raise ConversionError(f"no such file or directory: {item}")
        if item.is_dir():
            for child in sorted(item.rglob("*")):
                if not child.is_file():
                    continue
                if (
                    child.suffix.upper()
                    not in {".XMD", ".XPC", ".DDS", ".XAM", ".XPF"}
                    and _detect_kind(child) is None
                ):
                    continue
                expanded_files.append((child, child.relative_to(item).parent))
        else:
            expanded_files.append((item, Path()))

    if not expanded_files:
        raise ConversionError("no convertible files found")

    if len(expanded_files) == 1 and not directory_mode:
        source = expanded_files[0][0]
        kind = _detect_kind(source)
        suffix = output_path.suffix.lower()
        if kind == "xmd" and suffix == _MODEL_SUFFIXES[settings.output_format_model]:
            single_file_output = output_path
        elif kind == "dds" and suffix == ".png":
            single_file_output = output_path
        elif kind == "xam" and suffix == ".blend":
            single_file_output = output_path
        elif kind == "xpf" and suffix == ".blend":
            single_file_output = output_path

    if (
        any(_detect_kind(source) == "xpf" for source, _ in expanded_files)
        and settings.output_format_model is not ModelOutputFormat.BLEND
    ):
        raise ConversionError(
            "converting scenes requires --output-format-model blend"
        )

    single_source = (
        expanded_files[0][0]
        if single_file_output is not None and len(expanded_files) == 1
        else None
    )
    work_items: list[tuple[Path, Path, Path | None]] = []
    for source, relative_parent in expanded_files:
        if single_file_output is not None and source == single_source:
            work_items.append(
                (source, single_file_output.parent, single_file_output)
            )
        else:
            work_items.append((source, output_path / relative_parent, None))

    known_sources: dict[Path, Path] = {
        source.resolve(): source for source, _out_dir, _dest in work_items
    }
    basename_index: dict[str, list[Path]] = {}
    for resolved in known_sources:
        basename_index.setdefault(resolved.name.lower(), []).append(resolved)

    def find_source(stored: str, scene_source: Path) -> tuple[Path | None, bool]:
        tail = _reference_tail(stored)
        if not tail:
            return None, False
        filename = tail[-1]
        scene_dir = scene_source.parent.resolve()
        same_directory = sorted(
            path
            for path in known_sources
            if path.parent == scene_dir and path.name.lower() == filename
        )
        if same_directory:
            return same_directory[0], False
        best: Path | None = None
        best_score = 0
        for candidate in sorted(basename_index.get(filename, [])):
            score = _path_suffix_score(candidate, tail)
            if score > best_score:
                best_score = score
                best = candidate
        if best is not None:
            return best, False
        try:
            for entry in sorted(scene_source.parent.iterdir()):
                if entry.is_file() and entry.name.lower() == filename:
                    return entry.resolve(), True
        except OSError:
            pass
        return None, False

    scene_entities: dict[Path, list[tuple[str, Path | None, Path | None]]] = {}
    animation_models: dict[Path, list[Path]] = {}
    extra_sources: dict[Path, tuple[Path, Path]] = {}

    def register_extra(resolved: Path, out_dir: Path) -> None:
        if resolved in known_sources:
            return
        known_sources[resolved] = resolved
        basename_index.setdefault(resolved.name.lower(), []).append(resolved)
        extra_sources[resolved] = (resolved, out_dir)

    scene_items = [
        item for item in work_items if _detect_kind(item[0]) == "xpf"
    ]
    for source, out_dir, _destination in scene_items:
        try:
            parsed_entities = parse_scene_xpf(source.read_bytes())
        except (OSError, AssociationFormatError) as exc:
            raise ConversionError(f"{source}: {exc}") from exc
        entries: list[tuple[str, Path | None, Path | None]] = []
        for entity in parsed_entities:
            model_source: Path | None = None
            animation_source: Path | None = None
            if entity.model:
                resolved, extra = find_source(entity.model, source)
                if resolved is None:
                    _warn(
                        f"{source}: referenced model does not exist: "
                        f"{entity.model}"
                    )
                else:
                    if extra:
                        register_extra(resolved, out_dir)
                    model_source = resolved
            if entity.animation:
                resolved, extra = find_source(entity.animation, source)
                if resolved is None:
                    _warn(
                        f"{source}: referenced animation does not exist: "
                        f"{entity.animation}"
                    )
                else:
                    if extra:
                        register_extra(resolved, out_dir)
                    animation_source = resolved
            entries.append((entity.label, model_source, animation_source))
            if model_source is not None and animation_source is not None:
                animation_models.setdefault(animation_source, []).append(
                    model_source
                )
        scene_entities[source.resolve()] = entries

    for resolved, (source, out_dir) in extra_sources.items():
        work_items.append((source, out_dir, None))

    animation_model_source: dict[Path, Path] = {}
    for animation_source, models in animation_models.items():
        unique = sorted(set(models))
        if len(unique) > 1:
            _warn(
                f"{animation_source}: animation is referenced by multiple "
                f"models; using {unique[0].name}"
            )
        animation_model_source[animation_source] = unique[0]

    item_meta = {
        source.resolve(): (source, out_dir, destination)
        for source, out_dir, destination in work_items
    }

    def target_for(source: Path | None, suffix: str) -> Path | None:
        if source is None:
            return None
        meta = item_meta.get(source.resolve())
        if meta is None:
            return None
        item_source, out_dir, destination = meta
        if destination is not None and destination.suffix.lower() == suffix.lower():
            return destination
        return out_dir / f"{item_source.stem}{suffix}"

    model_items: list[tuple[str, Path, Path, Path | None]] = []
    animation_items: list[tuple[Path, Path, Path | None]] = []
    scene_work_items: list[tuple[Path, Path, Path | None]] = []
    models_by_dir: dict[Path, list[Path]] = {}
    for source, out_dir, destination in work_items:
        kind = _detect_kind(source) or ""
        if kind == "xam":
            animation_items.append((source, out_dir, destination))
        elif kind == "xpf":
            scene_work_items.append((source, out_dir, destination))
        else:
            model_items.append((kind, source, out_dir, destination))
            if kind == "xmd":
                models_by_dir.setdefault(source.parent.resolve(), []).append(
                    source
                )

    xpc_paths = [
        source for kind, source, _out_dir, _dest in model_items if kind == "xpc"
    ]
    seen_xpcs = {path.resolve() for path in xpc_paths}
    for kind, source, _out_dir, _dest in model_items:
        if kind != "xmd":
            continue
        for xpc in _mirrored_xpcs(source):
            if xpc in seen_xpcs:
                continue
            seen_xpcs.add(xpc)
            xpc_paths.append(xpc)

    reported: set[Path] = set()

    def report(path: Path) -> None:
        if on_file is not None and path not in reported:
            reported.add(path)
            on_file(path)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        pool = _TaskPool(executor, max(4, workers * 2), on_done=report)
        converter = _Converter(
            output_path, pool.submit, xpc_paths=xpc_paths, settings=settings
        )
        converter.models_by_dir = models_by_dir
        try:
            if single_file_output is not None:
                single_file_output.parent.mkdir(parents=True, exist_ok=True)
            else:
                output_path.mkdir(parents=True, exist_ok=True)
            for source, out_dir, _destination in work_items:
                converter.register_source_output(source, out_dir)

            for kind, source, out_dir, destination in model_items:
                if kind == "xmd":
                    converter.convert_xmd(source, out_dir, destination)
                elif kind == "xpc":
                    converter.convert_xpc(source, out_dir)
                elif kind == "dds":
                    converter.convert_dds(source, out_dir, destination)
                else:
                    converter.convert_file(
                        source, out_dir, destination=destination
                    )
            pool.wait()

            for source, out_dir, destination in animation_items:
                model_source = animation_model_source.get(source.resolve())
                if model_source is None:
                    model_source = converter._same_directory_model(source)
                converter.convert_xam(
                    source, out_dir, destination, model_source=model_source
                )
            pool.wait()

            for source, out_dir, destination in scene_work_items:
                entities: list[SceneBlendEntity] = []
                for label, model_source, animation_source in scene_entities.get(
                    source.resolve(), []
                ):
                    model_blend = target_for(model_source, ".blend")
                    animation_blend = target_for(animation_source, ".blend")
                    if model_blend is not None and not model_blend.is_file():
                        _warn(
                            f"{source}: converted model does not exist: "
                            f"{model_blend}"
                        )
                        model_blend = None
                    if animation_blend is not None and not animation_blend.is_file():
                        _warn(
                            f"{source}: converted animation does not exist: "
                            f"{animation_blend}"
                        )
                        animation_blend = None
                    action_name = (
                        animation_source.stem
                        if animation_source is not None
                        and animation_blend is not None
                        else None
                    )
                    entities.append(
                        SceneBlendEntity(
                            label=label,
                            model=model_blend,
                            animation=animation_blend,
                            action=action_name,
                        )
                    )
                converter.convert_scene(
                    source, out_dir, destination, entities
                )
            pool.wait()
        except BaseException:
            pool.cancel()
            raise

    for source, resource in converter.referenced_resources:
        if not resource.is_file():
            _warn(
                f"{source}: referenced resource does not exist: {resource}"
            )

    return converter.written
