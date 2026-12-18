"""Tools for exploring and converting Deadly Premonition: The Director's Cut game data."""

from .archive import (
    ALIGNMENT,
    NAME_FIELD_SIZE,
    RECORD_HEADER_SIZE,
    ArchiveEntry,
    ArchiveFormatError,
    DPSerialArchive,
    find_archive_parts,
    normalize_name,
    open_archive,
    open_archives,
)
from .scene import (
    AssociationFormatError,
    MobSetEntry,
    NpcListEntry,
    SceneEntity,
    compatible_models,
    parse_mob_set,
    parse_npc_list,
    parse_scene_xpf,
    skeleton_matches,
    skeleton_mismatches,
)
from .blend import convert_xmd_to_blend
from .blend_anim import convert_xam_to_blend
from .blend_scene import SceneBlendEntity, convert_scene_to_blend
from .convert import (
    ConversionSettings,
    ModelOutputFormat,
    convert_paths,
    convert_xpc_to_images,
)
from .errors import ConversionError
from .gltf import MaterialSpec, convert_xmd_to_gltf
from .images import convert_dds_to_png, decode_dds, dds_to_png
from .xam import (
    XAMBlock,
    XAMChannel,
    XAMClip,
    XAMFormatError,
    XAMNode,
    XAMTrack,
    parse_xam,
)
from .xca import (
    XCAAnimation,
    XCAChannel,
    XCAFormatError,
    XCAKey,
    parse_xca,
)
from .xmd import (
    MeshData,
    XMDBone,
    XMDFormatError,
    XMDModel,
    XMDShape,
    parse_xmd,
    unwrap_xmd,
)
from .xpc import (
    XPCArchive,
    XPCFormatError,
    XPCResource,
    parse_xpc,
    resource_stem,
)

__version__ = "0.1.0"

__all__ = [
    "ALIGNMENT",
    "NAME_FIELD_SIZE",
    "RECORD_HEADER_SIZE",
    "ArchiveEntry",
    "AssociationFormatError",
    "ArchiveFormatError",
    "ConversionError",
    "ConversionSettings",
    "DPSerialArchive",
    "MaterialSpec",
    "MobSetEntry",
    "MeshData",
    "NpcListEntry",
    "ModelOutputFormat",
    "SceneBlendEntity",
    "SceneEntity",
    "XAMBlock",
    "XAMChannel",
    "XAMClip",
    "XAMFormatError",
    "XAMNode",
    "XAMTrack",
    "XCAAnimation",
    "XCAChannel",
    "XCAFormatError",
    "XCAKey",
    "XMDBone",
    "XMDFormatError",
    "XMDModel",
    "XMDShape",
    "XPCArchive",
    "XPCFormatError",
    "XPCResource",
    "compatible_models",
    "convert_dds_to_png",
    "convert_paths",
    "convert_scene_to_blend",
    "convert_xam_to_blend",
    "convert_xmd_to_blend",
    "convert_xmd_to_gltf",
    "convert_xpc_to_images",
    "decode_dds",
    "dds_to_png",
    "find_archive_parts",
    "normalize_name",
    "open_archive",
    "open_archives",
    "parse_mob_set",
    "parse_npc_list",
    "parse_scene_xpf",
    "parse_xam",
    "parse_xca",
    "parse_xmd",
    "parse_xpc",
    "resource_stem",
    "skeleton_matches",
    "skeleton_mismatches",
    "unwrap_xmd",
    "__version__",
]
