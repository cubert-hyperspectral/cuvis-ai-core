"""Plugin management service component."""

from __future__ import annotations

import functools
import inspect
import json
import os
from pathlib import Path

import grpc
import numpy as np
import yaml
from loguru import logger

from cuvis_ai_core.grpc.error_handling import get_session_or_error, grpc_handler
from cuvis_ai_core.grpc.helpers import dtype_to_proto
from cuvis_ai_core.grpc.session_manager import SessionManager
from cuvis_ai_core.grpc.v1 import cuvis_ai_pb2
from cuvis_ai_core.orchestrator.plugin_capabilities import (
    NodePortSpec,
    PluginCapabilityEntry,
    load_capabilities,
)
from cuvis_ai_core.orchestrator.runtime_project import package_source_refusal
from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs, doc_summary_for
from cuvis_ai_core.utils.icon_helpers import get_node_icon
from cuvis_ai_core.utils.node_registry import NodeRegistry
from cuvis_ai_schemas.plugin import (
    GitPluginSource,
    LocalPluginSource,
    PackagePluginSource,
    PluginManifest,
    parse_plugin_manifest,
)
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.grpc.conversions import (
    hparam_spec_to_proto,
    node_category_to_proto,
    node_tag_to_proto,
)
from cuvis_ai_schemas.pipeline import PortSpec


def _convert_port_spec_to_proto(spec: PortSpec, name: str) -> cuvis_ai_pb2.PortSpec:
    """Convert Python PortSpec to proto PortSpec message.

    Args:
        spec: Python PortSpec from node class
        name: Port name from INPUT_SPECS/OUTPUT_SPECS dict key

    Returns:
        Proto PortSpec message

    Raises:
        ValueError: If dtype cannot be mapped or shape contains non-int values
    """
    # Map Python dtype to proto DType enum via shared helper so this site
    # cannot drift from the tensor serializers in grpc.helpers.
    proto_dtype = dtype_to_proto(spec.dtype)

    # Convert shape tuple to list of int64
    # Symbolic dimensions (strings like "output_channels") are converted to -1 (dynamic)
    shape_list = []
    for dim in spec.shape:
        if isinstance(dim, int):
            shape_list.append(dim)
        elif isinstance(dim, str):
            # Symbolic dimension referring to a hyperparameter (e.g., "output_channels")
            # Convert to -1 to indicate dynamic/runtime-determined dimension
            shape_list.append(-1)
        else:
            # Invalid dimension type
            raise ValueError(
                f"Port '{name}' has invalid shape dimension type '{type(dim)}'. "
                f"Expected int or str, got: {dim}"
            )

    return cuvis_ai_pb2.PortSpec(
        name=name,
        dtype=proto_dtype,
        shape=shape_list,
        optional=spec.optional,
        description=spec.description,
        variadic=getattr(spec, "variadic", False),
    )


def _resolve_package_root(node_class: type) -> Path | None:
    """Return the package root that owns ``node_class`` if it carries an
    ``assets/node_icons/`` folder, otherwise ``None``.

    The walk stops after a small bound (8 levels) to avoid pathological
    loops on broken symlinks. Returns ``None`` when ``inspect.getfile``
    can't resolve a real file (e.g. for plugins loaded from frozen modules
    or in-memory exec) — the icon helper falls through to the schemas
    default in that case.
    """
    try:
        source_path = Path(inspect.getfile(node_class)).resolve()
    except (TypeError, OSError):
        return None

    for ancestor in (source_path, *source_path.parents)[:9]:
        candidate = ancestor / "assets" / "node_icons"
        if candidate.is_dir():
            return ancestor
    return None


def _extract_node_metadata(
    node_class: type | None, *, class_name: str
) -> tuple[int, list[int], bytes]:
    """Resolve (category proto-int, sorted tag proto-ints, icon SVG bytes).

    Independently safe: any exception inside ``get_category`` /
    ``get_tags`` / ``get_icon_name`` / icon resolution is logged and
    falls back to ``(NODE_CATEGORY_UNSPECIFIED, [], unspecified.svg)``,
    so a misbehaving plugin never breaks ``list_available_nodes``. ``None``
    for ``node_class`` (lookup failure upstream) takes the same path.
    """
    if node_class is None:
        category = NodeCategory.UNSPECIFIED
        tag_ints: list[int] = []
        icon_svg = get_node_icon(
            class_name=class_name,
            icon_name=None,
            category=category,
            package_root=None,
        )
        return node_category_to_proto(category), tag_ints, icon_svg

    try:
        category = node_class.get_category()
    except Exception as e:
        logger.opt(exception=True).warning(
            f"Failed to read category for node '{class_name}': {e}"
        )
        category = NodeCategory.UNSPECIFIED

    try:
        tags = node_class.get_tags()
        tag_ints = sorted(node_tag_to_proto(tag) for tag in tags)
    except Exception as e:
        logger.opt(exception=True).warning(
            f"Failed to read tags for node '{class_name}': {e}"
        )
        tag_ints = []

    try:
        icon_name = node_class.get_icon_name()
    except Exception:
        icon_name = None

    try:
        icon_svg = get_node_icon(
            class_name=class_name,
            icon_name=icon_name,
            category=category,
            package_root=_resolve_package_root(node_class),
        )
    except Exception as e:
        logger.opt(exception=True).warning(
            f"Failed to resolve icon for node '{class_name}': {e}"
        )
        icon_svg = b""

    return node_category_to_proto(category), tag_ints, icon_svg


@functools.lru_cache(maxsize=None)
def _derive_builtin_hparams(
    node_class: type,
) -> tuple[cuvis_ai_pb2.HparamSpec, ...] | None:
    """Derive and convert one builtin class's hparam specs, cached per class.

    Raises on a derivation failure; the caller decides how to answer a
    broken class (``hparams_declared=False``, no hparams, node still
    listed). ``None`` when ``derive_hparam_specs`` could not describe one of
    the parameters (logged as a warning, once per class): specs that leave a
    parameter out are not the node's parameters, and a client that built the
    node from them alone could miss a required one.
    """
    derived = derive_hparam_specs(node_class)
    if derived.not_described:
        logger.warning(
            f"Could not derive hparam specs for parameters "
            f"{derived.not_described} of '{node_class.__name__}'; "
            "no specs are published for it"
        )
        return None
    return tuple(
        hparam_spec_to_proto(name, spec) for name, spec in derived.specs.items()
    )


def _catalog_port_spec_to_proto(
    port_name: str, spec: NodePortSpec
) -> cuvis_ai_pb2.PortSpec:
    """Convert a capability port spec (string dtype) to its proto form.

    Empty / unknown dtype strings map to ``D_TYPE_UNSPECIFIED`` — the
    same wire value the runtime uses for generic-tensor markers on
    node classes (``torch.Tensor`` as a class).
    """
    if not spec.dtype:
        proto_dtype = cuvis_ai_pb2.D_TYPE_UNSPECIFIED
    else:
        try:
            np_dtype = np.dtype(spec.dtype)
            proto_dtype = dtype_to_proto(np_dtype)
        except (TypeError, ValueError):
            logger.warning(
                f"Catalog port '{port_name}' has unsupported dtype "
                f"{spec.dtype!r}; emitting D_TYPE_UNSPECIFIED"
            )
            proto_dtype = cuvis_ai_pb2.D_TYPE_UNSPECIFIED
    return cuvis_ai_pb2.PortSpec(
        name=port_name,
        dtype=proto_dtype,
        shape=list(spec.shape),
        optional=spec.optional,
        description=spec.description,
        variadic=spec.variadic,
    )


def _catalog_specs_map_to_proto(
    specs: dict[str, NodePortSpec],
) -> dict[str, cuvis_ai_pb2.PortSpec]:
    """Convert a {port → NodePortSpec} map into a proto {port → PortSpec} map."""
    return {
        port_name: _catalog_port_spec_to_proto(port_name, spec)
        for port_name, spec in specs.items()
    }


def _catalog_entry_to_node_info(
    entry: PluginCapabilityEntry, plugin_name: str
) -> cuvis_ai_pb2.NodeInfo:
    """Build the proto NodeInfo for one capability entry — pure data, no class import."""
    try:
        category = NodeCategory(entry.category)
    except ValueError:
        category = NodeCategory.UNSPECIFIED
    proto_category = node_category_to_proto(category)

    tag_ints: list[int] = []
    for tag_str in entry.tags:
        try:
            tag = NodeTag(tag_str)
        except ValueError:
            continue
        tag_ints.append(node_tag_to_proto(tag))
    tag_ints.sort()

    icon_svg_bytes = entry.icon_svg.encode("utf-8") if entry.icon_svg else b""
    # entry.class_name is the FQCN; the proto carries both the FQCN
    # (full_path) and the short display name derived from it.
    fqcn = entry.class_name
    short_name = fqcn.rpartition(".")[-1] or fqcn
    # entry.hparams is None when the manifest never declared parameters, and
    # an empty mapping when it declared "no parameters" explicitly; only the
    # former leaves hparams_declared false.
    hparams_declared = entry.hparams is not None
    hparams = (
        [hparam_spec_to_proto(name, spec) for name, spec in entry.hparams.items()]
        if entry.hparams
        else []
    )
    return cuvis_ai_pb2.NodeInfo(
        class_name=short_name,
        full_path=fqcn,
        source="plugin",
        plugin_name=plugin_name,
        input_specs=_catalog_specs_map_to_proto(entry.input_specs),
        output_specs=_catalog_specs_map_to_proto(entry.output_specs),
        icon_svg=icon_svg_bytes,
        category=proto_category,
        tags=tag_ints,
        doc_summary=entry.doc_summary,
        hparams=hparams,
        hparams_declared=hparams_declared,
    )


def _plugin_info(name: str, config: dict) -> cuvis_ai_pb2.PluginInfo:
    """Build the ``PluginInfo`` message for one registered plugin manifest."""
    if "index" in config or "version" in config:
        plugin_type = "package"
        source = config.get("index", "")
    elif "repo" in config:
        plugin_type = "git"
        source = config.get("repo", "")
    else:
        plugin_type = "local"
        source = config.get("path", "")
    return cuvis_ai_pb2.PluginInfo(
        name=name,
        type=plugin_type,
        source=source,
        tag=config.get("tag", ""),
        capabilities=[n["class_name"] for n in config.get("capabilities", [])],
    )


# The launcher's plugins directory. Set, LoadPlugin registers only manifests found there.
PLUGINS_DIR_ENV = "CUVIS_PLUGINS_DIR"


def _path_key(path: str) -> str:
    """A local plugin path compared on its text; the client's text is never opened."""
    return os.path.normcase(os.path.normpath(path))


def _same_source(sent: PluginManifest, on_disk: PluginManifest) -> bool:
    if isinstance(sent, GitPluginSource) and isinstance(on_disk, GitPluginSource):
        return sent.repo == on_disk.repo and sent.tag == on_disk.tag
    if isinstance(sent, LocalPluginSource) and isinstance(on_disk, LocalPluginSource):
        return _path_key(sent.path) == _path_key(on_disk.path)
    return False


def _launcher_manifest(sent: PluginManifest) -> PluginManifest | None:
    """The manifest from ``CUVIS_PLUGINS_DIR`` that ``sent`` has to match; ``None`` when unset.

    Raises ``PermissionError`` when the directory holds no manifest of that name or one with
    another source (repo and tag, or local path): the plugin's code would come from somewhere
    the launcher did not name.
    """
    plugins_dir = os.environ.get(PLUGINS_DIR_ENV, "").strip()
    if not plugins_dir:
        return None
    from cuvis_ai_core.utils.plugin_resolver import _build_catalog

    on_disk = _build_catalog([Path(plugins_dir)]).get(sent.name)
    if on_disk is None:
        raise PermissionError(
            f"{sent.name}: no manifest of that name in the plugins directory {plugins_dir}"
        )
    if not _same_source(sent, on_disk):
        raise PermissionError(
            f"{sent.name}: the manifest sent names another source than the one in "
            f"the plugins directory {plugins_dir}"
        )
    return on_disk


class PluginService:
    """gRPC service layer for plugin management operations."""

    def __init__(self, session_manager: SessionManager) -> None:
        self.session_manager = session_manager

    @grpc_handler("Failed to load plugin")
    def load_plugin(
        self,
        request: cuvis_ai_pb2.LoadPluginRequest,
        context: grpc.ServicerContext,
    ) -> cuvis_ai_pb2.LoadPluginResponse:
        """Register one plugin manifest as catalog metadata in the session.

        This RPC does not install or import the plugin. It parses and validates
        the single manifest in ``request.manifest.config_bytes`` and records it
        via ``session.node_registry.register_plugins_catalog(...)``. Callers
        loop to register several. Actual materialisation (clone, install,
        import) happens lazily when ``LoadPipeline`` references the registered
        plugin through the pipeline yaml's ``plugins:`` field, so every plugin a
        pipeline needs must be registered first.

        A local plugin must carry an absolute ``path``: the server's working
        directory is not the client's, so a client-relative path cannot be
        resolved server-side and is rejected here. Per-manifest validation /
        precondition failures are reported in ``error`` (empty on success);
        structurally malformed ``config_bytes`` is an INVALID_ARGUMENT status.

        With ``CUVIS_PLUGINS_DIR`` set, the plugins directory decides: the manifest
        must name a plugin found there with the same source, and the server
        registers its own copy. Anything else answers PERMISSION_DENIED.
        """
        session = get_session_or_error(
            self.session_manager, request.session_id, context
        )
        if session is None:
            return cuvis_ai_pb2.LoadPluginResponse()

        if not request.manifest or not request.manifest.config_bytes:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("manifest.config_bytes is required")
            return cuvis_ai_pb2.LoadPluginResponse()

        # config_bytes carries a single plugin manifest as JSON.
        try:
            raw = json.loads(request.manifest.config_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(f"manifest.config_bytes is not valid JSON: {exc}")
            return cuvis_ai_pb2.LoadPluginResponse()
        if not isinstance(raw, dict):
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(
                "manifest.config_bytes must be a single plugin manifest object"
            )
            return cuvis_ai_pb2.LoadPluginResponse()

        plugin_name = raw.get("name", "<unnamed>")
        try:
            manifest = parse_plugin_manifest(raw)
        except Exception as e:
            logger.error(f"Failed to register plugin '{plugin_name}' in catalog: {e}")
            return cuvis_ai_pb2.LoadPluginResponse(error=f"{plugin_name}: {e}")

        if isinstance(manifest, PackagePluginSource):
            msg = package_source_refusal(manifest)
            logger.error(f"Refused plugin manifest: {msg}")
            return cuvis_ai_pb2.LoadPluginResponse(error=msg)

        if (
            isinstance(manifest, LocalPluginSource)
            and not Path(manifest.path).is_absolute()
        ):
            msg = (
                f"{manifest.name}: a local plugin 'path' must be absolute over gRPC "
                f"(got {manifest.path!r}); the server cannot resolve a "
                "client-relative path. Send an absolute path."
            )
            logger.error(msg)
            return cuvis_ai_pb2.LoadPluginResponse(error=msg)

        try:
            manifest = _launcher_manifest(manifest) or manifest
        except PermissionError as exc:
            logger.error(f"Refused plugin manifest: {exc}")
            context.set_code(grpc.StatusCode.PERMISSION_DENIED)
            context.set_details(str(exc))
            return cuvis_ai_pb2.LoadPluginResponse(error=str(exc))
        except (ValueError, yaml.YAMLError, FileNotFoundError) as exc:
            # A duplicate name, an invalid manifest, unreadable YAML or a manifest removed
            # while the folder was read, all in the launcher's own folder.
            msg = (
                f"The server's plugins directory "
                f"{os.environ.get(PLUGINS_DIR_ENV, '').strip()} is broken: {exc}"
            )
            logger.error(msg)
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(msg)
            return cuvis_ai_pb2.LoadPluginResponse(error=msg)

        session.node_registry.register_plugins_catalog({manifest.name: manifest})
        session.registered_plugins[manifest.name] = manifest.model_dump()
        logger.info(
            f"Registered plugin '{manifest.name}' in session "
            f"{request.session_id} catalog (not yet installed)"
        )
        return cuvis_ai_pb2.LoadPluginResponse(registered_plugin=manifest.name)

    @grpc_handler("Failed to list loaded plugins")
    def list_loaded_plugins(
        self,
        request: cuvis_ai_pb2.ListLoadedPluginsRequest,
        context: grpc.ServicerContext,
    ) -> cuvis_ai_pb2.ListLoadedPluginsResponse:
        """List plugins loaded in session."""
        session = get_session_or_error(
            self.session_manager, request.session_id, context
        )
        if session is None:
            return cuvis_ai_pb2.ListLoadedPluginsResponse()

        plugins = [
            _plugin_info(name, config)
            for name, config in session.registered_plugins.items()
        ]
        return cuvis_ai_pb2.ListLoadedPluginsResponse(plugins=plugins)

    @grpc_handler("Failed to get plugin info")
    def get_plugin_info(
        self,
        request: cuvis_ai_pb2.GetPluginInfoRequest,
        context: grpc.ServicerContext,
    ) -> cuvis_ai_pb2.GetPluginInfoResponse:
        """Get information about specific plugin."""
        session = get_session_or_error(
            self.session_manager, request.session_id, context
        )
        if session is None:
            return cuvis_ai_pb2.GetPluginInfoResponse()

        if request.plugin_name not in session.registered_plugins:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(f"Plugin '{request.plugin_name}' not loaded in session")
            return cuvis_ai_pb2.GetPluginInfoResponse()

        config = session.registered_plugins[request.plugin_name]
        return cuvis_ai_pb2.GetPluginInfoResponse(
            plugin=_plugin_info(request.plugin_name, config)
        )

    @grpc_handler("Failed to list available nodes")
    def list_available_nodes(
        self,
        request: cuvis_ai_pb2.ListAvailableNodesRequest,
        context: grpc.ServicerContext,
    ) -> cuvis_ai_pb2.ListAvailableNodesResponse:
        """List all available nodes (built-in + session plugins).

        Plugin nodes come exclusively from each plugin's declared
        ``capabilities`` list in its manifest. The server never imports
        plugin code to answer this RPC. Plugins whose capabilities include
        no nodes contribute nothing to the palette.
        """
        session = get_session_or_error(
            self.session_manager, request.session_id, context
        )
        if session is None:
            return cuvis_ai_pb2.ListAvailableNodesResponse()

        nodes: list[cuvis_ai_pb2.NodeInfo] = []

        # Built-in nodes ship inside cuvis-ai-core itself, so importing
        # them is free and the per-class spec walk stays.
        for class_name in NodeRegistry.list_builtin_nodes():
            try:
                node_class = NodeRegistry.get_builtin_class(class_name)
            except Exception as e:
                logger.opt(exception=True).warning(
                    f"Failed to resolve builtin node class '{class_name}': {e}"
                )
                node_class = None

            if node_class is not None:
                try:
                    input_specs, output_specs = self._extract_port_specs(node_class)
                except Exception as e:
                    logger.opt(exception=True).warning(
                        f"Failed to extract port specs for builtin node '{class_name}': {e}"
                    )
                    input_specs = {}
                    output_specs = {}
            else:
                input_specs = {}
                output_specs = {}

            category, tags, icon_svg = _extract_node_metadata(
                node_class, class_name=class_name
            )

            if node_class is not None:
                try:
                    doc_summary = doc_summary_for(node_class)
                except Exception as e:
                    logger.opt(exception=True).warning(
                        f"Failed to read the summary of builtin node '{class_name}': {e}"
                    )
                    doc_summary = ""
                try:
                    derived_hparams = _derive_builtin_hparams(node_class)
                    hparams_declared = derived_hparams is not None
                    hparams = derived_hparams or ()
                except Exception as e:
                    logger.opt(exception=True).warning(
                        f"Failed to derive hparam specs for builtin node "
                        f"'{class_name}': {e}"
                    )
                    hparams = ()
                    hparams_declared = False
            else:
                doc_summary = ""
                hparams = ()
                hparams_declared = False

            nodes.append(
                cuvis_ai_pb2.NodeInfo(
                    class_name=class_name,
                    full_path=class_name,
                    source="builtin",
                    plugin_name="",
                    input_specs=input_specs,
                    output_specs=output_specs,
                    icon_svg=icon_svg,
                    category=category,
                    tags=tags,
                    doc_summary=doc_summary,
                    hparams=hparams,
                    hparams_declared=hparams_declared,
                )
            )

        # Plugin nodes via the static catalog. Plugins whose classes
        # are NEVER touched by this RPC.
        plugins_missing_metadata: list[str] = []
        for plugin_name, config in session.registered_plugins.items():
            try:
                entry = load_capabilities(config)
            except (ValueError, FileNotFoundError) as exc:
                logger.warning(
                    f"Failed to load capabilities for plugin '{plugin_name}': {exc}"
                )
                continue
            if entry is None:
                plugins_missing_metadata.append(plugin_name)
                continue
            for node_entry in entry.capabilities:
                if getattr(node_entry, "kind", "node") != "node":
                    continue  # data_module entries never appear in the node palette
                try:
                    nodes.append(_catalog_entry_to_node_info(node_entry, plugin_name))
                except Exception as exc:
                    logger.warning(
                        f"Skipping capability entry '{node_entry.class_name}' from "
                        f"plugin '{plugin_name}': {exc}"
                    )

        if plugins_missing_metadata:
            logger.warning(
                f"Plugins {sorted(plugins_missing_metadata)} provide no nodes — "
                "their nodes will not appear in the palette. Add node entries to "
                "the plugin manifest's 'capabilities:' list."
            )

        return cuvis_ai_pb2.ListAvailableNodesResponse(nodes=nodes)

    @staticmethod
    def _extract_port_specs(
        node_class: type,
    ) -> tuple[dict[str, cuvis_ai_pb2.PortSpec], dict[str, cuvis_ai_pb2.PortSpec]]:
        """Extract INPUT_SPECS and OUTPUT_SPECS from a node class as proto maps.

        Args:
            node_class: Node class to extract specs from

        Returns:
            Tuple of (input_specs_map, output_specs_map) as proto {port → PortSpec} maps
        """
        input_specs_map = {
            port_name: _convert_port_spec_to_proto(spec, port_name)
            for port_name, spec in getattr(node_class, "INPUT_SPECS", {}).items()
        }
        output_specs_map = {
            port_name: _convert_port_spec_to_proto(spec, port_name)
            for port_name, spec in getattr(node_class, "OUTPUT_SPECS", {}).items()
        }
        return input_specs_map, output_specs_map


__all__ = ["PluginService"]
