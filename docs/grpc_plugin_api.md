# gRPC Plugin Management API

This document describes the plugin-management RPCs exposed by the cuvis-ai-core gRPC server
(`CuvisAIService`). It covers how a client registers plugins, inspects the available node
catalog, and runs a pipeline that uses plugin nodes.

## Overview

The plugin API lets a client:

- **Register** plugins (Git or local) into a session as catalog metadata.
- **Inspect** the node palette — built-in nodes plus the static catalog of every registered plugin.
- **Run** a pipeline that references those plugins; the server materialises (clones, installs,
  imports) each plugin lazily, in an isolated per-pipeline environment.

### Register, then materialise

This is the central concept and the biggest difference from older versions:

1. `LoadPlugin` is **register-only**, and **singular**: one call registers exactly one plugin's
   catalog metadata in the session, so the client loops to register each plugin it needs. It parses
   and validates the manifest and records its metadata; it does **not** clone, install, or import
   anything. The response field is `registered_plugin` (the name registered, empty on failure), not
   "loaded".
2. A plugin is **materialised lazily** when `LoadPipeline` loads a pipeline whose top-level
   `plugins:` list references that plugin. The server resolves the pipeline's `plugins:` against the
   plugins the client registered (it does **not** scan a directory), composes an isolated
   environment containing exactly those plugins, installs them, and runs the pipeline there. So
   **`LoadPlugin` is a prerequisite of `LoadPipeline`**: a pipeline naming a plugin that was never
   registered fails with `FAILED_PRECONDITION`. **Install/import failures surface at `LoadPipeline`,
   not `LoadPlugin`.**
3. When the server runs with `CUVIS_PLUGINS_DIR`, `LoadPlugin` registers only a plugin whose
   manifest lies in that directory with the same source (repo and tag, or local path), and it
   registers the copy from disk. Any other manifest answers `PERMISSION_DENIED`. See
   [server_security.md](server_security.md).

This split keeps the server process clean: a plugin's dependencies are never installed into the
server's own environment, so conflicting plugin dependencies cannot corrupt the server.

### The inline node catalog

A plugin manifest's `capabilities:` list **is** the plugin's node catalog. Each node entry is a
fully-qualified `class_name` plus optional palette metadata (category, tags, icon, per-port specs,
doc summary). `ListAvailableNodes` serves this catalog **without importing any plugin code**, so the
palette is available before a plugin is ever installed. (A `kind: data_module` capability registers a
data module instead and never appears in the node palette.)

### Session isolation

Plugins are registered **per session**. A plugin registered in session A is not visible in
session B, and a session's registrations are dropped when it closes.

```
Session A                    Session B
  ├─ registers plugin X        ├─ registers plugin Y
  └─ builtin nodes             └─ builtin nodes
```

## Plugin configuration

Manifests are the Pydantic models in `cuvis_ai_schemas.plugin`. One file is one bare plugin
manifest: an explicit `name`, a source, and a `capabilities` list.

**Git plugin** — pinned to a Git **tag** (branches and commit hashes are intentionally not
supported, for reproducibility):

```python
from cuvis_ai_schemas.plugin import GitPluginSource

GitPluginSource(
    name="adaclip",                                                    # required, explicit
    repo="git@github.com:cubert-hyperspectral/cuvis-ai-adaclip.git",  # git@ or https://
    tag="v1.2.3",                                                      # tag only
    capabilities=[{"class_name": "cuvis_ai_adaclip.node.AdaCLIPDetector"}],
    package_name="cuvis-ai-adaclip",  # optional: real [project].name if it differs from the name
    extras=[],  # optional: pip extras of the package, installed whenever this manifest is in the plugin set
)
```

**Local plugin** — a filesystem path. Over gRPC the `path` must be **absolute**: the server runs
elsewhere and cannot resolve a client-relative path, so `LoadPlugin` rejects a relative local path.
(In-process loaders still resolve a relative path against the manifest file.)

```python
from cuvis_ai_schemas.plugin import LocalPluginSource

LocalPluginSource(
    name="my_plugin",
    path="/abs/path/to/my-plugin",
    capabilities=[{"class_name": "my_plugin.node.MyNode"}],
)
```

#### A package-source manifest is refused

A third manifest source, `PackagePluginSource` (cuvis-ai-schemas 0.15.0), names a package on a
package index (`package_name`, a pinned `version`, an `index` name) instead of a git repo or a
local path. This core has no step that installs a plugin from a package index yet, so `LoadPlugin`
refuses such a manifest with one plain message naming the plugin, the package and the index, before
it checks the server's plugins directory; the orchestrator's own source resolution refuses it the
same way if a package-source manifest ever reaches it by another path. A git or local manifest is
unaffected. `ListLoadedPlugins` and `GetPluginInfo` report a registered plugin's `PluginInfo.type`
as `"git"`, `"local"` or `"package"`.

**`capabilities` entries** are `PluginCapabilityEntry` objects, not bare strings. `class_name` (an
FQCN) is required; the rest are optional palette metadata:

```python
{
    "class_name": "my_plugin.node.MyNode",   # required, fully-qualified
    "category": "model",                      # NodeCategory value
    "tags": ["torch", "inference"],
    "icon_svg": "<svg ...></svg>",
    "input_specs":  {"data":   {"dtype": "float32", "shape": [-1, -1, -1, -1]}},
    "output_specs": {"scores": {"dtype": "float32", "shape": [-1, -1, -1, 1]}},
    "doc_summary": "One-line description for the palette.",
    "hparams": {
        "threshold": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0},
    },
}
```

`hparams` is one `HparamSpec` per constructor parameter the manifest declares; see
[Declaring a node's parameters](plugins.md#declaring-a-nodes-parameters-hparams) in the plugin
system docs for the field reference and how `scripts/emit_metadata.py` derives it. The empty
mapping `{}` is itself a declaration ("this node takes no parameters"); leaving the key out
entirely means no specs are published for the node.

## RPCs

All plugin RPCs live on `CuvisAIService`.

### LoadPlugin

Register **one** plugin as catalog metadata in a session. **No install, no import.** To register
several plugins, call `LoadPlugin` once per manifest (loop).

**Request / Response**

```protobuf
message LoadPluginRequest {
  string session_id = 1;
  PluginManifest manifest = 2;     // PluginManifest{ bytes config_bytes }
}

message LoadPluginResponse {
  string registered_plugin = 1;   // name registered as catalog metadata (empty on failure)
  string error = 2;               // validation / precondition message (empty on success)
}
```

`PluginManifest.config_bytes` is a **single** plugin manifest serialised as JSON
(`json.dumps(m.model_dump()).encode()`). A local plugin's `path` must be **absolute** — the server
cannot resolve a client-relative path, so a relative local path is rejected (reported in `error`).

**Python example**

```python
import json
from cuvis_ai_schemas.plugin import GitPluginSource

manifests = [
    GitPluginSource(
        name="adaclip",
        repo="git@github.com:cubert-hyperspectral/cuvis-ai-adaclip.git",
        tag="v1.2.3",
        capabilities=[{"class_name": "cuvis_ai_adaclip.node.AdaCLIPDetector"}],
    )
]

for m in manifests:
    response = client.LoadPlugin(
        cuvis_ai_pb2.LoadPluginRequest(
            session_id=session_id,
            manifest=cuvis_ai_pb2.PluginManifest(config_bytes=json.dumps(m.model_dump()).encode()),
        )
    )
    if response.registered_plugin:
        print(f"Registered: {response.registered_plugin}")
    else:
        print(f"Failed:     {response.error}")
```

**Behaviour**

- Validates the manifest (Pydantic). A validation failure or a relative local `path` is reported in
  `error` with an empty `registered_plugin`; structurally malformed `config_bytes` is an
  `INVALID_ARGUMENT` status.
- Records the plugin's catalog metadata in the session; tracked in `SessionState.registered_plugins`.
- Does **not** clone/install/import — that happens at `LoadPipeline` (see below), which resolves the
  pipeline's `plugins:` against exactly these registered plugins.

---

### ListLoadedPlugins

List the plugins registered in a session.

```protobuf
message ListLoadedPluginsResponse { repeated PluginInfo plugins = 1; }

message PluginInfo {
  string name = 1;
  string type = 2;               // "git", "local" or "package"
  string source = 3;             // repo URL, filesystem path, or index name (package plugins)
  string tag = 4;                    // Git tag (git plugins only)
  repeated string capabilities = 5;  // fully-qualified class names
}
```

```python
resp = client.ListLoadedPlugins(
    cuvis_ai_pb2.ListLoadedPluginsRequest(session_id=session_id)
)
for p in resp.plugins:
    print(f"{p.name} [{p.type}] {p.source} {p.tag} → {list(p.capabilities)}")
```

---

### GetPluginInfo

Get one registered plugin's info. Returns `NOT_FOUND` if it isn't registered in the session.

```protobuf
message GetPluginInfoRequest { string session_id = 1; string plugin_name = 2; }
message GetPluginInfoResponse { PluginInfo plugin = 1; }
```

---

### ListAvailableNodes

List every available node: built-in nodes plus each registered plugin's **inline catalog**. The
server never imports plugin code to answer this — plugin nodes come purely from the manifest's
`capabilities:` metadata. A plugin whose capabilities include no nodes contributes nothing to the
palette (and is logged).

```protobuf
message ListAvailableNodesResponse { repeated NodeInfo nodes = 1; }

message NodeInfo {
  string class_name = 1;                    // short display name
  string full_path  = 2;                    // fully-qualified class path
  string source     = 3;                    // "builtin", "plugin", or "custom"
  string plugin_name = 4;                   // set when source = "plugin"
  map<string, PortSpec> input_specs  = 5;   // one spec per input port
  map<string, PortSpec> output_specs = 6;   // one spec per output port
  bytes        icon_svg = 7;                // SVG payload (empty when none)
  NodeCategory category = 8;
  repeated NodeTag tags = 9;
  string doc_summary = 10;                  // first paragraph of the class's docstring
  repeated HparamSpec hparams = 11;         // one entry per constructor parameter
  NodeAvailability availability = 12;       // left UNSPECIFIED by this release (see note below)
  bool hparams_declared = 13;               // see "Reading hparams" below
}

message PortSpec {
  string name = 1;
  DType  dtype = 2;             // D_TYPE_UNSPECIFIED for generic / non-tensor ports
  repeated int64 shape = 3;     // -1 for dynamic dimensions
  bool   optional = 4;
  string description = 5;
  bool   variadic = 6;          // inputs only: accepts fan-in from multiple connections
}

message HparamSpec {
  string name = 1;
  string type = 2;                  // "int", "float", "bool", "str", "enum" or "json"
  bool   list = 3;                  // a repeated value of `type`
  string default_json = 4;          // JSON-encoded default; empty when there is none
  bool   required = 5;
  bool   nullable = 6;
  optional double min = 7;          // numeric types only
  optional double max = 8;
  repeated string choices_json = 9; // JSON-encoded choices, "enum" only
  string description = 10;
}
```

`NodeAvailability` (whether this host can install the node's plugin, relevant only to a package-source
plugin) is declared on the wire but left `UNSPECIFIED` by every node this release answers, since this
core has no install path for a package source yet (see
[A package-source manifest is refused](#a-package-source-manifest-is-refused) above).

```python
resp = client.ListAvailableNodes(
    cuvis_ai_pb2.ListAvailableNodesRequest(session_id=session_id)
)
for node in resp.nodes:
    where = "builtin" if node.source == "builtin" else f"plugin: {node.plugin_name}"
    print(f"  • {node.class_name} ({where}): {node.doc_summary}")
    if node.hparams_declared:
        for hp in node.hparams:
            print(f"      {hp.name}: {hp.type}")
    else:
        print("      (no hparam specs published for this node)")
```

#### Reading `hparams` and `hparams_declared`

`hparams_declared` is what tells "this node takes no parameters" apart from "no specs are
published for it" (`hparams` itself is empty in both cases, so a client must read the flag before
deciding whether to show a bare node or an unconfigurable one). It is `true` when:

- the node is builtin, and `cuvis_ai_core.utils.hparam_specs.derive_hparam_specs` described every
  parameter of its constructor (the derivation is cached per class; a class whose derivation
  fails, or leaves a parameter undescribed, is logged, still listed in the palette, and answered
  with `hparams_declared=false` and no specs); or
- the node is a plugin's, and its manifest's capability entry carries an `hparams` mapping,
  including an empty one (`hparams: {}`): a manifest written before this release, with no
  `hparams` key at all, answers `hparams_declared=false`.

Each `HparamSpec.default_json` and `choices_json` entry is standard JSON, so the original type
survives the round trip (a default written as `1.0` stays `1.0` and one written as `1` stays `1`,
whatever the parameter's `type` is; a string choice stays quoted): `json.loads(hp.default_json)`
recovers the Python value. An empty `default_json` means there is no value to decode: read it
together with `required`. With `required=true` the parameter has no default; with
`required=false` its default is `None` (the parameter is then `nullable`).

---

## Complete workflow

```python
import grpc
import json
from cuvis_ai_core.grpc.v1 import cuvis_ai_pb2, cuvis_ai_pb2_grpc
from cuvis_ai_schemas.plugin import GitPluginSource

# 1. Connect
channel = grpc.insecure_channel("localhost:50051")
client = cuvis_ai_pb2_grpc.CuvisAIServiceStub(channel)

# 2. Create a session
session_id = client.CreateSession(cuvis_ai_pb2.CreateSessionRequest()).session_id

# 3. Register plugins (metadata only — nothing is installed yet). One call per plugin.
manifests = [
    GitPluginSource(
        name="adaclip",
        repo="git@github.com:cubert-hyperspectral/cuvis-ai-adaclip.git",
        tag="v1.2.3",
        capabilities=[{"class_name": "cuvis_ai_adaclip.node.AdaCLIPDetector"}],
    )
]
for m in manifests:
    reg = client.LoadPlugin(
        cuvis_ai_pb2.LoadPluginRequest(
            session_id=session_id,
            manifest=cuvis_ai_pb2.PluginManifest(config_bytes=json.dumps(m.model_dump()).encode()),
        )
    )
    print(f"Registered: {reg.registered_plugin}")

# 4. (Optional) inspect the palette — served from the inline catalog, no plugin import
nodes = client.ListAvailableNodes(
    cuvis_ai_pb2.ListAvailableNodesRequest(session_id=session_id)
).nodes

# 5. Load a pipeline that declares the plugin by bare name.
#    The plugin is materialised HERE (compose env → install → import).
#    Install/import errors surface as a LoadPipeline failure.
pipeline_yaml = """
metadata:
  name: Detection Pipeline
plugins:
  - adaclip          # bare name → resolves to the registered "adaclip" plugin
nodes:
  - name: detector
    class_name: cuvis_ai_adaclip.node.AdaCLIPDetector
    hparams: {}
connections: []
"""
loaded = client.LoadPipeline(
    cuvis_ai_pb2.LoadPipelineRequest(
        session_id=session_id,
        config=cuvis_ai_pb2.PipelineConfig(config_bytes=pipeline_yaml.encode()),
    )
)

# 6. Run inference … (see the inference API)

# 7. Close the session (drops the session's plugin registrations)
client.CloseSession(cuvis_ai_pb2.CloseSessionRequest(session_id=session_id))
```

## Error handling

`LoadPlugin` reports only **manifest/validation/precondition** failures, per call, in its `error`
field (with an empty `registered_plugin`):

| Failure | Example |
|---|---|
| Bad repo URL | `Invalid repo URL '…'. Must start with 'git@', 'https://', or 'http://'` |
| Branch/commit instead of tag | git plugins accept a **tag** only |
| Non-FQCN class path | `Invalid class path 'MyNode'. Must be fully-qualified` |
| Empty `capabilities` | a plugin must declare at least one capability |
| Missing / non-identifier `name` | every manifest needs an explicit `name` (a valid identifier) |
| Relative local `path` | a local plugin's `path` must be absolute over gRPC |
| Package-source manifest | `this core cannot install a plugin from a package index yet (package '...' on index '...')` |

**Install/import failures happen later, at `LoadPipeline`** — when the declaring pipeline triggers
materialisation. Examples: clone failure, dependency resolution failure, `ModuleNotFoundError`
inside the composed environment. A pipeline that names a plugin which was never registered fails
`LoadPipeline` with `FAILED_PRECONDITION` (call `LoadPlugin` for it first). None of these surface in
`LoadPlugin.error`.

**A child runtime that dies mid-run** (out of memory, a native crash in a plugin or torch, an
external kill) fails the in-flight `Train` / `Inference` / pipeline RPC with `INTERNAL` and details
`child runtime exited unexpectedly (exit code N): <tail of the child's stderr log>` — not with the
raw transport error. The dead handle stays attached to the session; re-issue `LoadPipeline` or
`RestoreTrainRun` to spawn a fresh child, or close the session. On session close, a child that
exited on its own with a nonzero code has its `child.stdout.log` / `child.stderr.log` preserved
under `<cache root>/.crash_logs/<timestamp>-<session-id>/` (`<timestamp>-2-<session-id>/` and so on
for another child of the session that died in the same second; override the location with
`CUVIS_RUNTIME_CRASH_DIR`; the store keeps the newest five crashes) together with a
`crash_info.txt` naming the exit code and whether every log was copied whole — the session's scratch tree itself is still deleted.

**A pipeline whose plugins the session's child was not composed for replaces the child.** A
`LoadPipeline` (or `RestoreTrainRun`) whose plugins are a subset of the child's, manifest for
manifest (same source, same `package_name`, same manifest-level `extras`), and whose data module is
none or the one the env was composed with reuses the warm child; anything else composes the new env
first, stops the old child, then spawns the replacement.
A switch across plugin families therefore costs a compose (cache hit about a second, cold build
minutes) plus a child start. Loads on one session run one at a time.

**Status codes the orchestrator answers itself.** A request that still reaches a child the server
stopped (a pipeline switch replaced it, or the session closed), or that finds no child while a
`LoadPipeline` is replacing it, is answered `ABORTED` with details saying so: repeat the request,
it lands on the session's current runtime (or on `NOT_FOUND` once the session is gone). A request
with no child and no load in flight stays `FAILED_PRECONDITION` (load a pipeline first). Compose
and spawn failures (uv or git failing, a plugin source that does not resolve, a child that exits
before reporting its endpoint or refuses `InitializeSession`) fail `LoadPipeline` /
`RestoreTrainRun` with `FAILED_PRECONDITION` and the cause; a fresh session would fail the same
way, so show the message once instead of retrying. A compose failure leaves the previous child
and its pipeline serving. A session closed while its child was being prepared answers `NOT_FOUND`.

## Best practices

- **Pin Git plugins by tag.** Branches/commits are not supported; a tag is reproducible.
- **Keep the manifest `capabilities:` catalog accurate.** It drives both the palette
  (`ListAvailableNodes`) and the install/import target — a stale catalog yields a wrong palette.
- **Reference plugins by bare name** in the pipeline's top-level `plugins:` list; each name must
  match a registered plugin (or a manifest in the server's plugins directory).
- **Close sessions** to release their plugin registrations.

## See also

- [gRPC API Overview](../README.md#grpc-api)
- Manifest/capability schemas: `cuvis_ai_schemas.plugin` (`GitPluginSource`, `LocalPluginSource`,
  `PluginManifest`, `PluginCapabilityEntry`, `PluginCapabilities`, `NodePortSpec`).
