# NodeRegistry Plugin System

The plugin system lets teams extend cuvis-ai with external nodes (and data modules) shipped in
their own packages, without modifying the core or node libraries. A plugin is a pip-installable
Python package plus a **bare manifest** that declares what it provides.

## Concepts

### One file, one plugin

A plugin manifest is a single YAML file describing exactly one plugin: an explicit `name`, a source
(a local `path` or a git `repo` + `tag`), and a `capabilities` list. There is no multi-plugin
wrapper. A directory of these files (the "plugins directory") is the catalog.

```yaml
# configs/plugins/adaclip.yaml  (git source)
name: adaclip                       # required, explicit; never derived from the filename
repo: "git@github.com:cubert-hyperspectral/cuvis-ai-adaclip.git"   # git@ or https://
tag: "v1.2.3"                       # tag only — branches and commit hashes are not supported
package_name: "cuvis-ai-adaclip"    # optional: real [project].name when it differs from `name`
capabilities:
  - class_name: cuvis_ai_adaclip.node.AdaCLIPDetector   # FQCN; optional palette metadata may follow
```

```yaml
# configs/plugins/my_plugin.yaml  (local source, for development)
name: my_plugin
path: "../my-plugin"                # absolute, or relative to this manifest file
capabilities:
  - class_name: my_plugin.node.MyNode
```

Each `capabilities` entry is a `PluginCapabilityEntry`: `class_name` (an FQCN) is required; the rest
is optional palette metadata (`category`, `tags`, `icon_svg`, `input_specs`, `output_specs`,
`doc_summary`, `hparams`). A `kind: data_module` entry instead registers a data module (it carries
`data_module_name` + pip `extras` and never appears in the node palette). A manifest may also
carry its own top-level `extras` (see [Optional heavy dependencies](#optional-heavy-dependencies)).

### Declaring a node's parameters (`hparams`)

A capability entry's `hparams` mapping describes the node's constructor: one `HparamSpec` per
parameter, keyed by name.

```yaml
capabilities:
  - class_name: cuvis_ai_adaclip.node.AdaCLIPDetector
    hparams:
      threshold:
        type: float
        default: 0.5
        min: 0.0
        max: 1.0
        description: Anomaly score cutoff.
      device:
        type: str
        default: cuda
        description: Torch device string.
```

An `HparamSpec` carries `type` (`int`, `float`, `bool`, `str`, `enum` or `json`), `list` (a
repeated value of that type), `default`, `required`, `nullable`, `min`/`max` (numeric types),
`choices` (`enum` only: strings or numbers) and `description`. The empty mapping `hparams: {}` is
itself a declaration ("this node takes no parameters"), distinct from leaving `hparams` out
entirely, which means no specs have been published for the node at all. A manifest whose source
names a package index (`PackagePluginSource`) must declare `hparams` on every node entry, even as
`{}`; a git or local manifest may still omit it.

`scripts/emit_metadata.py` derives this mapping from the node's own constructor: parameter types
from the signature's annotations (`int`, `float`, `bool`, `str`, `Path`, an `Enum`, a
`Literal[...]` of strings or numbers, a list/sequence/tuple of one of those, or `Any`/anything
else as `json`), defaults converted to JSON-safe values (an enum member to its value, a `Path` to
text with forward slashes on every platform, a tuple to a list), and a description taken from the
class's or the `__init__` method's own
docstring (a numpy-style `Parameters` section, `Attributes` where there is none, or a Google-style
`Args:` section): the first paragraph of the parameter's entry, on one line. A parameter whose annotation admits `None` (`X | None`, `Any`, a union with a
member that does) is `nullable`. A parameter whose annotation and default contradict each other
(`threshold: int = 0.5`) is published as `json`: neither the annotated type nor a guessed one would
be true. A
node has to accept its own defaults in that JSON form, since it is the form a pipeline YAML carries:
a constructor that needs the enum member, the `Path` or the tuple itself converts the value it is
given. A parameter whose type cannot be turned into any of the above, not even `json`, is printed
as "not described" when the tool runs, and so is a positional-only parameter, which a pipeline
cannot set by name. A node with such a parameter gets no `hparams` at all: a mapping that left
it out would read as the node's whole set. List the parameter in `HPARAM_EXCLUDE` when it is not
meant to be set; see [Keeping the catalog accurate](#keeping-the-catalog-accurate).

A node class narrows what gets derived with two class attributes:

```python
class MyNode(Node):
    HPARAM_EXCLUDE = {"internal_flag"}          # never offered as an hparam, even if inherited
    HPARAM_SPECS = {
        "backend": {"choices": ["cuvis", "onnx"]},   # promotes a str/int/float parameter to enum
        "threshold": {"min": 0.0, "max": 1.0, "description": "Anomaly score cutoff."},
    }
```

`HPARAM_EXCLUDE` is a set of parameter names (the class's own or an inherited one) to leave out of
`hparams` entirely. `HPARAM_SPECS` refines the derived spec of a parameter the constructor already
offers: `description`, `min`, `max` and `choices` override the derived value; `choices` on a
`str`/`int`/`float` parameter promotes it to `enum`. Both are read when deriving specs for a
builtin node (the gRPC catalog) and for a plugin node (`emit_metadata.py`). A name in either
attribute that no constructor of the class's chain takes is an error, so a misspelt name does not
pass unnoticed. So is an `HPARAM_SPECS` entry that does not fit its parameter (a `min` above the
parameter's default, `choices` that leave the default out, or a choice the parameter does not
take, such as a string for an `int`) and a declaration of another shape:
`HPARAM_SPECS` is a mapping from a parameter name to a mapping of those four fields, and
`HPARAM_EXCLUDE` a set, list or tuple of names. `HPARAM_EXCLUDE` cannot name a parameter without a
default: a node is built from keywords, so a required parameter has to stay on offer (one that a
subclass supplies in its base call is not on offer in the first place). An `HPARAM_SPECS` entry for
a parameter that is excluded, or that a class in front of it binds in its base call, has no effect.

A parameter of a base class is offered only when a caller can set it. The derivation reads that
from the `super().__init__(...)` calls of each constructor in front of it (also written
`super(MyNode, self).__init__(...)`), with keyword arguments and `**kwargs`. The constructor's own
`*args` may be passed on as well; they are empty, since a node is built from keywords.

- Offered: every such call passes `**kwargs` on and leaves the parameter unbound. This is the usual
  `super().__init__(..., **kwargs)`.
- Left out: every such call binds the parameter itself, by keyword or in a mapping literal written
  out flat in the call (`**{"a": 1}`; passing it a second time would fail), or keeps `**kwargs` to
  itself.
- Reported: everything else. The derivation never guesses, so such a parameter is not offered and
  is printed as "not described", and `--strict` fails on it. That covers:
    - every other way to reach a base constructor: `Base.__init__(self, ...)`, `super` anchored on
      another class, a positional argument, a constructor kept under another name or named in a
      string such as `getattr(super(), "__init__")`, a call through a variable named `__init__`
      (`__init__ = Base.__init__` outside the class), and any mention of an `__init__` inside a
      function or class defined in the constructor (its default values included);
    - a mapping unpacked into the call that is no flat literal: a name, a call such as
      `dict(a=1)`, or a mapping with another one spread inside, where the order decides which key
      wins;
    - a constructor in which `super`, the receiver or the constructor's own `*args` do not mean
      what they say: it binds one of them anew (an assignment, a `match` capture, an import, a
      `nonlocal` in a function inside it), it takes a parameter named `super`, or its module or
      an enclosing function defines a `super` of its own;
    - a constructor borrowed from another class (`__init__ = Base.__init__`): its `super()`
      starts behind the class it was written in;
    - a base parameter that has the name of a receiver in front of it (`self`): the keyword is
      taken for that receiver and never arrives;
    - two calls that disagree (one in each branch of an `if`), a constructor without a base call,
      and a constructor whose source cannot be read.

Four things the text of a constructor does not show, and the derivation therefore neither derives
nor reports:

- A change to `**kwargs` before they are passed on (`kwargs.pop(...)`, a new value for the name, a
  helper that edits them).
  A parameter removed that way is still offered; list it in `HPARAM_EXCLUDE`.
- A base constructor reached without the name `__init__` in the constructor's own text: from a
  helper function, or through a variable set outside the constructor. What such a call binds is
  still offered; list it in `HPARAM_EXCLUDE`.
- A parameter that is not in the signature: one taken out of `**kwargs` by hand, or one behind a
  decorator that does not keep the signature (`functools.wraps` keeps it). It is not offered; put
  it in the signature.
- A `__new__` or a metaclass that takes or changes the arguments. The derivation reads `__init__`
  only.

`HPARAM_EXCLUDE` also silences a report for a parameter that is not meant to be set, as long as
that parameter has a default. With that the class vouches that its constructor supplies the
parameter itself; the derivation cannot check it. A required parameter stays reported even when
it is excluded: a node built from the specs could never pass it. When a nearer class declares the
same name, its declaration is the one a caller reaches and the one that counts: a subclass that
gives a required base parameter a default and excludes it gets no report. A constructor that is
no plain method (a static or class method, a callable object, a `functools.partial`, or something without a
signature such as a `functools.partialmethod`) cannot be read at all: the derivation fails for that
class.

The `capabilities` list **is** the plugin's node catalog: the server enumerates it for the node
palette without importing any plugin code.

### Optional heavy dependencies

A node plugin with an optional backend keeps the heavy package behind a pip extra of its own
`pyproject.toml` (`[project.optional-dependencies]`) and lets a manifest request it:

```yaml
# configs/plugins/rfdetr_seg_trt.yaml  (a second manifest of the same package)
name: rfdetr_seg_trt
repo: "https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git"
tag: "v0.5.1"
package_name: "cuvis-ai-rfdetr"       # the same package as the plain `rfdetr` manifest
extras: [tensorrt]                    # installed whenever this manifest is in a pipeline's plugin set
capabilities:
  - class_name: cuvis_ai_rfdetr.node.rfdetr_segmenter.RFDETRSegmenter
```

The rules:

- A manifest's `extras` are installed whenever that manifest is in the pipeline's plugin set, united
  with the selected data module's extras (a `kind: data_module` entry's `extras` apply only to the run
  that selects that module). Names are PEP 508 extras, normalised per PEP 685 (`Tensor_RT` is
  `tensor-rt`); a duplicate after normalisation is rejected by the schema.
- Manifests that install one package (the same canonical `package_name`, the same repo and tag or the
  same path) merge into one requirement, `cuvis-ai-rfdetr[tensorrt]`. The same package from two
  different sources fails the compose with `FAILED_PRECONDITION` naming both manifests.
- A pipeline that needs the backend lists **both** manifests, `plugins: [rfdetr, rfdetr_seg_trt]`.
  Warm-child reuse compares manifest names: a child composed for both serves a plain `[rfdetr]`
  pipeline, a child composed for the variant alone does not. Keep the variant manifest minimal (only
  the node that needs the backend), so the plain manifest stays the one every pipeline lists.
- An extra the package does not declare fails the compose right after `uv lock` (uv itself only warns),
  with the extras the package declares:
  `Plugin 'rfdetr_seg_trt' requests extra 'tensort' that package 'cuvis-ai-rfdetr' (...) does not declare (the lock resolved its extras tensorrt, train)`.
- A git manifest that names a package other than its `name` needs `package_name`, or uv's metadata
  check fails with `Package metadata name ... does not match given name`.

To see what a pipeline will install before any compose, run the dry run: `uv run provision
--pipeline-path <pipeline.yaml> --plugins-dir configs/plugins` prints one spec per package, extras
included (`cuvis-ai-rfdetr[tensorrt] @ git+https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git@v0.5.1`).
The server logs the same merged requirement when it composes (`Composing for cuvis-ai-rfdetr[tensorrt]`),
and the composed entry's `env_desc.md` records the plugin set.

### TensorRT backends

A node that runs its network through TensorRT builds the engine on the machine itself, in
`Node.prepare_inference()` (the loaders call it once the device and the weights are final), with the
helpers in `cuvis_ai_core.utils.trt_engine`. The plugin keeps the ONNX export and its own file name
parts; the rules come from core:

```python
from cuvis_ai_core.utils import trt_engine as te

trt = te.import_tensorrt("MyNode backend='tensorrt'")       # lazy: core has no TensorRT dependency
fp = te.file_fingerprint(checkpoint)                         # or te.tensor_fingerprint(state_dict, extra)
name = te.engine_file_name("fp16", f"r{resolution}", trt=trt)
loc = te.engine_location(name, "myplugin", fp, preferred_dir=f"{checkpoint}.trt")
expected = {"checkpoint_md5": te.cached_file_md5(checkpoint)}  # checked again under the lock
path = te.find_engine(loc, expected) or te.build_engine_once(
    loc, name, build=export_and_compile, command="python -m my_plugin.trt_engine build ...",
    expected=expected)
engine = te.TensorRTEngine(path, "cuda")
```

- An engine folder is keyed by a fingerprint of the weights. A build goes to the node's preferred
  folder (next to a checkpoint, an explicit `engine_dir`) and, when that is not writable, to
  `<model cache>/trt_engines/<plugin>/<fingerprint>/` (`$CUVIS_MODEL_CACHE_DIR`, which a CuvisNEXT child
  keeps across runs; `$CUVIS_AI_TRT_ENGINE_DIR` overrides the root). Flat folders of earlier releases
  and `~/.cache/cuvis-ai/tensorrt/<plugin>` are still searched.
- One file lock per engine: concurrent loads build it once. The engine and its JSON build record are
  written under temporary names and moved into place, the record first. A failed build raises one
  error that names the manual build command; an engine whose record names other weights is refused.
- `te.build_serialized_network(onnx_path, fp16=..., tf32=...)` compiles an ONNX file; `fp16` needs
  TensorRT 10 (TensorRT 11 dropped the builder flag).

### Register, then materialise

Registering a plugin records its manifest as catalog metadata. It does **not** clone, install, or
import anything. A plugin is materialised lazily — cloned/installed/imported into an isolated
per-pipeline environment — only when a pipeline that references it is loaded. This keeps the server
process clean: plugin dependencies never land in the server's own environment.

## Manifest schemas

The Pydantic models live in `cuvis_ai_schemas.plugin`:

```python
from cuvis_ai_schemas.plugin import (
    GitPluginSource,         # a git-sourced plugin manifest (repo + tag)
    LocalPluginSource,       # a local-path-sourced plugin manifest
    PluginManifest,          # the union: GitPluginSource | LocalPluginSource
    PluginCapabilityEntry,   # one capability (a node or a data module)
    PluginCapabilities,      # install-stripped capability set for the palette
    NodePortSpec,            # serialized port spec
    load_plugin_manifest,    # load one bare manifest file (resolves a local path)
    parse_plugin_manifest,   # validate an in-memory dict
    write_plugin_manifest,   # write a bare manifest file
)
```

The git/local variants are named for the plugin **source** (where it comes from), not a
kind of manifest. The directory scan + cross-directory duplicate-name guard lives in
`cuvis-ai-core` (`plugin_resolver._build_catalog`), not in schemas.

## In-process use (CLI, notebooks)

For an in-process pipeline, register plugins into a `NodeRegistry` instance. The plugin package must
already be importable in the active environment (an editable `[tool.uv.sources]` entry in dev, the
`provision` helper, or `uv pip install`). This path never clones or installs.

```python
from cuvis_ai_core.utils.node_registry import NodeRegistry

registry = NodeRegistry()

# Register one bare manifest (one plugin) by path.
registry.register_plugin("configs/plugins/adaclip.yaml")
```

A plugin whose package is not installed raises a guided `ModuleNotFoundError` pointing at the
`provision` command:

```bash
uv run provision --pipeline-path <pipeline.yaml> --plugins-dir configs/plugins --apply
```

## Pipelines reference plugins by name

A pipeline declares the plugins it needs by **bare name** in a top-level `plugins:` list; each name
resolves to a manifest in the plugins directory.

```yaml
plugins:
  - adaclip
  - cuvis_ai_builtin
nodes:
  - name: detector
    class_name: cuvis_ai_adaclip.node.AdaCLIPDetector
    hparams: {}
connections: []
```

Load it against a plugins directory:

```bash
uv run restore-pipeline --pipeline-path pipeline.yaml --plugins-dir configs/plugins
```

If a pipeline omits the mandatory `plugins:` field, `restore-pipeline` fails with a fix-it hint that
points at `suggest-plugins-fix`, which proposes the field from the plugins directory.

## gRPC

Over gRPC the same model applies, with the client owning the catalog: `LoadPlugin` registers **one**
manifest as session catalog metadata (its `config_bytes` is a single bare manifest), so the client
loops to register each plugin its pipeline needs. `LoadPipeline` then resolves the pipeline's
`plugins:` against that client-pushed catalog (the server never scans a directory) and materialises
them — a pipeline naming an unregistered plugin fails with `FAILED_PRECONDITION`. See
[gRPC Plugin Management API](grpc_plugin_api.md) for the RPCs, message shapes, and a complete client
workflow.

### Environment knobs

The server composes one venv per plugin set (`uv lock`, `uv venv --relocatable`, then `uv sync`,
under the run cache `~/.cuvis_runs/<digest>`) and spawns the runtime from it. The venv is
built in a temporary folder and renamed on publish; being relocatable, its console scripts find
their python relative to themselves and keep working after the rename. The deadlines, each read at
call time:

| variable | default | bounds |
|---|---|---|
| `CUVIS_UV_TIMEOUT_SECONDS` | 1500 | each `uv lock`, `uv venv` and `uv sync`; a backstop, since uv's own 30 s read timeout fails a stalled transfer first |
| `CUVIS_RUNTIME_ENDPOINT_TIMEOUT_SECONDS` | 600 | the child's imports until it writes its endpoint file; a child that exits is reported at once |
| `CUVIS_RUNTIME_HEALTH_TIMEOUT_SECONDS` | 120 | the child's health check once it listens |

One `LoadPipeline` or `RestoreTrainRun` can therefore run for lock + venv + sync + endpoint +
health (5220 s) before the server gives up; `uv venv` takes a second when the interpreter is
installed and otherwise downloads it, which `uv sync` did before; a client deadline below that reports a slow but healthy
compose as a timeout. The run cache is bounded by `CUVIS_RUN_CACHE_MAX_ENTRIES` (10),
`CUVIS_RUN_CACHE_MAX_AGE_DAYS` (30) and the hot floor `CUVIS_RUN_CACHE_MIN_IDLE_SECONDS` (3600).
The eviction pass that a publish calls for runs on the deleter thread once the child is up, at a
low I/O priority, so its deletes and the `uv cache prune` behind them do not slow the child's first
imports; the server repeats the pass hourly. A cache hit checks that the entry's python and the
interpreter named in its `pyvenv.cfg` still exist and that the `pyvenv.cfg` says `relocatable =
true`, and rebuilds the entry otherwise (an uninstall or an interpreter upgrade removes the uv store
a composed venv borrows from); a fresh build that fails the same check is not published. The
composer pins `UV_PROJECT_ENVIRONMENT` to the entry's own `.venv` for its uv calls, so a value the
server inherits cannot send the install elsewhere. On Linux the relocatable launchers start through
`/bin/sh` and call `dirname` and `realpath`, so those (coreutils) must be on the runtime's PATH.

## Keeping the catalog accurate

A node entry's palette metadata (category, tags, icon, port specs, doc summary, `hparams`) is
regenerated from the live node classes by `scripts/emit_metadata.py`:

```bash
uv run python -m scripts.emit_metadata --manifest configs/plugins/adaclip.yaml
uv run python -m scripts.emit_metadata --manifest configs/plugins/adaclip.yaml --check   # CI drift guard
uv run python -m scripts.emit_metadata --manifest configs/plugins/adaclip.yaml --check --strict
```

`--check` exits non-zero when the committed metadata, `hparams` included, has drifted from the live
specs. It reads the committed manifest the way the runtime does (PyYAML, YAML 1.1), and the tool
writes text such a reader would take for a boolean or a number (`off`, `no`, `1:20`) in quotes.
By default a node class that cannot be imported or derived is skipped with a warning, and a node
with a parameter that cannot be described as an `HparamSpec` is written without `hparams` (it
then reads as "no specs published"), in both write and `--check` mode. `--strict` turns either
into a hard failure instead, naming the class and, for
an undescribable parameter, the parameter too: use it in release CI once every plugin's node
classes are expected to fully introspect. A manifest whose node classes all fail to import is
refused in either mode, since nothing would be left to write or to compare. So is a class whose
`HPARAM_SPECS` or `HPARAM_EXCLUDE` is wrong (a name its constructors do not take, an entry that
does not fit its parameter): that is a mistake in the class, not a missing dependency. The tool
also never writes a manifest its own loader would refuse: a package-source manifest, which has
to declare `hparams` for every node, fails the run and stays as it was when one of its nodes
cannot be described in full. `data_module` entries
carry no palette metadata and are left untouched.

## See also

- [gRPC Plugin Management API](grpc_plugin_api.md)
- Manifest/capability schemas: `cuvis_ai_schemas.plugin`
