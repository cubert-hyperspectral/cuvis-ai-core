# cuvis-ai-core

The **framework** underneath Cuvis.AI. Provides the `Node` base class and typed port system,
the pipeline graph builder/executor, the plugin loader, serialization & restore, a
PyTorch-Lightning training stack, and a gRPC server with 10+ services. The server is a thin
orchestrator that never imports plugin modules — each run composes its own venv.

## Part of the Cuvis.AI ecosystem

`cuvis-ai-schemas` (contracts) → **`cuvis-ai-core`** (this repo) → `cuvis-ai` (node library
+ CLIs) → plugins. `cuvis-ai-agentic-skills` = Claude Code plugin; `dev-docs` = internal
ticket docs. This package depends on `cuvis-ai-schemas`.

Terms: the framework's words are defined once in cuvis-ai's
[GLOSSARY.md](https://github.com/cubert-hyperspectral/cuvis-ai/blob/main/GLOSSARY.md); prose, docs and new
names use them.

## Layout

- `cuvis_ai_core/node/` — `Node` base class (`nn.Module` + ABC + Serializable).
- `cuvis_ai_core/pipeline/` — pipeline graph construction & execution.
- `cuvis_ai_core/orchestrator/` + `run_runtime/` — per-run child-env venv composition, cache,
  and the runtime that executes a pipeline/trainrun in that env.
- `cuvis_ai_core/training/` — Lightning datamodules, `GradientTrainer`, `StatisticalTrainer`, `Predictor`.
- `cuvis_ai_core/grpc/` — gRPC service implementations + session management.
- `cuvis_ai_core/deciders/`, `data/`, `utils/` — decision nodes, dataset loaders, restore/plugin CLIs.

## Build & test

- Install (dev): `uv sync --all-extras --dev`. Use `uv`, never bare `pip`.
- Tests: `uv run pytest`; coverage `uv run pytest --cov=cuvis_ai_core --cov-report=term-missing`.
- Markers: `unit`, `integration`, `grpc`, `pipeline`, `slow`, `gpu`, `stress`, `requires_data`.
- CLI entry points: `restore-pipeline`, `restore-trainrun`, `dataset`, `suggest-plugins-fix`.
- **Test data:** the data-backed tests (training round-trips, `test_config_preservation`)
  expect the Lentils session at `data/Lentils/Lentils_000.cu3s`. Fetch it with
  `uv run dataset download Lentils` (lands in `./data/Lentils/`); `uv run dataset list`
  shows the full registry. Without it those tests fail/skip on the missing file — an env
  gap, not a regression.

## Key abstractions

- `cuvis_ai_core.node.Node` — subclasses declare `INPUT_SPECS`/`OUTPUT_SPECS` as class dicts
  of `PortSpec` (from `cuvis_ai_schemas.pipeline`); `super().__init__(**params, **kwargs)` last.
- `cuvis_ai_core.utils.node_registry.NodeRegistry` — loads built-in + plugin nodes.
- gRPC surface is **session-based**: LoadPipeline / Inference / Train / RestoreTrainRun /
  CloseSession. **Read the service files before reasoning about RPC names** — don't trust
  doc-named RPCs without confirming they exist.
- **Two plugin-loading paths.** Production is the gRPC orchestrator: the server never
  imports plugins; each run composes a per-run venv with the plugins pre-installed and a
  child runtime imports them with no `sys.path` mutation. The `restore-pipeline` /
  `restore-trainrun` CLIs are the **developer inner-loop**: they eager-load plugins into the
  *current* venv (`uv pip install` + `sys.path` + `NodeRegistry.load_plugins`). Keep the CLI
  path — no env compose, no child spawn, no gRPC; it picks up an editable plugin's working
  tree immediately, is debuggable in one process, and the agentic-skills tooling shells out
  to it. It is explicitly **not** the production path.

## Conventions

- ruff line length **88**; interrogate docstring coverage **80%**; `.githooks` pre-commit runs
  `ruff format` + `ruff check --fix`.
- `register_buffer` is only for fitted statistical state; pretrained network weights stay as
  `nn.Module` params with `requires_grad_(False)`.
- New node classes omit the `Node` suffix (e.g. `SpectralAngleMapper`, not `SpectralAngleMapperNode`).
- No Jira IDs / "Phase N" / migration tags in shipped code, comments, or docstrings.
- No Claude/AI mentions or `Co-Authored-By` trailers in commit messages.

<!-- codegraph:start -->
## Code graph (codegraph)

This repo is indexed locally with [codegraph](https://github.com/colbymchenry/codegraph) (MIT). The
index lives in `.codegraph/` inside each checkout, and git ignores it.

Setup, once per machine:

- `npm i -g @colbymchenry/codegraph@1.6.7`
- set `DO_NOT_TRACK=1` as a user environment variable, so codegraph sends no telemetry
- register `codegraph serve --mcp --no-telemetry` as an MCP server named `codegraph` in your MCP
  client, with `DO_NOT_TRACK=1` and `CODEGRAPH_MCP_TOOLS=explore,node,search,callers,impact` in its
  environment (without that list the server offers only `codegraph_explore`)
- in each checkout or worktree: `codegraph init --local-only`

Use it like this:

- Before editing a function, class or method, run `codegraph impact <symbol>` (MCP tool
  `codegraph_impact`) and look at its dependents. Before a commit, do the same for the symbols your
  diff touches.
- The MCP server keeps the index of its own checkout fresh. Before a CLI query, or an MCP query on
  another checkout, run `codegraph sync` in that checkout.
- `codegraph callers <symbol>` lists the call sites. Renames go through it plus a text search;
  codegraph has no rename tool.
- `codegraph explore "<question>"` answers questions about how a part of the code works.
- codegraph does not see QML usage, gRPC calls between repos, or class names written as strings in
  YAML pipelines and manifests. Use grep for those.
- Zero callers does not prove a symbol is unused. Confirm with grep before deleting anything.
- Without codegraph installed, do the same checks with grep.
<!-- codegraph:end -->
