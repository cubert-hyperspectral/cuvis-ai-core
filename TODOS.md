# TODOs

## Nodes outside torch report no FLOPs

- **What:** A node can declare its own FLOP count per forward (a method or attribute the
  profiler reads instead of counting), for TensorRT and ONNX engines, numpy or OpenCV code and
  compiled kernels that the counting mode does not see.
- **Why:** The profiler counts only the torch ops it sees on a node's first forward, so an
  engine-backed node (a TensorRT span, an ONNX export) shows 0 GFLOP although it does the
  heaviest work of the pipeline.
- **Pros:** The GFLOP column means the same thing for every node, and GFLOP/s compares an
  engine with its torch original.
- **Cons:** A node author has to keep the declared count in step with the model; a wrong
  number reads like a measured one.
- **Context:** `cuvis_ai_core/pipeline/profiling.py` (`NodeFlopCounter`, `FlopClaim`) and the
  claim in `CuvisPipeline.forward`; the count travels in `NodeProfilingStats.flops_per_call`.
- **Depends on / blocked by:** nothing.

## The `dataset` CLI still stops at the first failed download

- **What:** `download-model download NAME...` continues past a failed name and reports the
  failures together at the end (exit 1, `error: <n> of <m> failed: ...`); the `dataset` CLI keeps
  the old shape and aborts at the first `ModelDownloadError`.
- **Why:** The two CLIs follow different rules for the same situation, and a script that drives
  both has to handle both.
- **Pros:** One contract; a connection blip on one dataset no longer costs the ones after it.
- **Cons:** A second consumer check: CUVIS.NEXT reads the dataset CLI's events and exit code too.
- **Context:** `cuvis_ai_core/data/_model_weights_cli.py` (the `download` loop, `_download_rows`
  and the summary line) is the shape to copy; the `--json` rows reuse the `reason` field.
- **Depends on / blocked by:** nothing.

## cuvis-ai-sam3 and cuvis-ai-adaclip declare huggingface_hub without a floor

- **What:** Both plugins import `huggingface_hub` and declare it without a version floor, so an
  environment that resolves them alone can land on 1.0 to 1.26, whose retry on a closed client
  reports a refused or reset connection as `Cannot send a request, as the client has been closed`
  (fixed upstream in 1.27.0; this package's `hf` extra requires `huggingface-hub>=1.27.0,<3`).
  cuvis-ai declares `huggingface-hub>=1.12.0`, also below the fix.
- **Why:** Nothing carries core's floor to them: a composed child environment pins plain
  `cuvis-ai-core` without the `hf` extra, and a plugin installed on its own (a notebook, the
  plugin's own tests) never sees it.
- **Pros:** One floor everywhere, and the dependency audit sees it.
- **Cons:** Two small plugin releases and a cuvis-ai floor bump.
- **Context:** the `pyproject.toml` dependencies of `cuvis-ai-sam3`, `cuvis-ai-adaclip` and
  `cuvis-ai`; `audit-plugin-deps --check plugins` is where a missing floor would show.
- **Depends on / blocked by:** nothing.

## A run-cache eviction whose delete fails keeps a whole venv on disk for at least six hours

- **What:** `evict_run_cache` renames the entry to `<digest>.evicting.<ts>.<tag>` and deletes it
  on the deleter thread; when a file inside is locked (a child that has not exited, an
  antivirus scan) the delete stops and the renamed directory stays, `.venv` and all.
  `_sweep_failed_dirs` does queue such remnants again, but only from a later eviction pass and
  only once they are older than `_STALE_PARTIAL_AGE_SECONDS` (6 h). Seen 2026-09-22 on a
  developer machine: `5503c850aa175e15.evicting.1790064749.32e21b`, a complete `[sam3]` venv of
  several GB renamed at 10:12, swept by the next server's eviction pass at 19:59.
- **Why:** For those hours the bound the eviction exists for (`CUVIS_RUN_CACHE_MAX_ENTRIES`) is
  exceeded by a directory nothing uses, on the disk the cache is meant to protect.
- **Pros:** The cache returns to its bound as soon as the lock is gone, not hours later.
- **Cons:** An earlier retry has to tell an abandoned remnant from one another live server's
  deleter is still working on (the `<tag>` names the renaming process; the process snapshot
  the orphan reaper already takes can settle it).
- **Context:** `orchestrator/composer.py` (`evict_run_cache`, `_sweep_failed_dirs`, the deleter
  thread, `_STALE_PARTIAL_AGE_SECONDS`) and the `clean-run-cache` CLI, which sweeps sessions and
  evicts entries but does not touch `.evicting.*` remnants at all. A reasonable rule: retry the
  `rmtree` of a remnant whose renaming process is gone at server start and in `clean-run-cache`,
  logging the file that could not be removed.
- **Depends on / blocked by:** nothing.

## The eviction's process scan misses a Linux process started by hand from an entry

- **What:** `leases.ProcessSnapshot.exe_under` decides whether a live process runs from a cache
  entry by `proc.exe()`. On Linux a venv's `bin/python` is a symlink and `/proc/<pid>/exe` resolves
  it to the base interpreter, so a process started by hand from an entry (a console script, a
  `python` run) is not seen. Runtimes the server spawns are protected by their leases; on Windows
  the venv's `python.exe` is a real file and the scan sees it.
- **Why:** Once the hot floor (`CUVIS_RUN_CACHE_MIN_IDLE_SECONDS`) has passed, an age, count or
  schema-stale eviction can rename and delete the venv under such a process.
- **Pros:** The in-use protection means the same on every OS.
- **Cons:** `cmdline()` is cheap but can be spoofed and is unreadable for other users' processes;
  both only ever cause a skip, the way unreadable fields do today.
- **Context:** `orchestrator/leases.py` (`take_process_snapshot`, `ProcessInfo`, `exe_under`) and
  `orchestrator/composer.py` (`_entry_protected`). A reasonable rule: also treat a process as
  running from the entry when `cmdline()[0]`, unresolved, lies under it.
- **Depends on / blocked by:** nothing.

## Bound the wait for a session's child lock on the load path

- **What:** `_owning_child` acquires `SessionState.child_lock` without a timeout. A `LoadPipeline`
  whose forwarded call hangs inside the child holds the lock until a `CloseSession` breaks it;
  every further `LoadPipeline` / `RestoreTrainRun` on that session parks a gRPC worker thread
  (default pool: 10) for as long as that takes.
- **Why:** One hung child plus a client that keeps sending loads can starve the whole server,
  other sessions and the health check included, until the client closes the session.
- **Pros:** A bounded acquire that answers `ABORTED` ("a load is in progress, repeat later") keeps
  the pool free; a deadline on the forwarded `LoadPipeline` / `RestoreTrainRun` stub call would
  make a hung child release the lock on its own.
- **Cons:** The second of two competing loads on one session today waits and succeeds
  (`test_competing_loads_on_one_session_serialise_whole_operation`); a bound turns that into a
  retry the client has to implement, and a load deadline has to leave room for a cold weights
  download.
- **Context:** `grpc/orchestrator_bridge.py` (`_owning_child`, `_call_child_with_error_propagation`),
  `grpc/production_server.py` (`max_workers`); the CUVIS.NEXT classifier puts `ABORTED` in its
  transport bucket until it gains a retry-in-place branch.
- **Depends on / blocked by:** a client-side `ABORTED` branch in CUVIS.NEXT `classify_error`.

## Resolve a plugin's git tag once per process

- **What:** Every compose runs `git ls-remote --tags` once per git-sourced plugin
  (`orchestrator/runtime_project.py`, `resolve_git_tag`, 60 s timeout each) before it can compute
  the cache key, so even a switch back to a family this server already composed pays a network
  round trip per git plugin while holding the session's child lock; an unreachable remote stalls
  the switch, and any close of that session, for up to 60 s per plugin.
- **Why:** Pipeline switches now compose routinely (one per family change); the tag lookup is the
  only network step on a warm-cache switch.
- **Pros:** A per-process `(repo, tag) -> sha` memo (a dict under a lock) makes a warm switch
  offline-capable and instant.
- **Cons:** A tag moved to another commit goes unnoticed until the server restarts; the composer's
  cache key already treats tags as immutable, so this is consistent, but the docs have to say it.
- **Context:** `orchestrator/runtime_project.py` (`resolve_git_tag`, `resolve_plugin_sources`),
  `orchestrator/composer.py` (`_build_or_reuse` resolves before the `.ready` check).
- **Depends on / blocked by:** nothing.

## Make a compose or spawn in flight abortable on close

- **What:** `close_session` no longer waits for a compose or a spawn, but the load thread does:
  `uv sync` (minutes) and the child's endpoint / health poll (up to 120 s) run to completion, then
  the load notices the close and disposes of what it created. Server shutdown returns from its
  RPC layer within the close bound, yet the process exits only once those worker threads finish
  (the executor joins them at interpreter exit), so a service manager, or the CUVIS.NEXT app that
  kills the server 8 s after Ctrl+Break, ends up killing a server that already said goodbye.
- **Why:** A bounded shutdown at the process level, and no throwaway spawn for a session that is
  gone.
- **Pros:** Hand the composer and the spawner the session's `closing` event: the composer kills
  its `uv` subprocess and raises `SessionClosedDuringLoad`, the spawner stops polling and
  terminates the child.
- **Cons:** A killed `uv sync` leaves a partial cache entry (the composer's `_sweep_failed_dirs`
  handles those, but only later); the composer is shared between sessions, so the cancel must be
  per call.
- **Context:** `orchestrator/composer.py` (`compose_env`), `orchestrator/spawner.py`
  (`LocalChildRuntimeSpawner.spawn`, the endpoint and health polls),
  `grpc/orchestrator_bridge.py` (`ensure_child_for_session`), `grpc/production_server.py`
  (`_close_all_sessions`, `serve`).
- **Depends on / blocked by:** nothing.

## Refuse a survivor child up front instead of forwarding into it

- **What:** A request that reaches a survivor the parent could not stop (`ChildStillRunning`
  on the retire) is forwarded into it instead of being refused up front. The other half of the
  old entry, one `ABORTED` answer for the whole pipeline-switch window, is done:
  `SessionState.child_ready` is cleared when a fresh handle is published and restored when its
  first load returns, and every pipeline-bound forwarder answers `ABORTED` meanwhile.
- **Why:** A survivor serves a pipeline the parent has already replaced in its own bookkeeping;
  the client should learn that from the parent, not from whatever the survivor answers.
- **Pros:** A marker on the survivor's handle (set by the failed retire) lets `_forward_pipeline_op`
  refuse it with `FAILED_PRECONDITION` before any forward.
- **Cons:** The marker must not outlive the handle: a later successful retire and spawn replaces
  the handle, so it is naturally dropped, but the close path must not read it.
- **Context:** `grpc/orchestrator_bridge.py` (`_answer_no_child`, `_forward_pipeline_op`,
  `_propagate_child_failure`), `grpc/session_manager.py` (`retire_child`, `ChildStillRunning`).

## Attribute a class to its package, not to the last manifest that lists it

- **What:** cuvis-next's weights gate and core's `ModelWeights.load_manifests` attribute a node
  class to the manifest that lists it; with two manifests of one package (a plain manifest and a
  minimal variant requesting an extra, the pattern manifest-level `extras` introduces) the later
  manifest wins. Harmless while the variant carries no `weights:`; wrong as soon as a
  weights-bearing plugin gets a variant manifest.
- **Why:** A pipeline that lists both manifests would resolve its weights through whichever
  manifest sorts last, not through the package that ships them.
- **Pros:** Weights attribution follows `package_name`, the identity the composer already merges on.
- **Cons:** Both readers (cuvis-next `model_weights_registry`, core `model_weights`) change together.
- **Context:** `cuvis_ai_core/data/model_weights.py` (`load_manifests`), cuvis-next
  `libs/pilot_utility/include/pilot_utility/model_weights_registry.hpp`; `merge_by_package` in
  `orchestrator/runtime_project.py` is the rule to mirror.
- **Depends on / blocked by:** a weights-bearing plugin with a variant manifest (none today).

## Resolve a git tag once per compose, not once per manifest

- **What:** `resolve_git_tag` runs `git ls-remote` for every manifest; two manifests of one repo
  (the plain manifest and the extras variant) cost two network round trips per compose.
- **Why:** Each round trip is a second or more on a slow link, on the load path.
- **Pros:** One `ls-remote` per (repo, tag) pair, memoised for the compose.
- **Cons:** A memo must not outlive the compose: a tag moved between two loads must still be seen.
- **Context:** `orchestrator/runtime_project.py` (`resolve_git_tag`, `resolve_plugin_sources`).
- **Depends on / blocked by:** nothing.

## Name the real conflict when a plugin's package is `cuvis-ai-core`

- **What:** `build_runtime_pyproject` refuses two plugins that share a `[tool.uv.sources]` key with
  "fold them with merge_by_package first". With a git or local core source the table already holds
  `cuvis-ai-core`, so a manifest whose `package_name` is `cuvis-ai-core` gets that message although
  the conflict is with the core entry, not with another plugin (before the guard the plugin silently
  overwrote core's source, which was worse).
- **Why:** Nothing hits it today (only an emit_metadata test uses that package name); the message
  would mislead if a manifest ever does.
- **Pros:** One clear sentence: a plugin may not install `cuvis-ai-core`.
- **Cons:** Two lines and a test for a case no catalog produces.
- **Context:** `orchestrator/runtime_project.py` (`build_runtime_pyproject`, `CORE_PACKAGE_NAME`).
- **Depends on / blocked by:** nothing.

## Exported spans take fixed shapes

- **What:** `export-pipeline` exports a span at the shapes of its first example and the sidecar
  records them; the `ExportedSpan` node refuses another height, width or channel count and loops
  over a batch. Dynamic axes (the dynamo exporter's `dynamic_shapes`) would let one file serve
  several resolutions and a real batch.
- **Why:** A camera with another resolution, or a batch of frames in one run, needs a second
  export today.
- **Pros:** One deploy folder per model; batch inference in one runtime call.
- **Cons:** TensorRT needs an optimisation profile per dynamic axis, every export adapter has to
  be shape-agnostic, and parity needs examples of several shapes.
- **Context:** `cuvis_ai_core/pipeline/export.py` (`_export_dynamo`, the sidecar `shape`
  entries); the shape check of `ExportedSpan` in cuvis-ai.
- **Depends on / blocked by:** nothing.

## UNet tiled configurations do not export

- **What:** `DynUNet` owns tiling, padding, blending and cropping; its export adapter covers
  non-tiled configurations and refuses tiled ones. The route is to export the net alone and run
  `utils.tiling.sliding_window_inference` around the `ExportedSpan` node.
- **Why:** Large frames run tiled, so those pipelines stay in eager torch.
- **Pros:** One adapter for the net; the tiling stays in tested Python.
- **Cons:** A tiled span is then two nodes (the tiling and the exported net), not one graph.
- **Context:** `cuvis_ai_core/utils/tiling.py`; `cuvis_ai_unet/node/dynunet.py`.
- **Depends on / blocked by:** the `ExportedSpan` node in cuvis-ai and the UNet export adapter.

## A native consumer for exported spans

- **What:** The Python runtime runs an exported span through `ExportedSpan`. Whether a native
  C++ consumer (ONNX Runtime or TensorRT without Python on the device) is needed, and for which
  nodes outside the span, is open.
- **Why:** Python and torch on an edge device cost memory and start-up time. The sidecar (ports,
  shapes, constants) and the nodes that carry `NodeTag.ONNX` are the inputs to the decision.
- **Pros:** Lower latency and footprint on the device.
- **Cons:** Every node outside the span needs a C++ port; the decision belongs with the AI
  Runtime requirements.
- **Context:** `cuvis_ai_core/pipeline/export.py` (the sidecar format); `NodeTag.ONNX` in
  cuvis-ai-schemas.
- **Depends on / blocked by:** the AI Runtime requirements.

## Switch to Lightning's EMAWeightAveraging once it has parity

- **What:** `EMAWeightAveragingCallback` (`cuvis_ai_core/training/weight_averaging.py`) is our
  own `Callback`, kept instead of Lightning's built-in `EMAWeightAveraging`. Once the built-in
  closes the gaps below, every pipeline switches to it and this module, its config field and its
  tests go.
- **Why:** The built-in differs from ours in five ways today: it deep-copies the whole module
  through `AveragedModel` (frozen backbones included) where we average trainable parameters and
  float buffers only; it has no decay warm-up without a custom `avg_fn`; it always validates and
  finally applies the average, where we offer `evaluate_with: live`; it writes the average into
  `checkpoint["state_dict"]` and the live weights under `current_model_state`, where we keep the
  live weights in `state_dict` and the average in the callback's own checkpoint state; and it
  applies the epoch-end update in `on_train_epoch_end`, before `ModelCheckpoint` saves, so with
  `update_starting_at_epoch` set its epoch-end checkpoints hold an average one update past the
  validated one, where ours defers that update to the next epoch's start.
- **Pros:** One maintained callback instead of a parallel one; no module to keep in step with
  Lightning's own `Callback` lifecycle hooks as they change across releases.
- **Cons:** A schemas and a core release once the switch happens, and every trainrun that reads
  `callbacks.ema_weight_averaging` keeps needing a compatible config shape across the swap.
- **Context:** `cuvis_ai_core/training/weight_averaging.py` (the module docstring carries the
  five differences and points here for the conditions);
  `pytorch_lightning.callbacks.weight_averaging.EMAWeightAveraging`.
- **Depends on / blocked by:** all of the following. The list is longer than the five
  differences above. Four of them have a point of their own (points 1, 3, 4 and 5). The
  fifth, the checkpoint layout, stays as it is upstream: core learns to read it (point 8).
  The list also holds two more upstream gaps (points 2 and 6), the release (point 7) and
  the rest of the work in core (points 8 to 10).
  1. Upstream: a fix for the epoch-end order is merged
     (Lightning-AI/pytorch-lightning#22310; proposed in Lightning-AI/pytorch-lightning#22330,
     a second approach in Lightning-AI/pytorch-lightning#22324).
  2. Upstream: a run whose average is never updated keeps its trained weights, in the model
     and in its checkpoints. Today it ends with the initial weights
     (Lightning-AI/pytorch-lightning#22328, proposed fix in
     Lightning-AI/pytorch-lightning#22329).
  3. Upstream: the decay warm-up is merged (Lightning-AI/pytorch-lightning#22331, option 2 of
     Lightning-AI/pytorch-lightning#22311), or core keeps a small `WeightAveraging`
     subclass with its own averaging function.
  4. Upstream: trainable-only averaging without a copy of the module (option 1 of
     Lightning-AI/pytorch-lightning#22311). This is the hard one: the built-in copies the
     `LightningModule` through `AveragedModel`, and `GradientTrainer` holds the pipeline, the
     datamodule, the monitors and the callbacks, so the copy would take all of them along.
  5. `evaluate_with: live`: an upstream option with the same meaning (option 3 of
     Lightning-AI/pytorch-lightning#22311), or the value is dropped from the schema.
  6. Upstream: the built-in takes the average off the module when a validation raises, as
     ours does in `on_exception` (Lightning-AI/pytorch-lightning#22100,
     Lightning-AI/pytorch-lightning#22103), or core keeps a small hook for it. Today the
     built-in leaves it there, and a gRPC session keeps the module after a failed run.
  7. A Lightning release carries the points above and the three weight averaging fixes merged
     on 26 and 27 November 2026 (Lightning-AI/pytorch-lightning#21732,
     Lightning-AI/pytorch-lightning#21991, Lightning-AI/pytorch-lightning#22156; 2.6.6 is
     older), and core's version floor moves to it.
  8. Core: `GradientTrainer.load_best_checkpoint` reads the built-in's checkpoint layout (the
     average in `state_dict`, the live weights under `current_model_state`), the post-fit
     ordering and the `save_weights_only` rule are redone, `build_runtime_callbacks` builds
     the built-in, and moving the average off the training device after a run goes into a
     hook of ours.
  9. Core: checkpoints written by this callback are documented as not carrying their average
     over to the built-in.
  10. Core: on a reused trainer, `fit` then `test(ckpt_path="best")` and `fit` then `validate`
      then `test` score the average. The built-in swaps the average in for validation only.
