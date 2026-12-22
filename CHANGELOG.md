# Changelog

## Unreleased

- The public dataset registry takes external datasets, sets that others publish on their own host. A row names title, authors, citation and the license of the data and pins every file by size and sha256; the table is empty in this release. `dataset download` fetches the files from their origin, continues an interrupted download, checks the sums and unpacks zip and tar archives; an archive with an entry that leads out of the dataset folder, with a link, with two files of one name or with more contents than pinned is refused. The files move into place only when all of them are checked and unpacked. A dataset whose license is not known to allow commercial use, or that has none, needs `--accept-license` (`accept_license=True`).
- `dataset list` shows external datasets in a block of their own, with license and how they can be used; `-v` adds authors, citation and links. `dataset list --json` and `dataset status --json` do not change, because installed CUVIS.NEXT versions refuse a list with any other row; `--external` adds the new rows under `external_datasets`.
- `dataset download --prune-stale` keeps a file whose name changed only in case between two revisions. On Windows the old spelling counted as stale, and deleting it deleted the new file.
- Product names in capitals (CUVIS.NEXT, CUVIS.AI) in the docstrings, help texts and messages of `cuvis_ai_core/data` and in `docs/model_weights.md`; identifiers keep their spelling.
- `NodeRegistry.get` answers a full class path only with the class at that path: a loaded plugin class, the built-in, or an import of that module. Until now, a full path that matched no loaded class exactly was answered by a loaded plugin class of the same name in another module, so a pipeline that names a built-in could run a plugin's class without a word when the built-in manifest was not loaded. A saved pipeline whose path no longer exists now fails to load, and the error lists the paths of the loaded classes of that name. Simple names resolve as before.
- Product names in capitals (CUVIS.NEXT, CUVIS.AI) in `CLAUDE.md`, `TODOS.md`, two docs pages, the package description, one example, and the docstrings and the environment note of the orchestrator and the TensorRT engine cache; identifiers keep their spelling. `cuvis_ai_core/data/` and its docs page follow.
- Lock: docutils 0.22.4 to 0.23.2 (CVE-2026-144963, CVE-2026-144966). It comes in through twine only, a development dependency.
- CI: the pip-audit step ignores CVE-2026-137940 (pillow 13.0.0, an ImageMath division that crashes the process). No pillow release has a fix yet, and cuvis-ai-core uses no ImageMath.
- A variadic input port gets its values in the order the connections were made, also after the pipeline is saved and loaded, and in an exported ONNX graph. Until now a saved pipeline listed its connections by source node, so a node that treats its inputs by position (a fusion with one weight per map, a model with one block per input) could get them in another order after loading, without an error. The run and the export also moved two connections from one node next to each other when a connection from another node lay between them. An input port for a single value that has several connections takes the last one made, also after a reload. Pipelines saved before keep the order written in their file. The order changes in none of the pipelines that ship with cuvis-ai.

## 0.21.3 - 2026-12-16

- The README banner follows the reader's light or dark theme, and the README writes the product name as CUVIS.AI.
- `filelock` floor and lock move from 4.2.4 to 4.3.3. pip-audit reported 30 advisories against 4.2.4, which failed the Security scanning job on main and on every pull request. The package takes `FileLock` and `Timeout` from it in the environment composer, the data provisioning cache and the TensorRT engine cache; both keep their API in 4.3.
- An `Inference` request runs the pipeline with every torch module in evaluation mode and inside `torch.no_grad()`, TorchScript submodules included. Until now the forward ran in whatever mode the modules were in, which after a load is training mode: BatchNorm normalized each request with that request's own statistics and moved its running statistics on every call, dropout stayed active, and autograd recorded every inference. A served pipeline that holds BatchNorm or dropout therefore gives another output than before, the one its training intended.
- The mode each module had is put back after the request, also when the forward raises, so a training that follows on the same server session is not affected. A module without a `training` flag, such as one `torch.jit.freeze()` made, is frozen in evaluation mode and is left as it is.
- `Inference` requests on one server session run one after the other, from reading their inputs to building their outputs. Each request switches the module modes and puts them back, so of two overlapping requests the one that finished first would have handed the other's forward back to training mode. A request that waits for its turn has not moved its inputs to the device yet, and one whose client leaves while it waits is answered with `CANCELLED` within 50 ms, without waiting for the requests ahead of it, and runs no forward.
- The server's call to the runtime for an `Inference` request gets the time the client has left as its deadline, and is canceled when the client leaves, so a request that still waits for its turn in the runtime gives up there too. Before, the call had no deadline, and a server worker waited for the runtime's answer after the client had gone.
- An `Inference` request on a server session whose `Train` stream runs is answered with `FAILED_PRECONDITION`: from the claim of a `Train` stream of any trainer type to its end, the post-fit steps included, and while the worker of a dropped stream still runs. The training switches the module modes itself, Lightning for example puts the modules in evaluation mode for validation, and an inference that switched them back afterwards could leave validation in training mode. Before, such a request ran and its BatchNorm layers moved the running statistics of the model in training.
- A server session runs one `Train` stream at a time. A `Train` request that arrives while another stream of that server session runs, or while the worker of a dropped stream still runs, is answered with `FAILED_PRECONDITION` and leaves the running stream alone, also when the dropped stream set the stop flag. Before, a second stream started a second training of the same pipeline next to the first, and a retry while the worker of a dropped stream still ran was answered as a canceled run.
- A `Train` request whose `data` cannot be read, for example because its `params` are no JSON, is answered with `INVALID_ARGUMENT` and the parse error. Before, the error escaped the stream as `UNKNOWN`, and the stream's termination callback set the stop flag of the server session, so its next `Train` stream was canceled until a `SetTrainRunConfig`.
- `evaluate_split` (the post-fit evaluation, the statistical trainer's validate and test) resets every metric node that declares a `metrics` port through its own `reset()` before the pass, also when the loader yields no batch, and then its pooled metric objects as before. State a node keeps outside torchmetrics no longer survives into the next pass: after a pass without batches, cuvis-ai's `SegMetrics.confusion_matrix()` held the counts of the pass before. A node listed in `metric_nodes` without a `metrics` port is not reset, since its `reset()` may clear fitted statistics (cuvis-ai's `RXGlobal`, `LADGlobal`).
- `export_deployment` turns off any autocast the caller has open (cpu, cuda, xpu, mps) for the export, and the caller's autocast is back when it returns or raises. Traced inside a bfloat16 autocast, the graph got bfloat16 Conv inputs, which ONNX Runtime refuses (`INVALID_GRAPH`), whatever dtype the node cast its outputs to; seen with `DynUNet` in cuvis-ai-unet. An export inside an autocast now writes the same file as one outside it.
- Docstrings and comments in the gRPC inference, profiling and trainrun services and in two gRPC tests write the product names as CUVIS.AI and CUVIS.NEXT.

## 0.21.2 - 2026-12-05

- Console scripts in a composed environment work. The composer builds each environment in a temporary folder and renames it on publish, and `uv sync` wrote that folder's python path into every launcher in `Scripts` (Windows: "Failed to canonicalize script path") or `bin` (Linux: a shebang naming the old folder). The spawner puts that folder first on the runtime's PATH, so any tool a plugin or a user called by name inside the environment failed. The composer now creates the venv with `uv venv --relocatable` before `uv sync`, and a fresh build or a cache hit whose `pyvenv.cfg` lacks `relocatable = true` is not served: a build fails the compose with a `ComposerError` that names `CUVIS_UV`, a published entry is moved aside and rebuilt. `COMPOSER_SCHEMA_VERSION` is now 6, so every environment composed by 0.21.1 or earlier is composed once more on first use, and the old one is evicted as schema-stale once idle.
- The composer's `uv venv` and `uv sync` run with `UV_PROJECT_ENVIRONMENT` set to the entry's own `.venv`. A value the server inherited from its shell sent the install to that folder and left the entry without one.
- `CUVIS_UV_TIMEOUT_SECONDS` bounds the new `uv venv` step too, so the worst case of one load is lock + venv + sync + endpoint + health (5220 s at the defaults).

## 0.21.1 - 2026-12-04

- `ListAvailableNodes` lists a built-in node whose docstring cannot be read (a `__doc__` that raises) with an empty `doc_summary`. The error made the whole answer fail with INTERNAL.
- `derive_hparam_specs` reports a required base parameter that an unreadable `super().__init__` call may or may not pass on, also when a class lists it in `HPARAM_EXCLUDE`: a node built from the specs could never pass it. `HPARAM_EXCLUDE` still silences such a report for a parameter with a default, and a nearer class that declares the name answers for it: a subclass that gives `depth` a default and excludes it publishes no report for the required `depth` of its base.
- A constructor that calls a base constructor through a variable named `__init__` (`__init__ = Base.__init__` outside the class) is reported like the other base calls the derivation cannot read: every parameter behind the class is left out and named. Before, a keyword that call binds was offered and building the node from the specs failed with "multiple values".
- A constructor that is a callable object or a `functools.partial` fails the derivation with `TypeError`, as a static or class method does. Such a constructor gets no receiver, so reading it like a method dropped its first parameter.
- No class of cuvis-ai or of its plugins uses any of these forms; their specs do not change.

## 0.21.0 - 2026-12-04

- `ListAvailableNodes` answers with a node's constructor parameters: `NodeInfo.doc_summary` (the first paragraph of the class's docstring), `NodeInfo.hparams` (one `HparamSpec` per parameter: type, default, bounds, choices, a description read from the docstring) and `NodeInfo.hparams_declared`, which a client reads to tell "this node takes no parameters" from "no specs are published for it". For a builtin node core derives the specs itself from the constructor, caches the derivation per class, and answers `hparams_declared=false` with no specs for a class whose derivation fails or leaves a parameter undescribed (logged, the node still listed). For a plugin node `hparams_declared` is true when the manifest's capability entry carries an `hparams` mapping, including an empty one; a manifest with no `hparams` key at all (every manifest written before this release) reads as `hparams_declared=false`.
- `scripts/emit_metadata.py` now writes `hparams` into every node entry it regenerates: one `HparamSpec` per constructor parameter, in signature order, and `hparams: {}` for a node that takes none (the empty mapping is itself the "no parameters" declaration a package-source manifest needs). A parameter the tool cannot describe is printed per class, and that node is written without `hparams` (a mapping that left the parameter out would read as the node's whole set). The tool never writes a manifest its own loader would refuse: for a package-source manifest, which has to declare `hparams` for every node, such a node fails the run and the file stays as it was. `--strict` fails the run on it instead, and on a class that cannot be imported or derived, in both write and `--check` mode; the previous behaviour for such a class (skip and warn) stays the default. A manifest `emit_metadata` writes loads back to the same model it derived, and running it twice changes nothing. An entry the tool does not regenerate (a data module, or a node that failed to import) keeps its layout; a mapping of scalars used to be rewritten onto one line. Text that PyYAML, the runtime's reader, would take for a boolean or a number (`off`, `no`, `1:20`) is written in quotes, and `--check` reads the committed manifest the way the runtime does.
- A manifest whose source names a package index (`PackagePluginSource`, cuvis-ai-schemas 0.15.0) is refused with one message naming the plugin, the package and the index: this core has no install step for a package source yet. `LoadPlugin` answers it before checking the server's plugins directory, the orchestrator's `resolve_plugin_sources` raises it the same way, and `ListLoadedPlugins`/`GetPluginInfo` report such a plugin's `PluginInfo.type` as `"package"`. A git or local manifest is unaffected.
- Reading `hparams` or a package-source manifest needs `cuvis-ai-schemas>=0.15.0`; an older schemas version has neither `HparamSpec` nor `PackagePluginSource` and fails to parse such a manifest. The dependency stays `cuvis-ai-schemas[proto]>=0.15.0,<0.16`, as in 0.20.6.
- A node class can narrow what `derive_hparam_specs` (and therefore `ListAvailableNodes` and `emit_metadata`) reports about its own constructor: `HPARAM_EXCLUDE` (a set of parameter names to leave out entirely, inherited parameters included) and `HPARAM_SPECS` (a mapping of parameter name to `description`, `min`, `max` and `choices` overrides, layered over the derived spec; `choices` on a `str`/`int`/`float` parameter promotes it to `enum`). A parameter of a base class is offered only when every `super().__init__(...)` call in front of its constructor passes `**kwargs` on and leaves it unbound; it is left out when every such call binds it or keeps `**kwargs` to itself, and reported as not described in every other case, which includes every other way to reach a base constructor (see `docs/plugins.md`). A name in `HPARAM_SPECS` or `HPARAM_EXCLUDE` that no constructor of the class's chain takes is an error (`HparamDeclarationError`), and so is an `HPARAM_SPECS` entry that does not fit its parameter (a `min` above the default, choices that leave the default out) a declaration of another shape than a mapping of names to fields, or an `HPARAM_EXCLUDE` name whose parameter has no default; `emit_metadata` fails on each with and without `--strict`. A description is the first paragraph of the parameter's docstring entry.

## 0.20.7 - 2026-12-04

- `README.md` and `CLAUDE.md` point to the Cuvis.AI glossary in cuvis-ai (`GLOSSARY.md`), which defines the framework's terms once. No code change.

## 0.20.6 - 2026-12-03

- Weight averaging of the trained weights as a training option: `CallbacksConfig.ema_weight_averaging` (cuvis-ai-schemas) adds `EMAWeightAveragingCallback` (`cuvis_ai_core.training.weight_averaging`) to the run's callbacks, ahead of the post-fit step. It averages every trainable parameter and floating-point buffer once per optimizer step, following Lightning's own `EMAWeightAveraging` cadence (`update_every_n_steps`, `update_starting_at_step`, both on the zero-based step index; a batch that only accumulates gradients does not count) and, with `update_starting_at_epoch`, once more at the end of every eligible training epoch, with `average = average * d + live * (1 - d)` and `d = decay * (1 - exp(-n / tau))` (constant `decay` for `decay_warmup_tau` 0); the first update copies the weights. This is `torch.optim.swa_utils.AveragedModel` with `use_buffers=True` and the decay rule of RF-DETR's and Ultralytics' model EMA. The epoch-end update is deferred to the next epoch's start (or to the end of training for the last epoch), with the pending mark saved in the checkpoint, so a checkpoint written at validation end holds the average that was actually validated.
- With `evaluate_with: averaged` (the default) validation and test run on the average, so the logged metrics and the best-checkpoint choice are the average's; the live weights are put back before each checkpoint is written. At the end of training the average replaces the live weights, and `GradientTrainer.load_best_checkpoint` applies the average saved with the best checkpoint (the callback's checkpoint state), so the post-fit calibration, evaluation and the saved pipeline use the weights the checkpoint was chosen for. With `evaluate_with: live` everything runs on the live weights and the average is only kept in the checkpoints. Without an `ema_weight_averaging` block nothing changes.
- An evaluation pass swaps the average in only during a fit and during a `validate()` or `test()` that loaded it from its checkpoint (`ckpt_path`). Afterwards, and after a failed fit, a pass on the same trainer scores the pipeline as it is (after a fit: as the post-fit step left it), and the average moves off the training device. With `evaluate_with: averaged`, a checkpoint written from `on_train_end` on, or after a run has ended, holds no average: its weights are the post-fit ones (or the ones a checkpoint loaded), and an average saved beside them would cover them when the checkpoint is evaluated. A checkpoint written on a failure (`OnExceptionCheckpoint`, `ModelCheckpoint(save_on_exception=True)`) keeps the average, so the run resumes it, and with `evaluate_with: live` every checkpoint keeps it. A checkpoint's average that an evaluation loaded but never applied (an empty loader, a failure before the pass starts) is dropped with that run. The update keeps `-inf` entries of a float buffer (an attention mask) as `-inf`; an interpolation turned them into NaN. `fit()` with `evaluate_with: averaged` refuses a `ModelCheckpoint` with `save_weights_only=True` before it starts (`INVALID_ARGUMENT` over gRPC): such checkpoints keep no average, so the best one would restore weights that were never validated; a standalone `validate()` or `test()` is not refused. A parameter frozen after the average started, or frozen in a model rebuilt for evaluation, keeps its average; one made trainable later keeps its live value. A resumed average takes the live weights' dtype, so a run resumed at another precision keeps averaging.
- Needs cuvis-ai-schemas 0.15 (`>=0.15.0,<0.16`, was `>=0.14.4,<0.15`), the release that carries the `ema_weight_averaging` block. An environment that keeps schemas 0.14 (a `<0.15` cap or an exact pin) resolves cuvis-ai-core 0.20.5, which has everything of this release but weight averaging.

## 0.20.5 - 2026-12-02

- Nodes can train parts of their weights at their own learning rates. `Node.optimizer_param_groups(base_lr)` returns torch optimizer parameter groups (dicts with `params` and options such as `lr` or `weight_decay`); `GradientTrainer.configure_optimizers` builds the optimizer from them, keeps each group's options, uses only trainable parameters, keeps a parameter listed twice in its first group, and optimizes every trainable parameter no group lists at the configured rate, as one last group. The default returns `None`, and a pipeline whose nodes return no groups gets the same optimizer as before. This lets a fine-tuning recipe with a lower backbone rate or per-layer decay (RF-DETR's encoder rate and layer decay, a pretrained ViT backbone) run from a trainrun YAML, which builds its trainer without code.
- The spawner no longer fails a spawn when Windows refuses its read of the runtime's endpoint file in the instant the runtime moves that file into place (`PermissionError`, a sharing violation); the poll reads it again on its next turn, and a read still refused at the deadline is named in the timeout error. Seen once in a full test run as `test_spawn_boots_child_and_health_checks_ok` failing.
- Two runtimes of one session that crash in the same second keep their own crash-log folders (`<timestamp>-2-<session-id>` for the second) instead of sharing one, where the second copy overwrote the first one's logs. An attempt that copies no log leaves no folder behind, so repeated failed attempts no longer push stored crashes out of the five the store keeps. A log is copied content first and timestamps after, as two steps: a failure in the timestamps keeps the log, a copy cut off midway (a full disk) is kept and `crash_info.txt` says the copy is incomplete, and a `crash_info.txt` that cannot be written no longer leaves an unrecorded folder for every later attempt. `test_close_session_reuses_a_directory_the_failing_rpc_already_made` preserved its first copy without the runtime's endpoint, so it passed only when both copies fell into the same second; it now preserves the way the failing RPC does.
- The gRPC server checks a shared-secret token when `CUVIS_GRPC_TOKEN` is set: every call, the gRPC health check included, must carry it as `authorization` metadata (`Bearer <token>` or the bare value), or it answers `UNAUTHENTICATED`. The server reads the variable once and removes it from its environment, so the processes it starts never see it. `cuvis_ai_core.utils.grpc_auth.authorized_channel` adds the token to every call of a client channel.
- `GRPC_HEALTH_PORT` starts a second port for probes that hold no token (a Docker `HEALTHCHECK`, a Kubernetes gRPC probe): it answers `grpc.health.v1.Health/Check` and nothing else, on the main port's host, without a token and without TLS. It answers without reading the request, keeps at most 2 calls per connection, closes a connection after about a minute, and says NOT_SERVING until the main port runs and while it shuts down. Unset, there is no second port. A value equal to `GRPC_PORT` stops the start.
- Every runtime gets a fresh runtime token from the spawner (`CUVIS_RUNTIME_TOKEN`), checks it on every call, and the parent's handle sends it; another local process that finds a runtime's port is refused. A call without the token is refused on either server before its request is read, and a runtime accepts no larger message than the server (`GRPC_MAX_MSG_SIZE`, 300 MB by default, `-1` for no limit) where it accepted any size before; a `ProductionServer` built in code with its own `max_msg_size` writes that value to `GRPC_MAX_MSG_SIZE` when it starts, so its runtimes follow it, and one without a cap removes the variable, so its runtimes take the default and not a cap an earlier server of the same process wrote. The token (`CUVIS_GRPC_TOKEN`) is on the spawner's deny-list and never reaches a runtime. Gradient training through the server runs on one device: an unset or `auto` `devices` becomes `1`, and a training config that asks for more (`devices` above 1, `-1`, or several indices such as `0,1`) answers `INVALID_ARGUMENT` before the fit starts, since Lightning would start the runtime's command once more per extra device and the run would die; multi-GPU training through a runtime did not work before either, and a saved trainrun keeps the `devices` the client set. A copy of the runtime started with `LOCAL_RANK` set and not `0` holds no token, so it exits without serving.
- A network address in `GRPC_BIND_HOST` now starts only with a token and TLS (`GRPC_USE_TLS=true` with a certificate and key). `GRPC_ALLOW_INSECURE_REMOTE=1` still starts without them, with a warning.
- With `CUVIS_ALLOWED_ROOTS` set, client paths stay inside those folders: every path field of the API is screened in the parent before anything touches it, and a network or device path (UNC, `\\?\`, `\??\`, a URL such as `http://` or `s3://` anywhere in the path, an fsspec chain such as `simplecache::file:///...`, a scheme with one colon at the start such as `file:/...` or `local:/...`, and on Windows a device name such as `NUL`, `C:NUL` or `COM1`, a colon after the drive (an NTFS stream such as `pipeline.yaml:hidden`) or a path from the drive root that does not name its drive, such as `\runs`), a path starting with `~`, a `..` segment or a path outside the roots answers `PERMISSION_DENIED`. Paths built from relative input (save paths, weights and configs found through search paths, trainrun files and the pipeline a trainrun names) are checked where they resolve, and so are the files written beside a requested one (the `.pt` of a saved pipeline, the pipeline and weights of a saved trainrun) and the folders gradient training writes to (the checkpoint folder and `default_root_dir`; a relative or missing one lies under the runtime's working directory, which then has to be inside a root, and the checkpoint file name has to be one plain name: letters, digits, `_.=+-` and `{metric}` or `{metric:format}` placeholders whose format has no fill character and no `c`, `x` or `X` type; the training folders may not hold `$` or `%`, which Lightning's TensorBoard logger expands), and so does a training run's splits file (`data.splits.splits_path`), when `RestoreTrainRun` reads it and again before training, where the data module gets the resolved path; a trainrun's `pipeline:` entry that leads outside the roots answers as not found whether or not the file exists; session search paths outside the roots come back in `rejected_paths`, `ResolveConfig` refuses Hydra's own settings such as `hydra.searchpath`, and the files Hydra pulls in through `defaults:` entries and group overrides have to lie inside the roots, from whichever config source Hydra asks (a search path above the roots still finds a config inside them). The server's pipeline library (`CUVIS_CONFIGS_DIR`) may be read without being a root, never written. The other data paths of a run (`data_dir`, a data module's parameters, the files a split lists) are not checked; see "Not covered" in `docs/server_security.md`, which also asks to keep the roots writable by the server account only, since a link placed inside one can redirect the server's writes. Unset, every path behaves as before.
- With `CUVIS_PLUGINS_DIR` set, `LoadPlugin` registers only a plugin whose manifest lies in that folder with the same source (repo and tag, or local path), and it registers the copy from disk; any other manifest answers `PERMISSION_DENIED`. A broken folder (a duplicate name, an invalid manifest, a YAML syntax error, a manifest removed while the folder is read) answers `FAILED_PRECONDITION` naming it. Unset, any well-formed manifest registers as before.
- `CuvisPipeline.save_to_file` writes the yaml and the `.pt` to a staging file beside each and moves it into place, as `SaveTrainRun` already did: a failed write keeps the previous version of that file, and a link at the target is replaced instead of written through. The two files are replaced one after the other, the yaml first, so a failed weights write leaves the new yaml beside the previous `.pt`. The save writes into the staging file it created and never opens it again by name, so a link swapped in for it receives nothing. On POSIX a swap made before the save's last check fails the save and leaves the target as it was; one in the instant between that check and the move puts the other account's file at the target while the save reports success, which an account that can swap the staging file could also do by replacing the target directly. The yaml files are written with `\n` line ends on Windows too. On POSIX only the owner can read the staging file while it is written; a replaced file then keeps its group, its mode and, on Linux, its access ACL, and its owner when the server runs as root (under any other account that account becomes the owner; when the owner, the group or the ACL cannot be carried over, only its owner can read it), and a new one stays readable by its owner only, as a new `SaveTrainRun` file was before. A pipeline that `save_to_file` writes for the first time is therefore `0600` where it used to get the umask default (usually `0644`); `chmod` it to share it. On Windows the saved file gets the permissions its folder passes on. The staging file's name keeps at most 24 characters of the target's name and of its suffix, so a target name of up to 255 bytes still saves.
- `GradientTrainer.validate` and `test` pass `weights_only=True` to Lightning, so a checkpoint given with `ckpt_path` cannot unpickle arbitrary objects even with `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` set.
- New page `docs/server_security.md`: what the server trusts, the settings above, and how to run it for a launcher or on a network.

## 0.20.4 - 2026-11-25

- Checkpoints load with `torch.load(weights_only=True)`. `CuvisPipeline._restore_weights_from_checkpoint` (behind the gRPC `LoadPipelineWeights`, `restore-pipeline`, `restore-trainrun` and `CuvisPipeline.load_pipeline`) and `CuvisPipeline.load_trainer_state` accept tensors and plain containers only: a checkpoint that carries any other object stops with a `pickle.UnpicklingError` naming its class instead of unpickling it, which could run code from a checkpoint sent over gRPC or downloaded. Checkpoints written by `save_to_file`, `SaveTrainRun` and `export-pipeline` hold tensors and plain metadata and load as before. A checkpoint that is not a dict, or whose `state_dict` is not a dict, raises a `ValueError` naming the type it found; a dict without `state_dict` still loads nothing and reports every node as missing. Bytes that are no checkpoint at all, an empty file or a damaged zip archive included, raise `pickle.UnpicklingError`; errors that are the machine's rather than the checkpoint's (a GPU out of memory, `MemoryError`, `OSError`) keep their type. Over gRPC a refused or unreadable checkpoint answers `INVALID_ARGUMENT` instead of `INTERNAL`.
- `LoadPipelineWeights` with `weights_bytes` loads the bytes from memory instead of writing them to a temporary file first.
- The gRPC server listens on `localhost` instead of `0.0.0.0`; `GRPC_BIND_HOST` picks another address. The server checks no caller identity, so an address other than loopback refuses to start unless `GRPC_ALLOW_INSECURE_REMOTE=1` is set, which starts it with a warning. Clients on the same machine are unaffected (CuvisNEXT dials `localhost`); a setup that reached the server from another machine needs both variables. `production_server.server_from_env()` builds the server from the `GRPC_*` variables.
- CI: bandit's `B614` check (`torch.load` without `weights_only=True`) runs on `cuvis_ai_core/` and `scripts/` and fails the build, and `tests/test_torch_load_weights_only.py` checks the same in the test suite.
- The in-kernel install of `provision_environment(notebook=True, apply=True)` stops when pip fails. `%pip` prints pip's error without raising, so the install now reads pip's exit status (IPython and Colab leave it in `_exit_code`) and raises a `RuntimeError` instead of reporting the plugins as installed and asking for a restart. It also asks for the restart only when the install changed the installed packages: the data module's spec is listed on every run (an importable package does not prove its extras are installed), so the pass after the restart asked for another one. A local-path plugin always gets the restart request, because pip rebuilds it on every run at the same version, and a restart asked for once stays asked for until the kernel restarts, so running the cell again does not report "no restart needed" while the old modules are still loaded.
- The `%pip install` line `provision_environment(notebook=True)` prints and runs puts each spec in double quotes instead of single quotes. On Windows `%pip` runs through cmd.exe, which handed the single quotes to pip as part of the spec, so the in-kernel install failed on Windows for every spec.

## 0.20.3 - 2026-11-18

- `tools/mirror_weights.py` mirrors the SAM 3.1 Object Multiplex checkpoint that `SAM31TextPropagation` of cuvis-ai-sam3 loads: `cubert-gmbh/sam3.1` holds `sam3.1_multiplex.pt`, its `config.json` and the licence text of `facebook/sam3.1` (a gated repository), each pinned by sha256. The SAM licence note of the model card takes the upstream repository as a parameter; the `sam3` card renders as before.
- CI: the two jobs that run in the `cuvis_pyil` Ubuntu 24.04 container (the tests of `ci.yml` and of the release workflow) run on `ubuntu-24.04` instead of `ubuntu-latest`. `ubuntu-latest` became Ubuntu 26.04, and `actions/setup-python` mounts the host's Python into the container, where `import ssl` then fails (`OPENSSL_3.3.0 not found`).
- Lock: soupsieve 2.10 to 4.1.1 (CVE-2026-126190, CVE-2026-126191, CVE-2026-126193) and tornado 6.6 to 6.6.1 (CVE-2026-126347), the advisories pip-audit flags on main. Both reach the lock through the `dev` extra only (`ipykernel`, `jupyterlab`). soupsieve 3 and later need CPython 3.11.5, so `uv.lock` is restricted to 3.11.5 and newer (`[tool.uv].environments`). `requires-python` is unchanged and the package installs from 3.11.0 as before; a development checkout on an older patch release stops at `uv sync` with a message about the lock's supported environments, and the README's development section names the `--python` range to pass. Two tests in `tests/test_lock_python_floor.py` keep the floor and refuse a package that resolves to different versions by Python version.

## 0.20.2 - 2026-11-06

- The three `dinomaly_lentils_*` trained pipelines are pinned to the Hub revision `2b6d2164` of `cubert-gmbh/XMR_Demo_Industrial_Foreign_Object_Detection_Lentils`. Their yamls at `3602a04e` named `cuvis_ai.deciders.two_stage_decider.TwoStageBinaryDecider`, a path cuvis-ai 0.18.0 retired, so `download-model` fetched pipelines that failed to load with "Node class not found". At `2b6d2164` they name `cuvis_ai.node.deciders.two_stage_decider.TwoStageBinaryDecider`; the `.pt` files are unchanged.
- A weight row whose files sit in a folder of the repository (the three lentils pipelines, `dinomaly_cir_full_pipeline/dinomaly_cir.pt` and its yaml) counts as present after a download. Status, export, import and remove looked for its files under the checkpoint's own folder (`dinomaly_cir_full_pipeline/dinomaly_cir_full_pipeline/...`), so `download-model status` reported such a row damaged, an offline `ModelWeights.resolve` (`HF_HUB_OFFLINE`, the orchestrator's child) refused it, an online one hashed the checkpoint again on every call, and export and remove skipped its files. Every file path of a row now resolves against the snapshot folder (`ModelWeights.snapshot_root`); rows with files at the repository root behave as before.
- The `_discover_plugins_dirs` alias in `utils.restore` is gone; `discover_plugins_dirs` is the one name. cuvis-ai 0.22.0 already imports the public name; an older cuvis-ai's `calibrate-thresholds` needs 0.22.0 or later from this release on.

## 0.20.1 - 2026-11-05

- `restore-pipeline` and `export-pipeline` take `--splits SPLITS_JSON`, a splits.json whose predict stage selects the samples of `--data-module` (an empty stage means the whole universe). The selector-driven data modules (`npz_multi`, `cu3s_multi`, a plugin's module built on them) refuse to run without one, so the CLIs could not run a pipeline on their data at all. `restore_pipeline` and `predict_batches` take the same `splits`; a relative path is resolved against the current directory before it reaches the module, the way a trainrun-relative `splits_path` is. `--splits` without `--data-module` is an argument error.

## 0.20.0 - 2026-11-05

- A pipeline config that connects two incompatible ports (`PortCompatibilityError`, raised while wiring the pipeline's declared connections) answers `FAILED_PRECONDITION` from `LoadPipeline` instead of `INTERNAL`, since it is the client's config to fix.
- `utils.restore._discover_plugins_dirs` is now the public `discover_plugins_dirs`. The private name stays as a one-line alias for a known external caller (cuvis-ai's `scripts/calibrate_thresholds.py`) until it moves to the public name, then the alias goes.

## 0.19.3 - 2026-11-04

- The post-fit steps reuse the val and test datasets the fit built instead of building them again. `PostFitCallback.run` calls `setup("validate")` or `setup("test")` only for a split the data module has not built yet, so the standalone calibration phase and a statistical-only fit still get theirs. Inside Lightning's `on_train_end` the fit's loaders are still alive, so the rebuild opened every validation recording a second time while the first readers stayed open; with the SDK processing on the GPU that added one processing context per recording and an 8 GB card aborted the training child natively at the threshold calibration (exit `0xC0000409`). The calibration now reads through the readers the fit already holds, which also skips the context rebuild per recording.
- The post-fit steps close each split's dataset once no later step reads it: the train dataset before the calibration, the val dataset before the test evaluation, the test dataset at the end. Only a dataset with a `close()` is closed (the cu3s datasets release their reader sessions; they reopen on the next read), a dataset that a later step still reads stays open, and a `close()` that raises is logged without stopping the steps.

## 0.19.2 - 2026-11-04

- `export-pipeline` on a real catalog pipeline: a span input a node feeds as a numpy array (the wavelength grid of the cu3s loaders) becomes a tensor in `collect_examples` instead of a refusal, and the exporter's eager reference feeds a live node's numpy-typed ports as numpy, so a selector that looks its bands up with numpy no longer fails on a CUDA tensor.
- The sidecar records each port's declared dtype as `port_dtype` (`torch.float32`, `numpy.int32`, `Any`, `torch.Tensor`) next to the tensor dtype, so the stand-in node declares the same and a deploy yaml connects where the canonical one did; cuvis-ai reads it from 0.20.2 on.
- The deploy yaml lists only the plugins the nodes outside the span still need (`pipeline.export.deploy_plugins`; the CLI resolves the manifests the way `restore-pipeline` does), so a composed deploy environment no longer installs the plugins the span absorbed.

## 0.19.1 - 2026-10-30

- The trainrun's `calibration:` block (cuvis-ai-schemas 0.14.4) reaches the deciders. The post-fit calibration hands it on as `calibrate(scores, targets, objective=block)` after a gradient fit, after a statistical-only fit, in the standalone calibration phase and in `restore-trainrun`; without a block the call keeps its two arguments. With a precision or recall block, a decider whose `calibrate` takes no `objective` keyword is recorded as `CALIBRATE_FAILED` ("takes no calibration objective") and keeps its thresholds; an f1 block asks for the decider's own rule, so such a decider gets the two-argument call. `BinaryDecider.calibrate` names the parameter, and `PostFitCallback`, `build_runtime_callbacks` and `GradientTrainer` take `calibration=`. The session keeps the block when a `Train` request rebuilds its trainrun config, so `SaveTrainRun` writes it back.
- The threshold search moves into core. `cuvis_ai_core.deciders.threshold_search` holds the sweep math cuvis-ai's deciders calibrated with, moved as it was (the F1 results are unchanged), plus one entry point per rule: `calibrate_gate_cutoff` (an image gate and a pixel cutoff), `calibrate_cutoff` (one absolute threshold) and `calibrate_quantile` (one per-frame quantile). `BinaryDecider.calibrate` runs the search for any decider that declares its rule: `CALIBRATION_RULE` (`gate_cutoff`, `cutoff` or `quantile`), `CALIBRATION_GATE` and `CALIBRATION_CUTOFF` (the hparams the rule moves) and `CALIBRATION_LEVELS` (the levels a precision or recall target may be measured at), with two hooks, `calibration_scores` (the tensor `forward` compares, the raw scores by default) and `calibration_image_scores` (the gate rule's per-frame score). The phase calibrates a decider that declares a rule or overrides `calibrate`; one with neither is skipped as before. The report keeps every key cuvis-ai 0.20.0 wrote (`{old, new}` per hparam, `on_point` by hparam name, the pixel and frame metrics with their counts, `target` and `reached`), so `CalibrationEnd` carries the same thresholds and metrics. cuvis-ai 0.20.1 declares the rules of its three deciders; 0.20.0's own `calibrate` bodies keep working through the override.
- `RestoreTrainRun` restores the pipeline on the CPU when the trainrun's `training.accelerator` is `cpu`; any other value keeps CUDA when it is available, as before. A training block that sets nothing but the accelerator, in a trainrun without loss nodes, describes no gradient phase, so a statistical fit still runs the post-fit steps after it; the block is compared by value, so the block `SaveTrainRun` writes for such a run (every field, the defaults spelled out) reads the same way after a restore.
- A GPU out-of-memory error answers `RESOURCE_EXHAUSTED` instead of `INTERNAL`, from `Train` and from every call that `grpc_handler` wraps; the details keep their text. That covers `torch.cuda.OutOfMemoryError` and the CUDA runtime's and cuBLAS's out-of-memory errors, also behind an error raised from one or while handling one (a `ValueError` there answered `INVALID_ARGUMENT`). A stop that lands as the error arrives no longer turns it into a cancelled run. The standalone calibration phase (`TRAINER_TYPE_CALIBRATION`) no longer records such an error as a skipped calibration or a failed evaluation: it ends the call with that code, so a client can run the pass again on the CPU. After a statistical or gradient fit the post-fit steps keep recording it, so the fitted weights are still saved.
- Requires `cuvis-ai-schemas>=0.14.4`. A trainrun without a `calibration:` block reads as before; one with the block needs cuvis-ai-core 0.19.1 or later, because older versions refuse the unknown key.

## 0.19.0 - 2026-10-28

- `export-pipeline` exports the span between the `--input` and `--output` ports of a pipeline to ONNX (the dynamo exporter, `torch.export`, at opset 18 and nothing else: a node it cannot trace gets an `export_module()` adapter or stays outside the span) and writes a deploy folder: `<name>.onnx`, the `<name>.onnx.json` sidecar (ports, shapes, baked constants, exporter, a fingerprint of the span weights and wiring, the file hash, the parity figures), `<name>_deploy.yaml` with one `ExportedSpan` node (plugin `cuvis_ai_onnx`) in place of the span, and `<name>_deploy.pt` with the weights of the nodes that stay. The canonical yaml and `.pt` are not touched. Examples come from `--examples` files (`.npz` or `.pt`, keyed `node.port`) or from a data module's predict split (`--data-module`, `--num-examples`).
- `pipeline.export`: `select_span` cuts by port and refuses a span input the pipeline would read from the batch, a node that does not run at inference, a span port read outside the span but not declared as an output, and a cut whose contraction makes the deploy graph cyclic; `PipelineSpanModule` runs the span as one module over deep copies in eval mode with constants as buffers; `collect_examples` keeps what pipeline runs feed into the span inputs; `export_deployment` fails unless the live nodes, their export adapters and ONNX Runtime agree on every example, and names the first node that fails to export on its own while keeping the span's error as the cause.
- `Node.export_module()`: the module the exporter traces in place of `forward` (default `None`), for a node whose forward holds a `.item()` guard, a numpy lookup or a lazy compile.
- `utils.restore.predict_batches`: the batches of a data module's predict split, its plugin loaded from the plugins dirs the way `restore-pipeline` loads it.
- `[onnx]` extra: `onnx`, `onnxscript` and `onnxruntime` (CPU), enough to export and check parity.
- `pipeline.factory.pipeline_source_dir()` is the folder of the pipeline file being loaded, set for the duration of the build by `CuvisPipeline.load_pipeline`, by `PipelineBuilder.build_from_config` when given a path, and by a trainrun's pipeline reference; a build from a dict or from gRPC bytes leaves it unset. A node whose hparams hold a path relative to the pipeline file (the ONNX file next to a deploy yaml) resolves it in its constructor.
- The composed child environment names `onnxruntime-gpu` as a direct dependency from ONNX Runtime's CUDA 12 feed (`onnxruntime-cuda-12`, an explicit index) when a plugin asks for an `onnx` extra and the host torch is a cu12x build: PyPI builds that package with CUDA 13 from 1.27 on, and uv applies an index pin only to a direct dependency. A cu13x host keeps PyPI.
- Lock: filelock 3.20.3 to 4.2.4 (CVE-2026-112909, CVE-2026-112910, both in the lock-file handling), and the floor follows it (`filelock>=4.2.4`). Nothing else in the lock moves.

## 0.18.7 - 2026-10-28

- The profiler counts each node's FLOPs next to its timing: the first forward per (stage, node) after a profiling reset runs under `NodeFlopCounter`, a dispatch mode that runs every op unchanged and adds torch's formula counts for matrix multiplication, convolution and attention (`aten.mm`, `aten.addmm`, `aten.bmm`, `aten.convolution` and the scaled-dot-product attention ops, any batch layout and grouped-query attention included). Composite ops that reach the mode undecomposed under `torch.inference_mode` (`aten.linear`, `aten.matmul`, `aten.conv2d`, `aten.einsum`) are counted by decomposing them on meta copies of their arguments, cached by op and shapes. Elementwise ops, reductions, numpy, OpenCV and engines outside torch (TensorRT, ONNX) count nothing; compiled kernels and work on other threads are not seen. A forward that raises hands the count to the next one; a reset during a counted forward drops its count. The count is part of profiling (no flag); `CUVIS_PROFILE_FLOPS=0` turns it off; `set_profiling` reads it each time it enables profiling. A node that runs a profiled sub-pipeline includes the sub-pipeline's FLOPs in its own count.
- `NodeProfilingStats.flops_per_call` and `gflop_per_s` (cuvis-ai-schemas 0.14.3) carry the count through `get_profiling_summary()` and `GetProfilingSummary`, where the field is set only for a counted node (a counted 0 included). A formula that fails leaves the count empty and logs one warning naming the node and the op. The data-loading rows carry no count.
- The profiling table shows `GFLOP` and `GFLOP/s` columns when a node has a count, sums the counts per forward on the per-frame line when all rows belong to one stage, notes that GFLOP/s of GPU nodes reads high when the run was not CUDA-synchronized (`restore-pipeline --profile-sync`), and notes without a warm-up skip that the slower counted first forward is part of the times.
- Requires `cuvis-ai-schemas>=0.14.3`.
- Lock and floors past the pip-audit advisories: pillow 13.0.0, aiohttp 3.14.5, gitpython 3.2.1, hydra-core 1.3.8; the lock also moves certifi to 2026.10.23 and msgpack to 1.2.4. setuptools GHSA-xmj3-9gf7-h52w is ignored in CI until the torch line lifts its `setuptools<82` cap.

## 0.18.6 - 2026-10-22

- The post-fit lifecycle: after any fit the trained weights are finished in one place, `training.post_fit.PostFitCallback`, which restores the best checkpoint when a checkpoint callback saved one, calibrates the calibratable deciders on the validation split when it exists, and evaluates the validation and test splits when they exist. Nothing in a trainrun declares or disables the steps; each runs when its inputs are there. The gradient trainer runs them at Lightning's `on_train_end` (the model is still on its device there; the teardown that precedes `on_fit_end` moves it to the CPU), the statistical trainer and the standalone calibration phase call `run()` directly. A cancelled fit runs none of them.
- The Train stream reports every lifecycle hook as a typed `TrainResponse.event` (cuvis-ai-schemas 0.14.2): fit start with `calibration_pending`, validation end, epoch end, fit end, the checkpoint restore, the calibration with one `CalibrationOutcome` as data (phase skip enum with detail and frame counts, one record per decider with its status, skip, thresholds before and after, metrics and `thresholds_present`), one evaluation outcome per split with its metrics and frame count, per-batch progress in frames, and post-fit end. The COMPLETE response keeps an empty `metrics` map; `message` stays a human sentence.
- The Train stream reports the fit itself through the same typed event, so every RUNNING response that reports progress carries one: the statistical phase emits `STATISTICAL_NODE_START`, one `STATISTICAL_PROGRESS` per batch the node reads and `STATISTICAL_NODE_END` per fitted node, with the node name and the frames of the train split; the gradient phase emits `EPOCH_START`, one `TRAIN_PROGRESS` per train batch (on the response that carries the batch losses), `VALIDATION_START` and one `VALIDATION_PROGRESS` per validation batch. The epoch hooks carry an `EpochProgress` (one-based `current`, `total` 0 when `max_epochs` is unlimited); `FIT_END` carries the completed-epoch count, so an early stop reads 3 of 20. A `FrameProgress.total` is 0 when the loader has no sized dataset or the trainer limits the pass (`limit_train_batches`, `limit_val_batches`). The opening status sentence of a phase and the terminal COMPLETE, ERROR and CANCELLED responses carry no event. `StatisticalTrainer` takes an `emit` sink (the log by default, one line per node's start and end, where it logged the node's class before) and its gRPC phase runs on the worker drain, so the node events reach the stream while the fit runs; a StopTrain during it still ends the stream CANCELLED.
- `Train(TRAINER_TYPE_CALIBRATION)` runs the post-fit steps on a session that already holds trained weights, without a fit; a session without them is refused with `FAILED_PRECONDITION`, a session whose statistical nodes are not fitted as well. `SessionState.weights_source` records where the weights came from (`RestoreTrainRun` with `weights_path`, `LoadPipelineWeights`, or a completed fit).
- The statistical phase of a run that continues with a gradient phase ends after its fit; the post-fit steps run once, at the end of the gradient fit. A statistical-only run runs them after its fit and streams their events through the same worker drain the gradient phase uses.
- `Train` refuses a training graph that feeds a required `decisions` input from an uncalibrated decider at a training stage (`calibration.uncalibrated_required_consumers`), naming both nodes, instead of failing in the first forward; `restore-trainrun --mode train` raises the same error.
- `training.evaluation`: `forward_split` is the one loop a split pass runs (eval mode, no gradients, the device move, a stop check per batch, frame counts) and `evaluate_split` reduces the metric nodes over it the way the gradient trainer logs them (pooled names by one `compute()`, the rest by the mean over batches). The calibration phase and `StatisticalTrainer.validate()`/`test()` (which now return an `EvaluationSummary`) share it. `TrainingCancelled` moved here; `training.trainers` re-exports it.
- `CalibrationOutcome` is data first: `deciders` (one `DeciderCalibration` per decider), `phase_skip`, `phase_detail`, `frames`, `anomalous_frames`; `reports`, `skipped`, `reason` and `summary()` are the same facts as text. `calibrate_pipeline_deciders` takes an `on_batch` progress callback. `BinaryDecider.is_calibrated` (default `True`) says whether a decider holds its thresholds.
- `GradientTrainer.load_best_checkpoint()` loads the checkpoint callback's best file into the live nodes under `torch.load(weights_only=True)` after checking its keys and shapes against the model; a mismatch or an unreadable file keeps the final epoch's weights and says why.
- `GradientTrainer._build_trainer` installs the runtime callbacks (memory log, cache release, the post-fit lifecycle) for every fit, a direct `fit()` included, and keeps one the caller passed instead of doubling it; `build_runtime_callbacks` takes the event sink and the stop event.
- `restore-trainrun --mode train`: the restore, the calibration and the evaluation run inside the fit through the callback (one log line per step), the save follows; the separate validation and test passes of the old steps 4 and 5 are gone. `--mode validate` and `--mode test` are unchanged.
- `SaveTrainRun` writes the trainrun yaml and the pipeline sibling through a staged file moved into place, like the weights: a failing write leaves the previous files intact.
- `ProgressStreamCallback` stays quiet during Lightning's sanity check and strips every stage prefix from a metric key, not only the current stage's.

## 0.18.5 - 2026-10-14

- `Industrial_FOD_Walnuts` in the public dataset registry (`dataset download Industrial_FOD_Walnuts`): `cubert-gmbh/XMR_Industrial_Foreign_Object_Detection_Walnuts` at `8e9e8604` (275 files, 124.96 GB: 90 XMR recordings of walnut kernels and shell fragments with foreign objects, COCO masks for 7 classes, the foreign-object and shell segmentation splits). The fitted pipelines are the `cuvis-ai-patchcore` weight rows in `cubert-gmbh/Industrial_Foreign_Object_Detection_Walnuts`.
- `tools/mirror_weights.py` mirrors the DINOv2 trunk and the text encoder that `SteerViTExtractor` downloads when it is built: `cubert-gmbh/vit_base_patch14_dinov2.lvd142m` (timm's trunk with its `config.json`) and `cubert-gmbh/roberta-large` (model, config and tokenizer files only). Every file, the licence texts included, is pinned by sha256.
- The `hf` extra accepts huggingface-hub 2.x (`>=1.27.0,<3`); the lock moves to 2.2.0, which talks HTTP through httpx2 and trusts the OS certificate store.
- `NodeRegistry` keeps, per simple name, the plugins that registered a class under it (`simple_name_providers`, in load order). Unloading the plugin that holds a simple name hands it back to the most recently loaded remaining one instead of leaving it empty. A class that two loaded manifests list (the plain manifest of a package and a second one that adds an extra, such as `rfdetr_seg` and `rfdetr_seg_trt`) keeps its simple name and full paths when one of them unloads. `list_plugins` no longer reports an unloaded plugin whose namesake another plugin holds. Registration and the rollback of a failed set keep the table in step.
- Shared helpers for the node library and the plugins, so the nodes that move out of the walnut plugins into cuvis-ai keep one implementation:

  - `node.metric_utils.topk_count`, `topk_mean` and `check_topk_frac`: the one image-score rule, `max(1, ceil(n * frac))` with the product rounded to float32 first (the rule of cuvis-ai's `TwoStageBinaryDecider`), capped at `n`. At the deployed map sizes (1,080,000, 270,000 and 576 values at 0.001) it gives the same `k` as the floor rule cuvis-ai-patchcore used.
  - `node.fit_utils.random_cap` (a seeded row cap that leaves the generator untouched when nothing is dropped) and `require_fitted` (the guard of a fitted node's `forward`), from cuvis-ai-patchcore.
  - `utils.tiling`: centred padding, nnU-Net tile offsets, the Gaussian blend map and `sliding_window_inference`, moved from cuvis-ai-unet with their tests.
  - `utils.trt_engine`: TensorRT engines for nodes with a TensorRT backend, imported lazily (core gains no dependency). Engine folders keyed by a fingerprint of the weights (`file_fingerprint`, `tensor_fingerprint`, the same digest the steervit and efficientad 0.3.0 engine names carry), a node's preferred folder with `<model cache>/trt_engines/<plugin>/<fingerprint>/` as the fallback and default (`$CUVIS_AI_TRT_ENGINE_DIR` overrides it; the flat folders of earlier releases and `~/.cache/cuvis-ai/tensorrt/<plugin>` are still searched), `build_engine_once` with one file lock per engine, the engine and its record written as one unit (a rebuild removes the old engine before the new record lands), start and end logged and one error that names the manual build command, a refused engine whose record names other weights, `build_serialized_network` and the `TensorRTEngine` runner, which checks the input shape and stays on the GPU it was loaded on. `docs/plugins.md` shows the pattern for `prepare_inference()`.

## 0.18.4 - 2026-10-12

- The composer's ceiling for one `uv lock` or `uv sync` is `CUVIS_UV_TIMEOUT_SECONDS` (default 1500 s; it was a fixed 600 s). A cold compose on a machine whose uv cache holds neither torch nor the CUDA wheels downloads about 5 GB, which the old ceiling killed; uv's own 30 s read timeout fails a stalled transfer long before the ceiling, so the ceiling is a backstop. Each invocation logs `uv sync finished after N s`, and the timeout message names the knob.
- The spawner waits 600 s (it was 120 s) for the child runtime's endpoint file (`CUVIS_RUNTIME_ENDPOINT_TIMEOUT_SECONDS`): the first import of CUDA torch in a freshly composed venv on Windows took 118 s on a laptop whose disk was also serving a cache eviction. A child that exits is still reported the moment it does, the health deadline stays at 120 s, and the log records the seconds until the endpoint appeared.
- The eviction pass that a publish triggers no longer runs on the request path. `compose_env(..., evict=False)` skips it; the bridge composes that way and hands the pass to the deleter thread (`schedule_eviction`) once the child is up, so the deletes and the `uv cache prune` behind them do not compete with the child's first imports for the disk. The deleter thread runs in Windows background mode and the prune child at the lowest I/O priority class the platform offers (`uv_cache_prune(low_priority=True)`); the hourly maintenance pass and `clean-run-cache` are unchanged.
- A cache hit validates the entry: the venv's python and the interpreter directory named in its `pyvenv.cfg` must exist, otherwise the entry is moved aside as `.broken.<ts>` and rebuilt. An uninstall or an interpreter upgrade removes the uv store a composed venv borrows from, and a spawn from such an entry died before reporting an endpoint.
- `download-model download NAME...` continues past a failed name: every name gets its `done` or `error` event (or path line), the `--json` rows carry `downloaded: false` and a `reason` for the failed ones, and the process exits 1 at the end with `error: <n> of <m> failed: <name> (<cause>); ...` as the last stderr line. One connection blip no longer costs the installer every weight after the failed one. The explicit `--repo-id` form and `download_many` are unchanged.
- One retry when the hub raises `Cannot send a request, as the client has been closed.`: huggingface_hub 1.0 to 1.26 close their shared client inside their own connection-error retry and then retry on it (fixed upstream in 1.27.0). A second failure is reported as `the connection to huggingface.co was refused or reset; check proxy or VPN and retry`. Requires `huggingface-hub>=1.27.0,<2` (lock: huggingface-hub 1.8.0 to 1.33.0 and hf-xet 1.4.2 to 1.7.0; typer, shellingham and annotated-doc leave the lock with the hub's old CLI dependency).

- Lentils registry rows re-pinned to the Hub revisions published on 2026-10-09: the three `dinomaly_lentils_*` trained pipelines at `3602a04e` (restamped `.pt` files, metadata name equals the folder, team author; rewritten yamls with a bare `plugins:` list) and the `Industrial_FOD_Lentils` dataset at `ce3a213e` (73 files, 56.99 GB: splits without `leakage_check`, one README per day instead of fifteen per recording, day-level COCO with real image records). The old revisions stay reachable on the Hub.

## 0.18.3 - 2026-10-09

- `restore-pipeline` and `restore-trainrun` accept a `--plugins-dir` that names the catalog they already discovered next to a packaged pipeline (`cuvis_ai/configs/plugins`). The catalog builder counts a directory once by its resolved path (a lowercase drive letter or a `..` detour is the same directory), so the same catalog listed twice no longer fails with `Duplicate plugin name`. Two different directories that declare the same plugin name still fail.
- Lock: fsspec 2026.1.0 to 2026.9.0 (CVE-2026-104851) and multidict 6.7.0 to 6.9.1 (CVE-2026-104874), the two advisories pip-audit started flagging on main after 0.18.2. Both are transitive (torch, lightning and huggingface-hub pull fsspec; aiohttp and yarl pull multidict), so no floor changes.
- A full class path in a pipeline yaml resolves to the class at exactly that path. `NodeRegistry.get` matched a full path against the loaded plugin classes by its simple name first, so a plugin class named like a built-in node, or like a class of another plugin, answered for a yaml that named the other one. The registry now also keys the loaded plugin classes by their manifest path and their import path (`loaded_plugin_paths`, kept in step on register, rollback, unload and clear) and checks the exact path of a plugin or built-in class before the simple-name lookups, which are unchanged. A plugin that registers a simple name another plugin already holds logs a warning naming both paths. This lets a plugin keep a deprecated copy of a node that moves into cuvis-ai under the same name.
- `unload_plugin` leaves the simple name of a namesake that another loaded plugin registered in place (before, unloading one of two plugins that share a class name dropped the other's entry and `get` by simple name failed).

## 0.18.2 - 2026-10-02

- `Node.prepare_inference()`: a hook a node gets once its device and weights are final, for artifacts that depend on both (a TensorRT engine built from the fitted weights on the GPU it runs on). The default does nothing. `LoadPipeline` calls it on every node in execution order after the move to CUDA and before the pipeline is attached to the session, `LoadPipelineWeights` calls it again after the weights load, and `CuvisPipeline.load_pipeline` (behind `restore-pipeline` and `RestoreTrainRun`) calls it after the device move and the optional weights. A node whose hook raises fails the load with `Node '<name>' failed to prepare for inference: ...`, and a failed `LoadPipeline` attaches no pipeline. `CuvisPipeline.prepare_inference()` runs the hook on its own. `restore-trainrun` does not call it: a training run builds and fits the pipeline itself.

## 0.18.1 - 2026-10-02

- `audit-plugin-deps --check plugins` takes `--exclude NAME` (repeatable) and skips those manifests with a note. cuvis-ai's registry audit names its own `cuvis_ai_builtin` manifest: tag-pinned like an external plugin, but its floors equal cuvis-ai's lock (its dependency-floor audit enforces that) and so run ahead of core's lock; cuvis-ai's host check covers them.
- Profiling covers the data load, not only the nodes. `restore-pipeline` and `Predictor` feed their batch loop through the new `CuvisPipeline.iter_profiled_batches`, and `format_profiling_summary` prints a "Data loading" block after the node table: `data_load` (the fetch from the DataModule: read, processing, collate), `to_device` (the copy to the pipeline's device) and `batch_loop` (one whole iteration, from the fetch to the next request), each keyed by stage, with a per-batch line from the loop mean in batches/s and the first fetch of every pass on its own line (it carries one-time setup such as the cu3s reader open and is kept out of the rows). On the Jetson Thor a data-node-only cu3s pipeline reported "5.81 ms (172.1 FPS)" while each frame cost about 110 ms to load; the node table and its per-frame line are unchanged, `get_profiling_summary` stays node-only and the new `get_data_profiling_summary` returns the data rows. `restore-pipeline --profile-sync` synchronizes CUDA around every profiled step (off by default, so existing node timings do not move); without it the per-batch line says host wall time. `Predictor.predict` now applies `max_batches` before the fetch instead of reading and discarding one batch past the limit.
- A plugin manifest may request pip extras of its own package (`extras: [tensorrt]` next to `name`, cuvis-ai-schemas 0.13.0), and the composer installs them whenever that manifest is in a pipeline's plugin set, united with the selected data module's extras. Manifests that install one package (the same canonical `package_name`, the same commit of the same repo URL or the same path) merge into one requirement with the union of their extras, so a pipeline opts into an optional backend by listing a second, minimal manifest (`plugins: [rfdetr, rfdetr_seg_trt]`); the same package from two different sources fails the compose. Warm-child reuse (`child_can_serve`) compares each manifest's extras too, so a manifest re-registered with new extras recomposes instead of reusing a child that lacks them; a child composed for the pair still serves the plain manifest. `provision` emits the merged spec and never treats a plugin with extras as already satisfied. Closes cuvis-ai-core#89 (the `cuvis-ai-rfdetr` TensorRT backend).
- The composer checks the requested extras against `uv.lock` after `uv lock` and before `uv sync`: uv only warns about an extra the package does not declare and the composed env silently lacked it, so the pipeline failed at the first frame with an import error. Now `LoadPipeline` answers `FAILED_PRECONDITION` naming the plugin, the extra, the package and the extras the lock resolved for it. `build_runtime_pyproject` refuses two plugins that install one package (fold them with `merge_by_package`).
- Requires `cuvis-ai-schemas>=0.14.0` (floor `>=0.14.0,<0.15`, lock moved from 0.12.0 to 0.14.0, nothing else in the lock changed). 0.17.5 and 0.18.0 cap the range below 0.13 so a core that does not honour manifest extras cannot accept the field; 0.14.0 is also the schemas release without the `ClearPluginCache` messages that 0.18.0 stopped serving.

## 0.18.0 - 2026-10-01

- Removed, breaking (the next release is 0.18.0): the public names the 0.17.5 simplification pass kept for an API decision. None of them is referenced by cuvis-ai, the plugins, the notebooks, the skills or CuvisNEXT.
  - `CuvisPipeline.custom_copy` (it raised `AttributeError`) and `save_to_file(include_optimizer=, include_scheduler=)` (nothing ever set `pipeline.optimizer` or `pipeline.scheduler`; a checkpoint holds `state_dict` and `metadata`).
  - `Node.fit`, the deprecated alias of `statistical_initialization`.
  - The `cuvis_ai_core.orchestrator` package re-exports (`CacheKey`, `ComposerError`, `NodePortSpec`, `PluginCapabilities`, `PluginCapabilityEntry`, `compose_env`, `compute_cache_key`, `load_capabilities`, `venv_bin_dir`, `venv_python`): import the submodules. `compose_env(python_requires=)`: a composed environment always pins the composing interpreter's minor version. The private aliases `composer._DEFAULT_CACHE_ROOT_ENV` and `composer._DEFAULT_CACHE_ROOT`: read `cache_paths`.
  - The `cuvis_ai_core.training.Context` re-export: import it from `cuvis_ai_schemas.execution`.
  - `rankdir=` of `config_to_dot`, `render_pipeline_config`, `PipelineVisualizer.to_graphviz` and `render_graphviz`: the layout is always left to right.
  - The `cuvis_ai_core.pipeline.validator` module (`ShapeValidator`, `GraphValidator`): a no-op nothing instantiated.
  - gRPC helpers `TRAIN_STATUS_TO_STRING`, `STRING_TO_TRAIN_STATUS`, `train_status_to_string`, `string_to_train_status`, `STRING_TO_POINT_TYPE`, `string_to_point_type` and `ShmBufferOwner.buffer` (read `mmap_obj`); `SessionManager.cleanup_old_sessions` (shutdown closes sessions through `list_sessions` and `close_session`); the `SpawnerCtor` type alias.
  - `NodeRegistry.auto_register_package(base_class_path=)`: the base class is always `cuvis_ai_core.node.node.Node`.
  - `utils.general.check_ndim`, `normalize_per_channel_vectorized` and `_resolve_measurement_indices`; `orchestrator.runtime_project.git_source_url`; `data.rle.RLE2mask` (long deprecated; use `rle_list_to_mask`); `PublicDatasets.get_target_dir` (`get_spec(name).target_dir`); `ModelWeights.cache_repo_dir`; `data._provisioning.EXIT_USAGE`; `CudaMemoryLogCallback(memory_fraction=)` (the `CUVIS_CUDA_MEMORY_FRACTION` environment variable stays); the unreachable "unknown frame count" branch of `VideoIterator`.
- `PublicDatasets.list_datasets` imports `format_bytes` once, `CuvisAIService` imports the orchestrator bridge once at module level instead of inside each proxied handler, `restore_pipeline` no longer re-wraps its `Path`, and `suggest-plugins-fix` computes the unified diff once for the `diff` and `json` outputs.
- `CuvisPipeline.torch_layers` follows the graph: adding a node through `connect()` and `cleanup()` drop the cached module list, so `to()`, `cuda()`, `cpu()`, `parameters()` and the device probes of the predictor, calibration, restore and inference paths see a node connected after the first call, and a disposed pipeline holds no module references. A trainer freezes the structure it depends on: `GradientTrainer` at construction (its Lightning copy of the module list is what gets moved, checkpointed and optimized) and `StatisticalTrainer` for the duration of `fit()`; `connect()` raises `RuntimeError` naming the holder meanwhile, `cleanup()` lifts it (`freeze_structure`, `unfreeze_structure`, `structure_frozen_by`).
- `StatisticalTrainer` gathers a fit target's inputs the way a forward does (`CuvisPipeline._gather_node_inputs`): a node with predecessors now also receives the batch keys it declares (`mask`, `wavelengths`, ...), a variadic port receives the list of all its edges instead of the last one, and a required input whose predecessor produced nothing in the partial forward raises a `RuntimeError` naming the edge (an optional one is skipped, as in a forward). No shipped pipeline wired a fit node that way; `KMeansClusterer` and `GaussianMixtureClusterer` (optional batch `mask` beside an edge-fed `cube`) are the nodes whose fit changes when wired so. A variadic port fed by edges never appends onto a batch value of the same name any more.
- `LoadPipelineWeights` with a relative `weights_path` resolves it in the parent against the session's current search paths and forwards the absolute path to the child runtime, which keeps the search paths it was initialised with; a directory added by a later `SetSessionSearchPaths` call therefore works. A path the parent cannot resolve is forwarded unchanged, so the child's `NOT_FOUND` is unchanged.
- The pipeline visualizer groups a node into a stage cluster by the same rule that labels its card: a node whose stages include `always` is unrestricted (it was grouped under its other stage before), and an empty stage entry is ignored (it forced the `always` group before).
- `dataset` CLI: `--data-dir` defaults to `./data` of the directory the command runs in, not of the process that built the CLI.
- `VideoIterator`: a frame the backend cannot read carries `basename` like a readable one.
- Lock upgrade past the urllib3 advisories published 2026-10-01 (CVE-2026-97687, CVE-2026-97688, CVE-2026-97689): urllib3 2.8.0, and the floor follows the lock (`urllib3>=2.8.0`).
- Removed, breaking: the `ClearPluginCache` RPC handler and `NodeRegistry.clear_plugin_cache`, `set_cache_dir` and `_cache_dir`, plus `utils.git_and_os.safe_rmtree`, whose only caller was the cache. They managed the clone-era plugin cache under `~/.cuvis_plugins`, which the orchestrator's composed environments replaced; the two tests that exercised the handler deleted the real `~/.cuvis_plugins` of whoever ran them. The server now answers `UNIMPLEMENTED` to the RPC and no longer dereferences its request and response messages, so cuvis-ai-schemas can drop the RPC and both messages in its next minor; that schemas release requires this core or later (older cores dereference the messages at import). CuvisNEXT's client wrapper has had no caller since 2026-09-07 and goes with its next proto sync.
- `audit-plugin-deps --check plugins` audits the flat one-plugin manifests (top-level `name` / `repo` / `tag`): it iterated the old nested `plugins:` mapping, so on every catalog since the manifest split it audited nothing and passed. The directory of fetched plugin pyprojects, keyed `<name>@<tag>`, is the explicit `--pyproject-cache DIR` option instead of `~/.cuvis_plugins`; without it a tag-pinned plugin is reported as not available locally.
- Docstrings and comments caught up with the code: the `Node` serialization notes state the buffer rule (pretrained weights stay frozen parameters, `register_buffer()` is for fitted statistics), `cuvis_ai_core.training` describes the modules it holds, `extract_pipeline_metadata` lists the keys it returns, `dtype_to_proto` no longer claims the tensor serializers use it, the `build_from_config` example takes one argument, `provision` names `register_plugins_installed`, and the profiling module names cuvis-ai as the home of `WelfordAccumulator`. Docstrings added to the in-memory child stub, the `forward_*` bridge one-liners, the `emit_metadata` helpers and a handful of private helpers put docstring coverage back above the configured 80 % floor.
- Parameters nothing read are gone from the private helpers that carried them: `TrainingService._train_gradient` no longer takes the data config, `_sweep_leaseless_scratch` no longer takes the cache root, `extract_crash_summary` always uses the module's tail length, `CuvisPipeline._validate_graph_inputs` no longer takes the stage, and the `download-model` / `dataset` row builders and the test-only composer take the one keyword their callers pass instead of a catch-all. No public signature and no output changes.
- Names that said the wrong thing: `_provisioning.monotonic_start` is `wall_clock_start` (it returns a wall-clock stamp), the `_P2MedianEstimator` activation flag is `_active`, `PipelineVisualizer._format_edge_label` takes `omit_port_label=` (card mode draws the port names on the node), and the local holding a node's `__dict__` in `Node.__getattr__` is `attrs`. `SessionState.has_live_pipeline` replaces the trainrun service's read of the private `_pipeline_config`; `_capture_experiment_context` is annotated with the `DataConfig` it receives; the parent's `LoadPipeline` imports `PipelineConfig` from cuvis-ai-schemas like the rest of the bridge. No behaviour change.
- `CuvisPipeline.device` and `CuvisPipeline.move_batch_to_device` replace the four private device probes of the trainers, the predictor, the calibration and the inference service. The property walks `torch_layers` (insertion order) and checks a layer's parameters before its buffers, as three of the four probes already did; the statistical trainer walked `_sorted_nodes` (topological order), a difference only for a pipeline whose nodes sit on different devices. The HF extra hint, the `PluginInfo` message, the pycocotools RLE form and the restore CLIs' spec listing each have one definition instead of two or three.
- `GradientTrainer.training_step`, `validation_step` and `test_step` share one `_run_step` that takes the stage, whether metrics are collected and the monitor key; the three steps collect and log exactly what they did. The eight gRPC handlers that need a session with a pipeline resolve both through `get_session_and_pipeline`, which sets the same `NOT_FOUND` and `FAILED_PRECONDITION` statuses and details as the two checks it replaces.
- `CuvisPipeline` internals the simplification pass could not touch without a test: `verify()` asks networkx whether the graph is acyclic instead of enumerating every cycle (its first test pins the cycle error), the port-compatibility forwarder is inlined at its two call sites, the graph-input check is one expression, the weight restore logs missing and unexpected keys through one loop with the same messages (pinned by a new test), `forward` builds its node list once, `serialize` reads `hparams` directly and imports `copy` once, and `save_to_file` loses a dangling comment and the branch no node can reach. No behaviour change.
- gRPC internals the simplification pass could not touch without a test: the bridge reads `session.child_handle` directly instead of through a one-line accessor and the parent's `LoadPipeline` guard no longer tests a sub-message that is always present; the tag inference behind `GetPipelineInfo` and `ListAvailablePipelines` is one table-driven loop with its first test; the inference service returns the copy `proto_to_tensor` already made instead of cloning it again; `_extract_port_specs` is a staticmethod. One observable change: `GetParameterSchema` reports an unexpected failure through the shared handler fallback, so its details read `Failed to get parameter schema: ...` instead of `Failed to generate schema: ...` (`NOT_FOUND` for an unknown config type is unchanged).
- Orchestrator and utils internals the simplification pass could not touch without a test: the composer names its build directory and recognises a partial one inline and compares lease phases against the `leases` constant, `build_runtime_pyproject` writes the core requirement and the host `required-environments` marker inline, the plugin resolver raises its two errors where they occur (same messages), `restore` imports `_build_catalog` at module level and no longer re-wraps its `Path` list, plugin registration loses the `clear_cache` branch no caller reached, and the trainer's output regrouping uses `dict.setdefault` (first test added). Two observable changes: the plugin hint in the not-found error of `NodeRegistry.get` keys on `plugin` and `cuvis_ai_` in the bare name and no longer on `adaclip` (a bare `AdaCLIPDetector` lookup now gets the generic custom-node hint), and `auto_register_package` reports a module that fails to import through the loguru logger instead of `print`.
- The last of the internals the simplification pass could not touch without a test: the pipeline visualizer imports the port colours of cuvis-ai-schemas directly (the extension ships with every supported schemas release) and builds identifiers and attribute lists in one expression each, the profiling table no longer guards a case its early return excludes, the weight downloader takes its file list from the one helper and stops the progress poller once, `emit_metadata` normalises shapes in one comprehension and drops a branch that returned what its fallback returned, `LoadPipeline` reads `PipelineConfig.metadata` as the declared field it is, `save_to_file`, the weight restore and `unfreeze_nodes_by_name` no longer probe nodes for the module methods every node has, and the visualization handler encodes its DOT and Mermaid sources without a temporary. Tests added first for the visualizer helpers, the `emit_metadata` normalisers, the text formats of `GetPipelineVisualization`, the validation errors of the gradient-training setup and the removal of a symlinked snapshot entry. No behaviour change.
- A git-tag plugin source whose tag is annotated resolves to the tag's commit. `resolve_git_tag` asked `git ls-remote` for `refs/tags/<tag>` alone, and an exact ref pattern never lists the peeled `refs/tags/<tag>^{}` line, so the composer pinned the annotated tag's object sha as the source `rev`. Current uv rejects that revision at lock time (`Exact Git revision … does not match precise commit …`; seen with uv 0.12.17 and 0.12.19, while uv 0.9 did not check it), so every pipeline listing an annotated-tag git plugin, `cuvis_ai_builtin` included, failed to compose on such hosts. The composer now asks for both refs and keeps preferring the peeled one; lightweight tags resolve as before. The resolved sha is part of the run-cache key, so an environment an older uv composed from an annotated tag is composed once more.

## 0.17.5 - 2026-09-29

- `create_scheduler` accepts the `plateau` alias of `reduce_on_plateau`. The registry declared the alias, `get_supported_schedulers` listed it, `get_scheduler_info` resolved it, `ValidateConfig` accepted it and the `SchedulerConfig.name` docs list it, but a trainrun with `scheduler: {name: plateau}` failed in `configure_optimizers` with `Unsupported scheduler: plateau` because the factory checked the raw name against the registry keys. Names and aliases now resolve to their registry entry before the check, so the alias builds the same `ReduceLROnPlateau` with the same parameters as the full name, and the unsupported-name error lists the aliases too.
- `GetPipelineInputs`, `GetPipelineOutputs`, `GetPipelineVisualization` and `SavePipeline` on a session without a pipeline answer `FAILED_PRECONDITION` (`No pipeline is available for this session. Build pipeline first.`) like every other pipeline-bound RPC. The child runtime's copies of the introspection handlers skipped the pipeline check, so after a `LoadPipeline` that failed inside the child they answered `INTERNAL` with `'NoneType' object has no attribute 'get_input_specs'`; `SavePipeline` created the target directory first and then failed the same way. The parent already stops the request when no child is attached.
- A session's default search path is one directory, `default_search_paths()`: `CUVIS_CONFIGS_DIR` when it is set, else `<cwd>/configs`, resolved once when the session is created. It is the directory `ListAvailablePipelines` lists from and a relative `SavePipeline` writes to, so a listed pipeline resolves in a fresh session as `pipeline/<name>`. `SessionState` and the replace-mode fallback of `SetSessionSearchPaths` carried a second entry, `./configs/pipeline`, that `create_session` never gave a session; it put the bundled pipelines in front of every directory a client appends, for every lookup: a trainrun sharing its stem with a bundled pipeline (`gradient_based`) resolved as the pipeline, and a bare weights name found the bundled `.pt` before the client's. A bare name still needs its `pipeline/` or `trainrun/` prefix or a directory the client added, as it did for every API session before; `SetSessionSearchPathsResponse.current_paths` reports the absolute directory.
- One answer for a request that races a pipeline switch: `ABORTED` (`A pipeline load is replacing this session's child runtime; repeat the request once it has finished.`) for the whole window. A request that found no child already got `ABORTED`, but the fresh child was attached before its `LoadPipeline` had run, so the same request a moment later reached a child with no pipeline and got `FAILED_PRECONDITION`, which the desktop client shows once and never retries. `SessionState.child_ready` is cleared when a fresh handle is published and restored once its first `LoadPipeline` or `RestoreTrainRun` has returned; a warm reuse keeps serving the old pipeline meanwhile.
- `GetPipelineVisualization` labels its fallback: when rendering fails (no Graphviz binary) the DOT source is answered with `format="dot"`, as the sessionless preview does, instead of the requested `png`; the failure is logged.
- `SchedulerConfig.warmup_epochs` is applied. An epoch-stepped scheduler (`cosine`, `step`, `exponential`) follows a linear ramp from `lr / (warmup_epochs + 1)` to `lr` over `warmup_epochs` epochs (`LinearLR` then the scheduler, in a `SequentialLR`); cosine's default `T_max` becomes `max_epochs - warmup_epochs` so the anneal ends at `max_epochs`, and an explicit `t_max` passes through unchanged. Warmup with `reduce_on_plateau` (or `plateau`), which steps on a metric, and `warmup_epochs >= max_epochs` raise `ValueError` in `create_scheduler` and are errors in `ValidateConfig`. An explicit `gamma: 0.0` is honoured for `step` and `exponential` (an `or` turned it into the default). `ValidateConfig` takes the monitor warning from the registry's `requires_monitor`, so the alias gets it too.
- `SaveTrainRun` reports a failed weights save. The checkpoint is written to a unique staging file beside `<stem>.pt` and moved into place, so a failure never leaves a truncated checkpoint; on failure the trainrun yaml stays written, `weights_path` is empty, and the details name the error and an older `<stem>.pt` when one remains (loaders pick that sibling up next to the new yaml). The response used to carry `success=True` and the `weights_path` of a file that was not written.
- `PublicDatasets.download` keeps the previous revision's file list in the `downloading` marker, so a refresh that fails midway still knows which files of the old revision are stale when it is resumed; the resumed run computed no stale files and never pruned them.
- `ModelWeights.remove` counts a symlinked snapshot entry once (`stat` already follows the link to the blob) and resolves the repo directory before the `blobs/` check, so a relative `--cache-dir` no longer leaves the blob behind. `download-model remove` reported twice the bytes freed.
- `pypi-release.yml` runs the test suite before it builds and publishes; a tag whose commit fails the tests is not released.
- Security: the pip-audit step now fails the build (it ran behind `|| true`) and the locked environment is refreshed for the open advisories: aiohttp 3.14.3, anyio 4.14.2, bleach 6.4.0, cryptography 50.0.1, gitpython 3.1.62, hydra-core 1.3.7, jupyter-server 2.21.1, jupyterlab 4.6.4, mistune 3.3.4, msgpack 1.2.2, nbconvert 7.17.1, pip 26.2.1, pygments 2.21.0, pytest 9.1.1, requests 2.34.2, setuptools 81.0.0, soupsieve 2.10, tornado 6.5.10. The floors follow the lock: `gitpython>=3.1.62`, `aiohttp>=3.14.3`, `hydra-core>=1.3.7`. Ignored with a comment in CI: torch CVE-2025-3000 (fixed in 2.13.0, the cu128 line stays on 2.11) and setuptools PYSEC-2026-3447 (fixed in 83.0.0, but the torch 2.11.0+cu128 wheel requires setuptools<82; macOS sdist builds only).
- Simplification pass over `cuvis_ai_core/` and `scripts/` (31 files, -485/+185 lines): dead branches, unused parameters and one-caller forwarders are gone and a few hand-rolled helpers are replaced by the library call they duplicated. Behaviour is unchanged except for the removal of the unused `SessionState.is_training` field and the `ModelWeights._log` shim (no caller in any of our repositories); every step ran the full test suite. Per area:
  - data: `evaluate_constraints` decides violated/satisfied once per constraint kind instead of three times; the dead marker arm around `previous_files` in the public-dataset download and the redundant `splits is not None` assert after `_effective_splits()` are removed; the model-weights CLI declares its shared options as module-level `click.option` objects instead of forwarding wrappers; the video reader's dtype guard is `astype(..., copy=False)`; `_SUBMODULE_MAP` maps a name straight to its module path; `ModelWeights` drops its `_log` compatibility shim and the `is_dir()` guard around the snapshot `rglob`.
  - node: the commented-out duplicate `__getattr__` block and the impossible `hasattr` branches in `validate_serialization_support` are removed; the decider base drops a dead `pass`.
  - pipeline: the dead `_has_required_inputs` and `_is_optional_port` are removed and `_iter_all_parameters` is inlined into `parameters`; the visualizer drops guards for an empty stage set that cannot occur and inlines the one-line mermaid escape helpers into `to_mermaid`; profiling takes the warm-up median from `statistics.median` and drops a dead `count > 0` branch in the scalar accumulator snapshot.
  - grpc: `_parse_input_batch` reads its six repeated fields in two loops; `_DTYPE_STR_TO_PROTO` is derived from `DTYPE_NUMPY_TO_PROTO`; `SessionState.is_training`, never read or written, is removed; the training service drops the unused `data_config` and `training_config` parameters of `_configure_gradient_components` and inlines `_create_data_module` and `_release_cuda_cache`; the trainrun service drops a duplicate `import torch`, a second `.to("cuda")`, a function-local import of `_resolve_splits_path_in_config` and a dict value fully determined by `has_live_pipeline`, and collapses two identical FAILED_PRECONDITION guards into one; the production server drops a health-service guard that could not fail; `ClearPluginCache` collapses its two branches into one glob; the discovery service builds `PipelineMetadata` from the pipeline dict directly; the profiling RPCs read proto3 scalars and enums without `HasField` fallbacks; the pipeline service hoists five function-local imports and reads proto3 fields directly in `save_pipeline`; `forward_inference` routes through `_forward_pipeline_op` instead of repeating its body.
  - orchestrator: the one-use `_KIND_GIT` / `_KIND_LOCAL` literals are inlined into `_plugin_to_dict`.
  - training: `configure_optimizers` drops a conditional on `scheduler_config` that is always true at that point; `Predictor._iter_batches` collapses its Mapping and Iterable branches.
  - utils: `safe_rmtree` drops unreachable `last_error` bookkeeping; `provision_environment` drops an unreachable second `ValueError`; `NodeRegistry._import_from_path` drops the never-set `clear_cache` knob.
  - scripts: `emit_metadata.py` drops the unreferenced `_node_entry`.
- `cuvis-ai-schemas[proto]` is capped below 0.13. A core of the 0.17 line does not know the manifest-level `extras` field that schemas 0.13 introduces: it would accept such a manifest at `LoadPlugin` and compose the child environment without the extras, failing only at the first frame. The cap makes the resolver refuse that pairing; 0.18.0 raises the floor to `>=0.13.0`.

## 0.17.4 - 2026-09-24

- A `LoadPipeline` whose plugins the session's child runtime was not composed for replaces the child instead of failing inside it. `ensure_child_for_session` reused a live child for every later load, so after a SAM3 `_view` preset (env `[sam3]`, no `cuvis_ai`) a dinomaly pipeline in the same session died with `No module named 'cuvis_ai'` until the session closed; the CuvisNEXT pipeline switch keeps one session on purpose, so users saw a stale session until they restarted the server. The bridge now resolves the plugins on every load and asks `child_can_serve`: a pipeline whose plugins are a subset of the child's, same install for each (source, package name, data-module extras, a local plugin's `pyproject.toml`; regenerated capability metadata does not count), and whose data module is none or the one the env was composed with, reuses the warm child; anything else composes the new env first (a compose failure leaves the old child and its pipeline untouched), retires the old child through `SessionManager.retire_child` (graceful, then kill, exit confirmed; a survivor raises `ChildStillRunning` and stays attached and marked, `child_can_serve` refuses it and the next load retries the stop), drops the retired child's scratch tree, then spawns the replacement, so the old child's GPU memory is back before the new model loads. `forward_load_pipeline` and `forward_restore_train_run` hold the session's new re-entrant `child_lock` from that decision through the forwarded call, so loads on one session serialise. `close_session` sets `SessionState.closing`, waits at most `CLOSE_LOCK_GRACE_SECONDS` (5 s) for the lock, stops a live attached child (a child that already died keeps its crash status, trailers and preserved logs), waits `CLOSE_LOCK_RETRY_SECONDS` (1 s) more and then tears down without the lock; the load re-checks the flag after the compose, after the retire, after the spawn and before forwarding, answers `NOT_FOUND` whatever else went wrong on the closed session meanwhile, and disposes of the child, lease and scratch tree it created, so a close never waits for a compose or a spawn and leaves no orphan child, lease or tree. The server's shutdown closes sessions the same way; the process itself still exits only once a compose or spawn in flight has returned. A request that reaches a child the parent stopped itself (`ChildHandle.retired_by_parent`, set only for a live child the parent stops), or that finds no child while a load is replacing it, is answered `ABORTED` (repeat the request), not as a crash (no logs preserved, no crash trailers) and not as `FAILED_PRECONDITION`, which the desktop client shows once; no child and no load in flight stays `FAILED_PRECONDITION`. Compose and spawn failures answer `FAILED_PRECONDITION` with the cause instead of an undecorated `UNKNOWN`, caught by class (`SpawnError`, `UvRunnerError`, `ComposerError`, `RuntimeProjectError`, so a `NotImplementedError` or `RecursionError` in the resolver still reaches the servicer as a bug): an `InitializeSession` the child refuses or fails, an `OSError` from the scratch tree, the lease write or the process start, a lease that cannot be finalized because the child exited; a compose failure leaves the old child and its pipeline serving, a spawn failure after the retire leaves the session childless until the next load. `ChildStillRunning` is `FAILED_PRECONDITION` too: INTERNAL would make a client that treats it as a transport fault spawn a fresh runtime beside the survivor. The intent lease now names the session's scratch root, so the lease-less scratch sweep keeps its hands off a live session's tree during a switch, and crash logs are preserved per child (session and endpoint), so a session's second crashed child gets its own copy. Plugin resolution runs on every load, so a pipeline that used to slip through only because the warm child happened to hold the package is rejected as a first load would be.
- `scripts/audit_plugin_deps.py` compares a dependency floor with the lock entry that installs on the current platform. uv writes one entry per marker fork (torch from the cu128 and the cu130 index, torchcodec in two version ranges), and the audit took whichever entry the lock listed last, so the cuvis-ai aarch64 fork made the cu128-side `torchcodec>=0.11.1,<0.12` floor look stale against the aarch64 entry 0.16.0. A list-form `[tool.uv.sources]` entry now counts as a local sibling only when one of its entries carries a `path`, `workspace`, `git` or `url` key; an index-only fork is audited like any other package, where it was skipped before.

## 0.17.3 - 2026-09-16

- Security: raised the `pytorch-lightning` floor and lock to `>=2.6.6` (was 2.6.0) for PYSEC-2026-3967, a remote-code-execution vulnerability in the checkpoint `_load_state` path that imports and executes attacker-controlled module names from a crafted checkpoint's `_instantiator` hyperparameters, bypassing `weights_only=True` when `LightningModule.load_from_checkpoint` runs. Only `pytorch-lightning` moved; the torch and torchvision cu128 pins are unchanged. Downstream plugins that floor their own `pytorch-lightning>=2.6.6` against core's lock (the `--strict` core-lock audit) inherit the fix from this release.

## 0.17.2 - 2026-09-10

- A selector that matches some of what it asked for, but not all, says so. A
  `file_indices` selector requesting frames `[0, 999]` of a seven-frame recording
  selected frame 0 and reported nothing: `resolve_selectors` raises only when a selector
  matches *nothing*, `verify_universe` skips explicit selectors by design, the
  constraints only inspect the refs that survived, and `samples_per_frame` merely repeats
  them, so a split trained on fewer samples than it named with no signal anywhere. The
  resolver now logs a warning naming the source, how many of the requested indices (or
  sources, for `files`) matched, and which are missing. A selector that matches nothing is
  deliberately untouched: at the top level it already raises, and inside a set operation an
  absent operand is meaningful, so `except(files[a], files[gone])` stays quiet.

## 0.17.1 - 2026-09-07

- `ModelWeights.materialize` hard-links the blob behind a snapshot entry instead of the entry itself. On Linux the Hugging Face cache stores `snapshots/<revision>/<file>` as a symlink into `blobs/`, and `os.link` does not follow it, so the materialized file (anomalib's DINOv2 backbone in the dinomaly plugin, the CLIP backbone in adaclip) was a dangling link that failed to load; caches on Windows hold regular files and were unaffected.

## 0.17.0 - 2026-09-07

- `ModelWeights` is now a registry of `cuvis_ai_schemas.plugin.PluginWeightEntry` rows: a plugin declares its weights in a side-effect-free `weights` module and calls `ModelWeights.register(plugin, WEIGHTS)` from its package `__init__`; `ModelWeights.load_manifests(dirs)` reads the `weights:` blocks of plugin manifests for environments without the plugins; the built-in table shrank to the four Cubert-trained Dinomaly pipelines (`dinomaly_bedding_all6`, `dinomaly_lentils_cir`, `dinomaly_lentils_custom`, `dinomaly_lentils_rgb`). The ten plugin rows left core, so upgrade the plugins together with core (breaking).
- Precedence: an imported plugin's declaration wins over its manifest row, a differing pin is reported once on stderr and flagged `pin_mismatch`; two manifests declaring one name raise `ModelRegistryConflict`, as does any name or alias collision across plugins; `used_for` labels must come from `USED_FOR_LABELS`.
- `download-model list --json` is an object (`schema_version`, `used_for_labels`, `weights_hosts`, `models`) instead of the 0.16 bare array, rows carry the manifest fields plus `plugin`, `family`, `total_bytes`, `plugin_default`, `cache_dir_name`, `source` and `pin_mismatch`, and `plugin` is the manifest name (`sam3`, not `cuvis-ai-sam3`) (breaking).
- New `download-model` subcommands: `status [--verify]`, `export --to DIR`, `import DIR` (staged on the cache volume, verified, all or nothing), `remove NAME | --dir models--*`, `schema NAME`; `--plugins-dir` (repeatable) on every subcommand, defaulting to cuvis-ai's packaged `configs/plugins` when cuvis-ai is installed; `--progress-json` on `download`, `export` and `import`, mutually exclusive with `--json`.
- Presence is decided by the pinned snapshot path, the registered size and the aux files, never by `refs/main` (still written for `hf cache ls`); a hit skips both the network and hashing; registry downloads send no token (`token=False`) and only the explicit `--repo-id` form forwards `--token` / `$HF_TOKEN`.
- Every operation that writes under a cache root holds `<root>/.cuvis-cache.lock`; a second instance waits, says so on stderr and emits a `waiting` progress event.
- Hub errors map to fixed sentences: repo not found or not public, gated mirror, pinned revision or file missing, offline miss, HTTP 401, HTTP 429 / 5xx ("retry in a few minutes"), other HTTP codes.
- The `--json` and `--progress-json` contracts ship as JSON Schemas under `cuvis_ai_core/data/schemas/` (`model_list`, `status`, `export`, `remove`, `progress_event`, `dataset_list`, `dataset_status`); the tests validate every payload against them.
- `scripts/emit_metadata.py` projects a plugin's `WEIGHTS` tuple (`<package>.weights`, or `--weights-module`) into the manifest's `weights:` block right after `capabilities`, checks that every `selected_by` and `explicit_path_hparams` is a constructor parameter of one of the plugin's node classes, and `--check` names the drifted rows and fields.
- `PublicDatasets` rows are typed `DatasetSpec`s pinned to a dataset revision with exact `size_bytes`, `file_count`, task `tags` and `camera`; a two-phase `.cuvis-dataset.json` marker (`downloading`, then `complete` with the file manifest) decides `present`, `damaged`, `incomplete`, `outdated`, `foreign` or `absent`; `download` refuses a foreign folder without `adopt`, reports files the pinned revision dropped and deletes them only with `prune_stale`; `remove` deletes only folders whose marker names the expected repo; the `dataset` CLI gains `status`, `remove`, `schema`, `--json`, `--progress-json` (file counts), `--adopt` and `--prune-stale`.
- `cuvis_ai_core/orchestrator/cache_paths.py` is the stdlib-only leaf for the cache-root constants; `model_cache` and `crash_logs` import it instead of the composer.
- `tools/mirror_weights.py check` audits every registry row (built-ins, installed plugins, installed cuvis-ai manifests) including file sizes, and `plan` / `upload` print `PluginWeightEntry(...)` rows for a plugin's `weights.py`.
- Floors: `cuvis-ai-schemas[proto]>=0.12.0`; `jsonschema` joins the dev group.

## 0.16.3 - 2026-09-07

- **CUDA memory is reported around every validation pass.** A gradient run now logs
  `cuda-mem phase=... allocated ... peak ... reserved ... gap ...` at fit start, at the end of
  each train epoch, at the start of validation, after validation's first batch, and at the end
  of validation, resetting the peak counter after each line so every one reads as "since the
  previous phase". `gap` is `reserved - allocated`, the memory the caching allocator holds but
  is not using. `CUVIS_CUDA_MEMORY_FRACTION=0.66` applies
  `torch.cuda.set_per_process_memory_fraction` at fit start to reproduce a smaller card; it is a
  soft cap (it excludes the CUDA context and transients can exceed it), and an invalid or
  unsupported value warns and continues. The callback is a no-op without CUDA.
- **`release_cuda_cache_on_validation: true`** in a trainrun's `training:` block adds a callback
  that drops gradients (only when `accumulate_grad_batches == 1`) and empties the CUDA cache on
  the way into validation, and empties it again on the way out. Off by default: each
  `empty_cache` synchronizes the device.
- **`limit_train_batches`, `limit_val_batches` and `num_sanity_val_steps`** in a trainrun's
  `training:` block are forwarded to `pl.Trainer` (they come from `cuvis-ai-schemas` 0.11.0,
  which is the new floor). Before, `extra="forbid"` rejected them outright.
- **`--override` applies to flat trainruns.** A trainrun without a Hydra `defaults:` block went
  straight to validation, so `restore-trainrun --override training.max_epochs=2` was accepted and
  silently ignored. The dotlist is merged before validation now, and an override naming a field
  the config does not have fails validation instead of disappearing.
- `StatisticalTrainer.validate()` / `.test()` run under `torch.no_grad()`: they are evaluation
  passes and never needed the autograd graph.
- **Opt-in port freeing in `CuvisPipeline.forward`.** `forward(..., free_consumed_ports=True,
  keep_ports=...)` drops each port from the forward's port table right after the last executing
  node that reads it has run, so intermediate activations are released mid-forward instead of
  surviving to the caller. Ports nobody reads in that forward (pipeline outputs, an `upto_node`'s
  inputs) and `keep_ports` entries always come back. The default is `False`, so every existing
  caller keeps the old contract; the opt-ins are the trainer step functions,
  `StatisticalTrainer`'s evaluation passes, `Inference` when the request names `output_specs`,
  and `Predictor` when `collect_ports` is set.
- **Port-retention profile.** `CUVIS_PROFILE_PORT_RETENTION=1` (or
  `pipeline.set_profiling(port_retention=True)`) logs one DEBUG line per executed node with the
  bytes the port table still holds, CUDA subtotal included, for the first two forwards per stage.
- **A dead child runtime now reports its cause.** The dead-child probe runs for `UNKNOWN`,
  `CANCELLED` and `INTERNAL` as well as `UNAVAILABLE`, because a stream that was mid-flight
  reports any of those when the process under it dies; only `UNAVAILABLE` pays a reap wait (now
  3 s, overridable via `CUVIS_RUNTIME_DEAD_CHILD_REAP_SECONDS`), the rest poll only so a live
  child's business error gains no latency. On a confirmed crash the parent preserves the child's
  logs at that moment (rather than at `close_session`, after the error had already gone out),
  names the directory in the `INTERNAL` detail, and attaches the postmortem as trailing metadata
  under `cuvis-child-exit-code`, `cuvis-child-exit-text` and `cuvis-crash-log-dir` on every
  forwarded RPC including the `Train` stream. `preserve_child_logs` is idempotent per session id,
  so teardown reports the same directory instead of copying a second one. The stderr scan window
  grows to 64 KiB and the last line naming a cause (OOM, CUDA error, traceback, fatal error) is
  prepended when shutdown noise pushed it out of the 2 KiB tail.
- **A stop no longer masks a training error.** The error wins unless the stop was already
  requested when the run failed; an error a stop does swallow is logged at WARNING and named in
  the `CANCELLED` detail.
- New `cuvis_ai_core.node.metric_utils`: `subsample_hw(x, stride)` returns a strided
  `[B, H, W, ...]` view (stride 1 is the identity) and `warn_below_vectorized_cutoff` logs once
  per node when a subsample drops a frame under the 50k-element mark where the binned
  torchmetrics implementations change code path. Shared by the metric nodes in the node library
  and in the plugins.

## 0.16.2 - 2026-09-04

- **Post-training threshold calibration for deciders.**
  `cuvis_ai_core.training.calibrate_pipeline_deciders(pipeline, datamodule)` runs the trained
  pipeline over the validation split, collects the scores feeding each decider and the ground-truth
  `mask`, and calls `decider.calibrate(scores, targets)` so a saved checkpoint ships thresholds
  matched to its own weights instead of stale hparams. It runs in every training path:
  `restore_trainrun` (CLI) after the statistical or gradient fit and before the save, and both gRPC
  `Train` paths (gradient and statistical; production / CuvisNEXT), after which the session's cached
  pipeline config is dropped so the save re-derives the calibrated hparams from the live pipeline.
  The base `BinaryDecider` gains a no-op `calibrate` so the phase can treat any decider uniformly;
  the F1-max sweep math lives on the decider subclasses in cuvis-ai (0.15.1 and later).
- **The outcome is visible, not just logged.** The phase returns a `CalibrationOutcome` (per-decider
  reports and skip reasons, a phase-level reason, `calibrated`, `summary()`), and the completion
  `TrainResponse.message` carries its one-line summary whenever the pipeline has a calibratable
  decider: `thresholds calibrated on val: gate (image_threshold 2.5, pixel_threshold 2.5)` or
  `thresholds not calibrated: val split is single-class (0/12 frames anomalous)`. CuvisNEXT shows
  that message as the training status; the CLI logs the same line.
- **Calibration never costs the trained weights.** A `calibrate` that raises (cuvis-ai's
  `CalibrationError` on a shape mismatch, non-finite scores, single-class targets or an unsupported
  `reduce_dims`, or any other error) and a failing inference pass over the split are logged with
  their traceback, reported in the outcome, and the run continues to the save with the shipped
  thresholds.
- **Ground-truth `mask` discovery follows the originator.** The target mask is the `mask` output of
  the node that produces it (no incoming `mask` edge); nodes that consume and re-emit `mask`, such
  as an augmentation wrapper echoing it at inference, no longer make the phase skip. Two genuine
  originators, or none, still skip with the candidates named in the reason.
- Two things to know: the calibration pass is a full inference forward over the split, so sink nodes
  (video / JSON writers) fire once more; and metrics reported on the same validation split after
  calibration are optimistic, because the thresholds were chosen on it. Hold out a test split for
  the numbers that matter.

## 0.16.1 - 2026-09-04

- **`SaveTrainRun` names the checkpoint after the pipeline yaml it writes.** A saved run is
  `<run>.yaml` + `<run>_pipeline.yaml` + `<run>_pipeline.pt` (was `<run>.pt`). Every loader
  derives the weights path from the *pipeline* yaml (`CuvisPipeline.load_pipeline`, the CLI
  restore, pipeline discovery, `RestoreTrainRun` without an explicit `weights_path`, the
  CuvisNEXT pickers), so the checkpoint of a run saved by 0.16.0 and earlier was found by
  none of them unless the caller passed its path. Runs saved earlier are not migrated: rename
  `<run>.pt` to `<run>_pipeline.pt` beside the pipeline yaml to load them by default.

## 0.16.0 - 2026-09-04

- **Model weights are served only from the `cubert-gmbh` Hugging Face mirrors (breaking for
  cached installs).** Every `ModelWeights` registry entry now points at a public, ungated,
  commit-pinned mirror under `cubert-gmbh/*` (`sam3`, `efficient-track-anything`, `dinov2`,
  `clip`, `adaclip`) instead of the upstream repos, so `download-model` needs no Hugging Face
  account or token and the sandboxed child resolves the same cache folders the provisioner fills.
  The cache folder names change (`models--cubert-gmbh--*`), so an existing install re-downloads
  its weights once; there is no migration. New registry entries: `efficienttam_s_512x512`,
  `efficienttam_ti_512x512`, `dinov2_vitb14_reg4`, `clip_vit_l_14_336`, `adaclip_all`,
  `adaclip_mvtec_colondb`, `adaclip_visa_clinicdb`. Entries carry `plugin` and `license`, and
  `aux_files` is now a `{filename: sha256}` map whose companions are sha-verified too.
- **`ModelWeights.resolve(name)` and `ModelWeights.materialize(name, dest_dir)`.** Plugins
  resolve their weights through core instead of hardcoding an upstream repo id: `resolve`
  returns the cached path, downloads on a miss when online (`download=None` follows
  `HF_HUB_OFFLINE`), and raises `ModelWeightsMissingError` (a `ModelDownloadError`) naming the
  `download-model` command when offline; `materialize` hardlinks or copies the file to a fixed
  path for loaders that cannot read the Hugging Face cache layout. Neither writes to stdout.
  Plugins that call them need the `hf` extra (`cuvis-ai-core[hf]`).
- **`download-model list --json`** emits the registry as machine-readable rows (`name`,
  `plugin`, `repo_id`, `filename`, `revision`, `sha256`, `aux_files`, `license`,
  `requires_token`, `cache_dir_token`, `description`) for consumers such as CuvisNEXT.
- **`tools/mirror_weights.py`** (maintainer tool, not packaged) builds, uploads and audits the
  mirrors (`plan`, `upload`, `check`) and prints the registry entries to paste.
- Removed the dead `cuvis_ai_core.node.huggingface` module (unreferenced, undeclared
  `gradio_client` / `transformers` dependencies, read `HF_TOKEN` directly).

## 0.15.0 - 2026-09-04

- **Execution stages are class-attribute only (breaking).** `Node.__init__` no longer takes
  `execution_stages=`: the stages a node runs in are exactly its class's `EXECUTION_STAGES`.
  Gone with it are the per-instance state, the `execution_stages` setter and the
  `EXECUTION_STAGES_MUTABLE` opt-in (`node.execution_stages` is a read-only property returning
  the class declaration; assigning to it raises `AttributeError`), and `Node.consume_base_kwargs`
  (pass `**kwargs` straight to `super().__init__`). A pipeline yaml may still carry the inert
  `hparams: {execution_stages: null}` that earlier releases wrote; it is accepted and dropped.
  Any other value (`execution_stages: [inference]`) fails at load with a `TypeError` naming the
  node: picking a different class is the only way to change a node's stages, so running the
  TensorBoard monitor at inference is no longer a yaml opt-in (`Predictor.predict(stage=
  ExecutionStage.TEST)` runs the val/test nodes over a dataset instead). Plugins that already
  declare their stages on the class (adaclip 0.3.2, dinomaly 0.6.4, inspecscrap 0.3.0,
  unet 0.3.0, augment 0.4.3) need no change; a subclass that still names `execution_stages`
  in its own `__init__` signature must drop it.

## 0.14.1 - 2026-09-03

- **Execution stages are now a class-level declaration.** `Node` gains
  `EXECUTION_STAGES: frozenset[ExecutionStage]` (default `{ALWAYS}`) beside `_category` /
  `_tags`; a subclass declares its stages on the class body (a set literal or stage names are
  normalized to a frozenset at class creation, invalid entries raise at import) and no longer
  needs to re-plumb an `execution_stages` default through every `__init__`. The constructor
  argument stays as the per-instance override, which is what a pipeline yaml's
  `hparams: {execution_stages: [inference]}` reaches through `PipelineFactory`; string values
  are coerced and an unknown name (`[Inference]`, `[infer]`) raises `ValueError` naming the node
  instead of silently never running it. `node.execution_stages` is a read-only property
  returning the frozenset; assigning to it raises `AttributeError` unless the subclass opts in
  with `EXECUTION_STAGES_MUTABLE = True`. `Node.get_execution_stages()` mirrors
  `get_category()` / `get_tags()`. `consume_base_kwargs` is unchanged and still works.
  **Breaking for code that assigned `node.execution_stages = {...}` after construction**
  (two example scripts in cuvis-ai-unet do): pass the stages to the constructor, or declare the
  class mutable. `should_execute`, serialization (stages are still not part of `hparams`) and the
  pipeline's stage pruning are unchanged.

## 0.14.0 - 2026-08-26

- **`restore-trainrun --mode validate` / `--mode test` now evaluate the trained weights** (#63).
  Exactly one weight source is used, in the precedence `--checkpoint-path` (Lightning `.ckpt`,
  restored by the gradient trainer) > `--weights-path` (pipeline `.pt`) > the auto-located
  `<output_dir>/trained_models/<pipeline>_restored.pt` that `--mode train` writes. A gradient
  trainrun with no weight source fails with `FileNotFoundError` instead of scoring untrained
  state (previously statistical-only runs silently re-derived their buffers from the train split
  and gradient runs crashed on the missing `pl.Trainer`). Nodes covered by the loaded weights skip
  statistical re-initialization; only uncovered nodes are refit. Both flags together,
  `--checkpoint-path` on a statistical-only trainrun, and `--weights-path` outside validate/test
  are errors, and validate/test fail up front when the data config resolves no matching split.
  `GradientTrainer.validate()` / `test()` build a `pl.Trainer` lazily when no `fit()` ran in the
  process (`"best"` degrades to `None` on that path), and
  `CuvisPipeline._restore_weights_from_checkpoint` returns the nodes missing from the checkpoint.
- **A crashed child runtime now reports itself instead of a bare transport error.** When a
  forwarded RPC (`Train`, `Inference`, `LoadPipeline`, `RestoreTrainRun`, and the other pipeline
  ops) fails because the child process exited, the parent answers `INTERNAL` with
  `child runtime exited unexpectedly (exit code N)` plus the tail of the child's stderr log,
  instead of copying through the transport's `UNAVAILABLE` "connection refused" - which named the
  wrong problem and, for in-app training, let the GUI blame the app-server connection. Exit codes
  render with their platform reading (Windows NTSTATUS hex such as `0xC0000409`, POSIX signal
  names). A live child's own status codes still pass through verbatim. Integrators that matched
  on `UNAVAILABLE` for this failure (none known) must match `INTERNAL` now.
- **Child crash logs survive session teardown.** `close_session` used to delete the session
  scratch tree - including `child.stdout.log` / `child.stderr.log`, the only postmortem evidence -
  unconditionally. A child that exited on its own with a nonzero code now gets both logs copied to
  `<cache root>/.crash_logs/<timestamp>-<session-id>/` first (new `orchestrator/crash_logs.py`;
  override the store with `CUVIS_RUNTIME_CRASH_DIR`, bounded to the newest five crashes), with a
  `crash_info.txt` naming the exit code and endpoint. Parent-initiated termination of a live child
  is not a crash and preserves nothing; the scratch tree is deleted either way.
- `ChildHandle.terminate()` logs at warning level when the child was already dead (previously a
  silent early return), and a failed graceful `StopRun` logs at info instead of debug.
- `LoadPipeline` no longer crashes on a pipeline config carrying an explicit `metadata: null` (previously `AttributeError: 'NoneType' object has no attribute 'get'`, observed via a child runtime's preserved stderr log); the pipeline name falls back to `Pipeline`.
- **The composed-env run cache is now bounded** (previously unbounded — observed at 613 GB / 124 entries, filling a system drive). Every compose publish and an hourly server maintenance pass evict schema-stale entries, entries older than `CUVIS_RUN_CACHE_MAX_AGE_DAYS` (default 30), and least-recently-used entries beyond `CUVIS_RUN_CACHE_MAX_ENTRIES` (default 10); `CUVIS_RUN_CACHE_MIN_IDLE_SECONDS` (default 3600, `0` disables) keeps recently-used entries safe, and every cache hit refreshes the entry's LRU timestamp. Deletions run on a single background worker and each drained batch finishes with one `uv cache prune`, which is what actually releases blob storage under uv's hardlink mode; a prune that finds uv's cache lock held by another uv process (a long-running `uvx` tool, for example) is skipped after a short grace period instead of waiting out its timeout. The server warms psutil's process table on the maintenance thread at startup, so the in-use scan that guards every eviction does not pay the slow first scan (tens of seconds on Windows) on the compose path. In-use entries are never evicted: the bridge writes a two-phase lease per session (an intent lease at compose, a child-keyed lease after spawn), and a same-user live-process scan protects children that have no lease (entries composed before this release, mid-spawn children). Maintenance refuses cache roots without the composer's marker file and UNC roots; `CUVIS_RUN_CACHE_MAINTENANCE=0` disables the background pass entirely.
- **Orphaned child runtimes are reaped.** A server that died hard (crash, `taskkill /F`) used to leak its live child processes — holding GPU memory and venv file locks until reboot — plus their scratch trees. The hourly pass now terminates child-runtime process trees whose parent is gone: every kill is gated on (pid, create_time) identity plus the `run_runtime` cmdline marker, liveness comes from psutil only (RPC unreachability and `poll()` never count as death), child logs are preserved into the crash-log store described above before session roots are removed, and stale leases are cleaned. Lease-less scratch dirs are swept only once older than 7 days and only when no live process has its working directory inside.
- **Editable (dirty) local plugin sources no longer mint a new env per run.** The cache digest keys on dependency identity only — the generated runtime pyproject plus each local source's own `pyproject.toml` hash, local core included — instead of rolling a random suffix whenever any local working tree was dirty, which composed a fresh multi-GB venv on every run during development. `git_head` / `dirty` remain recorded in `key.json` / `env_desc.md` as build-time forensics. `COMPOSER_SCHEMA_VERSION` is now 5 and the digest widened to 16 hex, so the first maintenance pass after upgrading reclaims the old-schema backlog. Local plugins with dynamic metadata (e.g. dependencies from `requirements.txt`) are not covered by pyproject-keyed reuse.
- **New `clean-run-cache` CLI** for explicit cleanup: a safe maintenance pass by default, `--all` to evict every entry not currently in use, `--sessions` to sweep lease-less per-session scratch trees (`--all` drops the age floor, never the liveness guards), `--dry-run` to list without removing; non-dry runs finish with `uv cache prune`. All maintenance guards apply.
- `psutil` (>=7.2.1) is now a runtime dependency (process liveness checks and tree termination).

## 0.13.0 - 2026-08-25

- **Fixed profiling for child-hosted sessions** (broken since the 0.7.0 child-env orchestrator): `SetProfiling` and `GetProfilingSummary` now forward through the orchestrator bridge to the child runtime, where the live pipeline - and with it all profiling state - actually lives. The parent's local `ProfilingService` required `session.pipeline`, which the orchestrator parent never sets, so every profiling call failed with FAILED_PRECONDITION ("No pipeline is available for this session") and callers such as CuvisNEXT always saw an empty profiling summary. The child `RunRuntimeServicer` gains both RPCs as one-line delegates onto the existing `ProfilingService`, which is correct unchanged on the child side. A session without an attached child now reports "No child runtime is attached to this session" like every other pipeline op. Covered by a new end-to-end test that enables profiling, runs inference, and asserts per-node stats across the parent-child seam.
- Raised the `cuvis-ai-schemas[proto]` floor to 0.10.0 - the release that adds the two profiling RPCs to the `RunRuntime` proto service. An older child env (composed before this release) answers the forwarded calls with UNIMPLEMENTED, which propagates to the caller unchanged.

## 0.12.1 - 2026-08-20

- Composed child environments now mirror the host's exact `torch` / `torchvision` builds and route them through the matching PyTorch wheel index (`explicit = true`), so a CUDA host no longer resolves CPU-only Windows wheels from PyPI for transitively-pulled torch. The host's torch version thereby becomes a hard constraint for plugin resolution: a plugin needing a newer torch fails composition until the host env is upgraded. Mixed or unrecognised torch flavours pin versions without naming an index and log a compose-time warning.
- A git-installed `cuvis-ai-core` propagates its resolved commit (PEP 610 `direct_url.json`) into child environments instead of degrading to a PyPI version pin, so branch installs run the branch under test. Git URLs containing `@` (e.g. SSH) now parse correctly in the core source entry.
- `COMPOSER_SCHEMA_VERSION` bumped to 4, so cached child environments composed without the torch pins are rebuilt.
- CI: bumped `actions/checkout` to v7, `actions/setup-python` to v6, and `codecov/codecov-action` to v7.

## 0.12.0 - 2026-07-28

- **Typed split constraints are evaluated and enforced at `setup()` (schemas' `constraints` replaces `leakage_check`).** New pure `evaluate_constraints(train, val, test, *, constraints, available_attrs)` in `data/selectors.py` returns one `ConstraintResult` per declared constraint (`satisfied` / `violated` / `unavailable`, with a violation count and deduped, sorted offending uids/sources); the thin `enforce_constraints` raises `SplitConstraintError` on an `error`-severity violation **and** on an `error`-severity constraint that cannot be evaluated (never silently permits training), and logs a warning for `warn` severity. `no_train_anomalous` treats a sample as anomalous iff it carries a `category_id != 0` (category 0 = background). Data modules declare which sample attrs they can supply via the new `BaseCuvisAIDataModule.supported_attrs()` (default `{tags, category_ids}`); `_setup_from_selectors` fetches constraint-only attrs opportunistically and evaluates + enforces the file-owned `constraints` from `splits.json`. `SplitLeakageError` is now a subclass of `SplitConstraintError`; `validate_leakage` remains for existing callers. Ships the cross-language golden fixture `tests/data/fixtures/constraint_cases.json` (vendored byte-identical into cuvis-next and cuvis-next-mock, LF-normalized SHA-256 pinned in each suite).
- **Training runs can be cancelled cooperatively (`StopTrain` / `TRAIN_STATUS_CANCELLED`).** The new `StopTrain` RPC (schemas ≥0.9.0) sets a per-session `stop_event` that training honors at the next batch/node boundary: `GradientTrainer` runs stop via a `StopTrainingCallback` (Lightning `should_stop`), `StatisticalTrainer` checks the event between statistical nodes and before every batch and raises `TrainingCancelled`, and the active `Train` stream ends with a terminal `TRAIN_STATUS_CANCELLED` response. The stop flag is cleared only at `SetTrainRunConfig` (the run boundary), so a stop issued between two trainer phases of one run also cancels the not-yet-started phase instead of racing it. The parent forwards `StopTrain` to the child runtime (`orchestrator_bridge.forward_stop_train`, `RunRuntimeServicer.StopTrain`), and a client-dropped `Train` stream cancels the run the same way (RPC-termination callback + generator close), so an abandoned GUI no longer leaves a training thread holding the GPU to completion. After a run ends (complete, cancelled, or failed) the service does a best-effort `gc` + `torch.cuda.empty_cache()`; the pipeline stays resident until `CloseSession`.
- **`RestoreTrainRun` can target an existing session** (`RestoreTrainRunRequest.session_id`, schemas ≥0.9.0). Plugin resolution then runs against that session's client-pushed `LoadPlugin` catalog — previously the restore path always minted a fresh session whose catalog is empty by construction, so a trainrun whose pipeline declares `plugins:` could never restore over gRPC (it failed with "call LoadPlugin first" while no session existed to load plugins into). Flow: `CreateSession` → `LoadPlugin` per manifest → `RestoreTrainRun(session_id=...)`. A failed restore never closes a caller-provided session; the fresh-session behavior (empty `session_id`) is unchanged.
- **`GetTrainStatus` returns real progress.** Every response yielded on a session's `Train` stream is recorded as `SessionState.latest_train_response` and served by `GetTrainStatus` (was a stub returning hardcoded epoch 0 / COMPLETE); before any training it reports `TRAIN_STATUS_UNSPECIFIED` with an explanatory message.
- **Epoch-level train/val losses on the progress stream.** `ProgressStreamCallback` gained `on_train_epoch_end` / `on_validation_epoch_end` emissions whose `losses` map carries the epoch-aggregated loss keys from `trainer.callback_metrics` (e.g. `train_loss`, `val_loss`), so a client can draw a per-epoch loss curve; the per-batch metric path still filters loss keys as before.
- **`files` / `file_indices` selectors compare source paths normalized, host-independently**: backslashes count as separators, `.`/`..` collapse lexically, and Windows-looking paths (drive letter or backslashes) fold case — so a selector authored with backslashes or a different drive-letter case matches the module's enumerated sources instead of silently selecting 0 samples, and a Windows-authored `splits.json` resolves identically on a POSIX server. Comparison-only — `SampleRef.uid` derivation is untouched, so frozen splits and hashes stay stable.
- **`BaseCuvisAIDataModule.OWNS_SPLITS` class flag.** A module that enumerates a universe but does not own split semantics sets it `False`: split-less `setup("fit"/"validate"/"test")` then raises an actionable error instead of silently serving the whole universe (which let statistical initialization ingest anomalous frames); split-less `setup("predict")` keeps serving the whole universe. Default `True` preserves module-owned-splits behavior.

## 0.11.3 - 2026-07-20

- The orchestrator now resolves the `uv` executable explicitly when composing per-pipeline environments, instead of spawning a bare `uv` from the inherited PATH: a `CUVIS_UV` env override wins (a host app pins the exact binary), then `shutil.which("uv")`, then the uv wheel's `find_uv_bin()` as a last resort. When nothing resolves, `uv lock` / `uv sync` raise `UvRunnerError` naming the missing tool and the searched PATH instead of surfacing an opaque `[WinError 2]` FileNotFoundError; a stale `CUVIS_UV` pointing at a removed binary gets the same treatment at exec time.
- `resolve_git_tag` reports a missing `git` executable as a `RuntimeProjectError` naming the tool (resolving a `repo:` + `tag:` plugin source needs git on PATH), matching its existing failure contract instead of leaking a raw `FileNotFoundError`.

## 0.11.2 - 2026-07-17

- Raised the `pillow` floor to `>=12.3.0` (locked 12.3.0) for the batch of advisories fixed in Pillow 12.3.0: PYSEC-2026-2253/2254/2255/2256 (decompression-bomb checks bypassed in the PCF/BDF/GD font and FontFile paths), PYSEC-2026-2257 (Windows viewer `cmd.exe` shell injection), PYSEC-2026-3451 (coordinate out-of-bounds write), PYSEC-2026-3452 (EPS `%%BeginBinary` infinite loop), and PYSEC-2026-3453 (ImageCms heap corruption). Lets the plugins raise their own `pillow` floor without tripping the plugin/core dependency-floor audit.

## 0.11.1 - 2026-07-17

- The `download-model` CLI now provisions a complete HuggingFace cache: after fetching a checkpoint pinned to a commit revision (which `hf_hub_download` leaves without a `refs/main`), it aliases the repo's default revision to the fetched commit, so a loader that resolves the default revision offline (as SAM3's builder does) finds the snapshot instead of failing with a local-cache miss. Added tests.
- Registered the public EfficientTAM checkpoints (`download-model efficienttam_s` / `efficienttam_ti`, from `yunyangx/efficient-track-anything`) so the RTSAM2 streaming-propagation plugin resolves its weights from the shared offline cache like SAM3.
- New public dataset `Industrial_FOD_Bedding` (`dataset download Industrial_FOD_Bedding`): a 6-channel VIS+SWIR (X4) still-frame foreign-object-detection set on bedding substrate, 252 frames (193 train / 59 val), with pixel masks for 23 foreign-object classes.
- Raised the `click` floor to `>=8.4.2` for PYSEC-2026-2132, a command-injection flaw in `click.edit()`; this lets the sam3 / rtsam2 plugins raise their own `click` floor without tripping the plugin/core dependency-floor audit.

## 0.11.0 - 2026-07-15

- **Adopted the flat `TrainingConfig` (folds `TrainerConfig` in, needs `cuvis-ai-schemas>=0.8.0`).** `GradientTrainer.__init__` now takes a single `training_config: TrainingConfig` instead of separate `trainer_config` / `optimizer_config` / `scheduler_config` params, deriving the optimizer and scheduler from it and building `pl.Trainer` kwargs via `training_config.to_lightning_kwargs()`. The `TrainerConfig` re-export is removed. Flattened `configs/training/default.yaml` (the nested `trainer:` block is gone). Breaking for callers that constructed `GradientTrainer` with the old per-config params or imported `TrainerConfig` from `cuvis_ai_core.training.config`. Migration: a pre-0.8 `trainrun.yaml` with a nested `trainer:` block (or top-level `batch_size` / `num_workers`) now fails `restore-trainrun` under `extra="forbid"` — flatten the `trainer:` block into `training:`. A statistical-only run must set `training: null` (with `training` present but non-null, `restore-trainrun` builds a `GradientTrainer`).
- **Fixed: `restore-trainrun` silently dropped the LR scheduler.** The CLI restore path built `GradientTrainer` without a scheduler, so the `scheduler:` block in a trainrun YAML was ignored (only the gRPC path applied it). Deriving the scheduler from the single `training_config` fixes both paths. Added a regression test.
- **Fixed: gRPC training did not auto-enable checkpointing** when callbacks were supplied explicitly (the progress-stream path). `fit()` now enables checkpointing whenever a checkpoint callback is configured, independent of how callbacks were passed.
- **Reproducible seeding.** `restore-trainrun` and the gRPC `Train` path now call `pl.seed_everything(training.seed)` before building the pipeline and datamodule (so weight init and dataset splitting are covered), and `GradientTrainer.fit()` re-seeds as a fallback for direct users.
- **Shared model cache for sandboxed runs + a `download-model` provisioning CLI.** New `orchestrator/model_cache.py` (`model_cache_dir()` / `model_cache_env()`) points the torch cache at a shared `<cache_root>/model_cache`, resolves the HuggingFace hub cache via `hf_cache_dir()` (an operator `HF_HUB_CACHE` / `HF_HOME` wins, else the shared cache), exports `CUVIS_MODEL_CACHE_DIR`, and runs each child `HF_HUB_OFFLINE=1`; the run spawner injects these (setting `HF_HUB_CACHE` explicitly so the child's wiped HOME can't redirect it) so weight-bearing nodes resolve from that cache instead of a wiped per-run HOME. New `download-model` CLI (`[hf]` extra) pre-fetches gated or public weights into the SAME resolved HF cache (via `hf_cache_dir()`) with sha validation, so a provisioned weight lands exactly where the offline child reads it, for offline or shipped installs. `composer.resolve_cache_root()` is now public.
- **Gated weights are provisioned out-of-band, not downloaded by the child.** The run child executes untrusted plugin code, so the spawner strips the HF token env vars (`HF_TOKEN` and the legacy `HUGGING_FACE_HUB_TOKEN`) and pins `HF_TOKEN_PATH` at a per-run nonexistent scratch file so `huggingface_hub` resolves no token from the file fallback either (`HF_TOKEN_PATH` outranks `HF_HOME/token` and the `XDG_CACHE_HOME` derivation), and `HF_HOME` is dropped from the child after the shared cache is resolved. The child then loads a gated weight (e.g. SAM3) offline from the pre-provisioned cache; fetch it ahead of time with `download-model` (token supplied in that trusted context). `tests/integration/test_sandbox_seams.py` locks this policy in.
- **`Predictor.predict` gains a `stage=` parameter** (default `ExecutionStage.INFERENCE`, so existing callers are unchanged). Pass `stage=ExecutionStage.TEST` (or `VAL`) to run nodes gated to those stages via their `execution_stages`: a plain predict pass then fires the pipeline's metric nodes, whose accumulated results can be read off the node afterward, no hand-rolled forward loop.
- **`Predictor.predict` gains a `collect_ports=` parameter** (default `None`, unchanged behavior). Pass a set of port names to retain only those outputs and move each to CPU per batch, so `collect_outputs=True` over a full dataset no longer accumulates device tensors and exhausts GPU memory.
- **Load a data split from a committed `splits.json`.** A datamodule's `splits.splits_path` loads that file as the base `DataSplitConfig`; each non-empty inline stage (`train`/`val`/`test`/`predict`) overrides the file's stage, while `leakage_check` and `universe_hash` are file-owned. `restore-trainrun` absolutizes a trainrun-relative `splits_path` against the trainrun directory before construction (resolved at entry so it never depends on Hydra's runtime CWD), and the gRPC `RestoreTrainRun` path does the same; a raw gRPC `Train` request with a relative `splits_path` (no trainrun base dir) is rejected with `INVALID_ARGUMENT`.
- **Sessionless pipeline visualization.** `GetPipelineVisualization` accepts `config_content` (pipeline YAML) and renders the node graph straight from the config, with no session, node build, or plugin env, so a client can preview a pipeline the moment it is selected. `CuvisPipeline` also gains an inline-SVG `_repr_html_` for Jupyter. The sessionless render is size/complexity-capped and runs `dot` under a hard timeout (falling back to DOT source when the binary is missing or slow); an oversize config is rejected with `INVALID_ARGUMENT`.
- **New public dataset `Industrial_FOD_Lentils`** (`dataset download Industrial_FOD_Lentils`): the full industrial foreign-object-detection HSI set on a lentil conveyor (15 merged XMR CU3S sessions, 1,136 frames / 696 annotated), with pixel-level COCO masks for 7 foreign-object classes.
- **`Inference` RPC no longer falls back to returning all outputs** when the requested `output_specs` match only non-serializable metadata (e.g. a `band_info` dict). Such a request now returns an empty response (with a warning) instead of silently substituting every serializable output, so a client that asked for a specific spec gets a truthful answer rather than an unrequested payload.
- Added `samples_per_frame` to `BaseCuvisAIDataModule`, so every data module inherits within-epoch
  train multiplicity: each training sample is repeated N times per epoch (train split only; default
  1 is a bit-for-bit no-op). Applied in `train_dataloader` via a map-style repeat dataset, so
  `len(train_dataloader().dataset)` is `N * frames` while the `train_ds` property stays the frame
  count; validation, test, and predict loaders are untouched.

## 0.10.1 - 2026-07-13

- `GradientTrainer` now logs epoch-pooled metrics (`POOLED_METRIC_NAMES`) via PyTorch Lightning's
  native metric-object logging: it logs each node's live `torchmetrics.Metric` (from the new
  `pooled_metrics()`) with `on_epoch=True`, so Lightning computes a single pooled value and resets it
  at epoch end (exact and batch-size-invariant). Replaces the manual `_log_epoch_metrics()` /
  `on_validation_epoch_end` / `on_test_epoch_end` / `compute_epoch_metrics()` path. A node that
  declares `POOLED_METRIC_NAMES` without a `pooled_metrics()` method now raises at trainer
  construction instead of silently dropping the metric.

## 0.10.0 - 2026-06-23

- **Breaking:** collapsed the `NodeRegistry` plugin-registration API. `register_plugins(path)` ->
  `register_plugin(path)` (now returns `None`); the redundant `register_plugin(name, config)` and
  its `_parse_config_dict` helper are removed (a caller holding a manifest dict parses it via
  `parse_plugin_manifest` first). The dict entry points are renamed `register_preinstalled` ->
  `register_plugins_installed` and `register_catalog_entries` -> `register_plugins_catalog`;
  `register_plugins_installed` is now atomic (a failed import mid-set rolls back the whole call).

## 0.9.0 - 2026-06-23

- **Breaking:** `proto_to_numpy` / `proto_to_tensor` are now context managers. They yield the array/tensor and release the backing shared-memory block on exit, so callers must use them in a `with` block (`with proto_to_numpy(tensor) as arr: ...`) instead of calling them as plain functions. The lifetime contract is what makes zero-copy shared-memory reads safe.
- Added shared-memory tensor support to the gRPC server, consuming the schemas `Tensor.shm_ref` / `ShmRef` contract: when a tensor carries a shared-memory reference the server maps it instead of copying the bytes through the channel, with a transparent fallback to inline `raw_data`. Wired through the inference and introspection services and the orchestrator spawner.
- Floors `cuvis-ai-schemas[proto]>=0.7.0` (the release carrying the shared-memory contract).

## 0.8.0 - 2026-06-19

- **Breaking:** the client now owns plugin loading and `LoadPlugins` collapses to a singular `LoadPlugin`. The
  orchestrator now resolves a pipeline's `plugins:` against the session's client-pushed
  `registered_plugins` (`_resolve_plugins(pipeline_config, session, ...)` builds the catalog from those
  via `parse_plugin_manifest` and calls the new `plugin_resolver.resolve_against_catalog`); the
  server-side `*/plugins` directory scan for resolution (`_plugins_dirs_for_session`) and the
  post-compose `_mirror_plugin_catalog` are gone. So `LoadPlugin` is a prerequisite of `LoadPipeline`:
  a pipeline naming an unregistered plugin fails with `FAILED_PRECONDITION` (new
  `PluginsNotRegisteredError`) telling the caller to `LoadPlugin` it first. The plugin RPC is now
  singular: `plugin_service.load_plugin` parses one manifest from `config_bytes` (not a JSON list),
  returns `LoadPluginResponse(registered_plugin, error)`, and rejects a local plugin whose `path` is
  not absolute (the server cannot resolve a client-relative path). The in-process CLI path
  (`restore-pipeline --plugins-dir`) is unchanged: `resolve_pipeline_plugins` still scans a directory
  via `_build_catalog`, which now inlines the per-file load + cross-dir duplicate-name guard (schemas'
  `load_plugin_manifests` was removed). The git/local manifest variants are renamed
  `GitPluginManifest`/`LocalPluginManifest` -> `GitPluginSource`/`LocalPluginSource` (the source, not a
  kind of manifest; `PluginManifest` stays the union).
- **Breaking:** adapted to the cuvis-ai-schemas plugin-schema "capabilities" rename, which drops the multi-plugin manifest wrapper and renames the catalog/plugin types. `orchestrator/catalog.py` is now `orchestrator/plugin_capabilities.py` (re-exports `NodePortSpec`, `PluginCapabilities`, `PluginCapabilityEntry`; `load_catalog_entry(name, dict)` -> `load_capabilities(config_dict)`). The resolver, node registry, orchestrator bridge, runtime project, composer, run-runtime service, provision, restore, and plugin-fixer consume bare single-plugin manifests (`PluginManifest` union, `.capabilities`) keyed by `manifest.name`; `NodeRegistry.register_plugins(path)` loads one bare manifest. The gRPC plugin service builds `PluginInfo(capabilities=...)` and reads each plugin's `capabilities` for the palette (filtering `data_module` entries). `InitializeSession.resolved_plugins_json` is a JSON list of manifests, decoded back to a `name -> manifest` dict. `scripts/emit_metadata.py` drops the `--plugin` flag and rewrites the bare top-level `capabilities:` list (data-module entries left untouched). The `cuvis_ai_test_nodes` fixture manifest moved to the bare shape. Floors `cuvis-ai-schemas` to the release carrying this change.
- **Breaking:** trainrun pipelines are referenced, not inlined. `TrainRunConfig.pipeline` is now a path string (matching the schemas change). `restore_trainrun` resolves it relative to the trainrun file's directory (`_resolve_pipeline_reference`, trying the trainrun dir, the `configs/` root, and CWD, with an optional `.yaml` suffix) and loads the referenced `PipelineConfig`. The gRPC `RestoreTrainRun` path resolves the reference (with a `<name>_pipeline.yaml` sibling fallback) and builds against the session's `NodeRegistry`; `SaveTrainRun` writes the live pipeline to a `<name>_pipeline.yaml` sibling and stores the reference; the orchestrator loads the referenced pipeline to learn its plugin set. Inline pipelines are rejected at parse with a fix-it hint. The two bundled trainrun configs (`gradient_based`, `statistical_based`) drop their Hydra `@pipeline` group composition for a top-level `pipeline:` reference.
- **Breaking:** reworked plugin registration to a single import-only path and added provisioning helpers. Dropped the in-process
  clone / `uv pip install` / `sys.path` plugin loader: `load_plugin` / `load_plugins` and the
  clone/install internals are gone. In-process registration is now `register_plugins(manifest)` /
  `register_plugin(name, config)`, which resolve a manifest and delegate to the same import-only
  `register_preinstalled` the orchestrator child already uses, so in-process and the child register
  through identical code. A plugin that isn't installed raises a guided `ModuleNotFoundError` pointing
  at the `provision` command. New `provision` CLI + `cuvis_ai_core.utils.provision`
  (`resolve_install_specs` / `format_install_command` / `provision_environment`) turn a pipeline's
  `plugins:` + `--data-module` into `uv pip install` specs (git plugins pinned to their manifest tag,
  `--pin` for a commit sha), an env file (`--requirements <file>`: `.toml` pyproject-shaped or `.txt`),
  or an in-kernel `%pip install` for notebooks. `_plugin_source_entry` gained a `ref="tag"|"sha"`
  argument (default `sha`, so the composer's child pyproject is unchanged).
- Added pluggable DataModules and removed the cuvis SDK from core. The SDK-free
  `cuvis_ai_core.data.datamodule.BaseCuvisAIDataModule` (split resolution + the four
  `*_dataloader()` methods + `validate_params`) and `create_data_module(registry, data_config)`. A
  concrete DataModule now ships from a plugin (see `cuvis-ai-dataloader`), registered as a
  `kind: data_module` manifest entry; core ships no concrete DataModules. The base contract is
  `enumerate(required_attrs)` (the attributed `SampleRef` universe) + `build_dataset_from_refs(refs)`
  for selector splits, or `build_stage_dataset(stage)` for module-owned splits; `DataStage` enum
  names the Lightning setup stages.
- Added composable selector resolution with a leakage guard. New `data/selectors.py`
  (`resolve_selectors`, full `files/file_indices/dir_indices/stems/glob/tag/categories/all/union/
  except/intersect` algebra, keyed on `SampleRef.uid`, order-preserving, rejects negative/out-of-range
  indices and zero-match selectors; `validate_leakage` raises `SplitLeakageError`) and
  `data/splits_io.py` (load + shape-validate a `splits.json`, `universe_hash` fingerprint +
  `verify_universe` for committed `dir_indices`). `setup()` resolves each stage against
  `enumerate()`, runs the configurable leakage guard (`DataSplitConfig.leakage_check`, default
  `error`), then builds per-stage datasets. `expand_range_selectors` still expands `"a-b"` ranges
  inside `file_indices`/`dir_indices` ids.
- Fixed `restore-trainrun --mode train` reading the nonexistent `data.val_ids`/`.test_ids`
  (AttributeError): validation/test are now gated on the resolved `val_ds`/`test_ds`. `restore-trainrun`
  gained `--plugins-dir` (and a `restore_trainrun(plugins_dirs=...)` parameter) to match
  `restore-pipeline`.
- Added a `data_modules` registry and kind routing to `NodeRegistry`. `register_preinstalled` (the
  shared core) routes each provides entry by its static `kind`: `data_module` entries register into
  `data_modules[DATA_MODULE_NAME]` (globally unique, asserts the class `DATA_MODULE_NAME` matches the
  manifest), `node` entries into `loaded_plugin_nodes` as before. The node palette
  (`ListAvailableNodes`) and the pipeline-plugin resolver coverage now filter to `kind == "node"`, so
  a loader-only plugin emits no palette nodes and does not trip the "provides no nodes" warning.
- Changed the two DataModule construction sites to dispatch through the registry: `training_service` and `restore.py` no longer
  hardcode `SingleCu3sDataModule`; both dispatch via `registry.data_modules[data_config.data_module]`.
  `restore-pipeline` inference is now generic over any DataModule (`--data-module` + repeatable
  `--data-arg key=value`; the legacy `--cu3s-file-path` / `--processing-mode` /
  `--annotation-json-path` / `--measurement-indices` flags are removed). Deleted
  `data/datasets.py` + `data/coco_labels.py` (moved to the `cuvis-ai-dataloader` plugin, refactored
  onto the base); `data/rle.py` stays (sibling consumers).
- Removed the last `import cuvis` from `grpc/helpers.py`: `PROCESSING_MODE_MAP` values are plain strings and
  `proto_to_processing_mode` returns a `str`; the cu3s reader coerces to the SDK enum at its own
  boundary. Core now imports no `cuvis` SDK (`pyproject` drops `cuvis`, `scikit-image`,
  `dataclass-wizard`; `pycocotools` stays for `rle.py`).
- Added orchestrator dependency isolation for data plugins. The child-env composer emits `pkg[extras]` in
  `[project].dependencies` (keyed off the activated data module's extras) while keeping the bare
  package name for `[tool.uv.sources]`; the resolver unions the data-module plugin into the compose
  set, and `LoadPipeline` / `RestoreTrainRun` carry the selected `data_module` so extras resolve at
  compose time. A `tiff_paired` run never pulls a cu3s module's `cuvis`. `COMPOSER_SCHEMA_VERSION`
  bumped to invalidate stale caches.
- Consumes `cuvis-ai-schemas`' new `DataConfig {data_module, splits, batch_size, num_workers, params}`
  + `DataSplitConfig` + `CatalogNodeEntry.kind/data_module_name/extras` + the additive
  `LoadPipelineRequest.data_module` field. `forward_load_pipeline` reads that bare name (not a full
  `DataConfig`) and forwards it to the composer; the child's `load_pipeline` ignores it (the pipeline
  graph never needs a data module, only a run does).
- Changed the parent/child runtime bridge to run uncapped: the orchestrator's gRPC channel to the child runtime
  drops its 300 MB cap to `-1` (unlimited), matching the child server (which already binds unlimited),
  so large tensor batches no longer risk `RESOURCE_EXHAUSTED` crossing the bridge. The public
  `production_server` keeps the only enforced `GRPC_MAX_MSG_SIZE` limit, at the real trust boundary.
- Fixed `plugin_resolver._union_data_module_plugin` silently doing nothing for an unknown data module: it now
  raises `ValueError` when no registered plugin provides the requested data
  module, mirroring `restore._load_data_module_plugin`; the gRPC `LoadPipeline` path surfaces it as
  `INVALID_ARGUMENT`, with a hint pointing at `--plugins-dir` (CLI) or `LoadPlugin` (gRPC).

## 0.7.1 - 2026-06-10

- **Security:** raised dependency floors for transitively-pulled packages so downstream plugins inherit the fix instead of pinning each individually: `gitpython>=3.1.50` (CVE-2026-42215 / 42284 / 44244, GHSA-mv93-w799-cj2w), plus new direct floors `idna>=3.18` (CVE-2026-45409), `urllib3>=2.7.0` (PYSEC-2026-141 / 142), and `aiohttp>=3.14.1` (CVE-2026-34993 / 47265). Re-locked `uv.lock`.

## 0.7.0 - 2026-06-09

- Added the **child-env-per-run orchestrator** (new `cuvis_ai_core/orchestrator/` package): `cache_key` (a structured per-run venv key), `runtime_project` (generates the child `pyproject.toml`), `composer` (atomic build+publish via `filelock`, `uv lock` / `uv sync`, cache hits and broken-dir recovery), `spawner`, `venv_paths`, `uv_runner`, and `catalog`; plus `grpc/orchestrator_bridge.py`. The child runtime becomes the server's **sole** execution path — `LoadPipeline` / `Inference` / `Train` / `RestoreTrainRun` route through the orchestrator unconditionally.
- Added the **child runtime** (`cuvis_ai_core/run_runtime/`, run via `python -m cuvis_ai_core.run_runtime`); its `InitializeSession` registers the resolved plugin set via `NodeRegistry.register_preinstalled`, which imports already-installed plugin packages without re-installing, cloning, or mutating `sys.path`.
- **Breaking:** `LoadPlugins` is now **register-only** — it registers catalog entries instead of installing/importing; `SessionState.loaded_plugins` → `registered_plugins`. A pipeline that omits the mandatory `plugins:` field hard-fails with a fix-it pointer to the new `suggest-plugins-fix` CLI (`plugin_fixer.py`).
- Added **pipeline-driven plugin resolution**: the pure `plugin_resolver.resolve_pipeline_plugins(...)` materialises only the bare names declared in the pipeline's `plugins:` field.
- Changed `list_available_nodes` to read the inline node catalog from each manifest entry (no plugin imports); dropped the import-based fallback. New `scripts/emit_metadata.py` regenerates a manifest's inline catalog.
- **Breaking (CLI):** removed the legacy `--plugins-path` flag; `--plugins-dir` (the plugins directory + the pipeline's `plugins:` field) is the sole loader flag.
- **Breaking:** `SetTrainRunConfig` now requires an existing pipeline (no embedded pipeline section).
- **Breaking:** ports are one `PortSpec` each. `Node.INPUT_SPECS` / `OUTPUT_SPECS` are typed `dict[str, PortSpec]`; node init rejects list-form specs and a `variadic=True` output spec with a clear migration error. The pipeline accumulates a fan-in list only for `variadic` input ports.
- Changed `NodeInfo` construction and `scripts/emit_metadata.py` to the single-spec form (`map<string, PortSpec>` / `dict[str, CatalogPortSpec]`), carrying `variadic`. Dropped the `_unwrap_spec` list-normalization from the pipeline visualizer.
- Realigned plugin loading to the bare-name manifest flow (resolver, plugin config, restore) and removed the standalone gRPC plugin-management example.
- Reworked `node_registry` to two instance dicts: `plugin_catalog` (every known plugin's config, the single config source) and `loaded_plugin_nodes` (`{class_name -> node class}`, renamed from `plugin_registry`). Dropped the redundant `plugin_configs` dict, the unused `cache_dir` / `plugin_class_map` fields, and the standalone `pipeline/restore_preinstalled.py` module (folded into `NodeRegistry.register_preinstalled`). A plugin is "loaded" iff its classes are in `loaded_plugin_nodes`, so `clear_plugins` now clears both dicts and a loaded plugin's catalog config can't be silently replaced. The rename reaches `cuvis_ai_schemas.is_plugin`, so the `cuvis-ai-schemas[proto]` floor is bumped to `>=0.5.1`. Re-export the `cuvis_ai_core_pb2` type stub from cuvis-ai-schemas so the proto types have a single source of truth.
- Orchestrator robustness: child-runtime spawn timeouts are env-configurable; child stdout/stderr is routed to files (not `subprocess.PIPE`); relative config paths resolve against the server cwd; local plugins are pinned by `[project]` name rather than manifest key; the child env keeps `LD_LIBRARY_PATH` (dropping it as a CUDA var made the child interpreter exit 127 before Python ran on runners that resolve libs via it).
- Extended `scripts/audit_plugin_deps.py` for per-plugin CI and bumped stale dependency floors; added the `.github/workflows/dep_compat.yml` host-floor check and synced `uv.lock`. Added a `ruamel.yaml` dev dependency for the comment-preserving metadata emitter.
- Pipeline serialization now carries the declared `plugins:` field, so a saved pipeline keeps the mandatory field and reloads under the new contract: the builder records the declared plugin names and `serialize()` re-emits them.
- The per-run composer resolves for the composing host: the generated runtime `pyproject.toml` declares the host as a uv `required-environments`, so the child venv installs a wheel that exists for it. On Windows this backtracks `cuvis-il` to 3.5.0 (3.5.3.x ship manylinux-only wheels, no `win_amd64`); on Linux it keeps the latest.
- Orchestrator lifecycle hardening: server shutdown closes every open session so its child runtime is terminated instead of leaking as an orphaned subprocess; each session's per-run scratch root is removed on close; the in-process composer lock map is a `WeakValueDictionary` (no per-build leak on a long-lived server); the child-env deny-list covers more credential carriers.
- Re-registered the `Lentils` public dataset (`cubert-gmbh/XMR_Lentils`, `target_dir: Lentils`) so `uv run dataset download Lentils` lands the single-session test cube at `data/Lentils/Lentils_000.cu3s`, the path the training-backed tests read.

## 0.6.0 - 2026-05-11

- **Breaking**: Renamed the lentils public-dataset entry. `PublicDatasets.download_dataset("Lentils_Anomaly" | "lentils")` no longer resolves; use `Demo_Industrial_FOD_Lentils` / `demo_industrial_fod_lentils`, which points at the superseding HuggingFace repo [`cubert-gmbh/XMR_Demo_Industrial_Foreign_Object_Detection_Lentils`](https://huggingface.co/datasets/cubert-gmbh/XMR_Demo_Industrial_Foreign_Object_Detection_Lentils) (~6 GB; 69-frame XMR CU3S session with Dinomaly companion pipeline featured in the AdaClip tutorial and the docs dataset catalog). The legacy `cubert-gmbh/XMR_Lentils` repo is no longer referenced from the catalog and ships no companion pipeline; users still needing it can `snapshot_download(repo_id="cubert-gmbh/XMR_Lentils", repo_type="dataset", ...)` directly.
- Removed the post-download `lentils -> Lentils` symlink / `copytree` fallback in `download_data_cli`. It existed only to bridge case-insensitive access to the old `XMR_Lentils` target_dir; the new entry's `target_dir` matches its alias, so no remapping is needed.
- Exposed `download_data_cli` as the `dataset` console script via `[project.scripts]`. The function's docstring has long advertised a `uv run dataset` entry point, but the script was never registered — `uv run dataset list` / `uv run dataset download <name>` now work after `uv sync`. Promoted `click` from a transitively-assumed import to a declared dependency (`click>=8.0`) so the CLI works in minimal envs that don't pick `click` up via `jupyterlab` or similar.

## 0.5.3 - 2026-05-11

- Updated `PublicDatasets` entry for `Blood_Perfusion` to point at the renamed HuggingFace repo `cubert-gmbh/XMR_Demo_Blood_Perfusion` (was `cubert-gmbh/XMR_Blood_Perfusion`); `download_dataset("blood_perfusion", ...)` against `0.5.2` 404s on HuggingFace. Local `target_dir` renamed to `XMR_Demo_Blood_Perfusion` to match the `Demo_Object_Tracking` peer entry. Users with an existing `<download_path>/XMR_Blood_Perfusion/` folder can rename it in place to avoid re-downloading ~7 GB.

## 0.5.2 - 2026-05-05

- Fixed `PipelineVisualizer` crash (`AttributeError: 'list' object has no attribute 'dtype'`) when rendering pipelines that contain nodes with variadic input ports declared as `list[PortSpec]` (e.g. `TensorBoardMonitorNode.INPUT_SPECS["artifacts"]`). The visualizer now mirrors the `isinstance(spec, list): spec = spec[0]` normalization that `cuvis_ai_core/pipeline/pipeline.py` applies in seven other call sites, via a new `_unwrap_spec` helper threaded through `_resolve_port_spec`, `_port_dots_html` (the failing site), and `_format_port_spec`.
- Added regression tests that render a pipeline with a variadic-port node via `to_graphviz` / `to_graphviz(show_port_types=True)` / `to_mermaid` and direct-test the unwrap helper.

## 0.5.1 - 2026-05-05

- Bumped stale `pyproject.toml` dependency floors to align with `uv.lock`, preventing the plugin loader's in-process `uv pip install` from upgrading the live venv on Windows where packages with loaded native extensions (Pillow `_imaging.pyd`, lxml `etree.pyd`) fail with "Access is denied".

## 0.5.0 - 2026-04-30

- Added `NodeCategory`, `NodeTag`, and `_icon_name` ClassVars on `Node` base, with `get_category()` / `get_tags()` / `get_icon_name()` accessors. Defaults to `NodeCategory.UNSPECIFIED` and an empty tag set so unannotated subclasses still compile.
- Added `cuvis_ai_core/utils/icon_helpers.py` with a per-node SVG → schemas-default icon resolution chain backing `NodeInfo.icon_svg`.
- Added `MissingNodeMetadataWarning`: pipelines emit a once-per-class warning when a node lacks explicit `_category` / `_tags`, including a copy-pasteable remediation hint with concrete `NodeCategory` / `NodeTag` examples. `frozenset({NodeTag.UNSPECIFIED})` is treated as missing.
- Changed `list_available_nodes` gRPC to populate `NodeInfo.category`, `tags`, and `icon_svg`. Class lookup runs in its own try-block so a lookup failure no longer crashes port-spec extraction; metadata extraction is independently safe and falls back to `(UNSPECIFIED, [], unspecified.svg)` on any per-node error.
- Added `style="card"` mode to `PipelineVisualizer.to_graphviz`: rounded category-coloured cards via Graphviz HTML-table labels, with per-port colored dots wired through HTML `PORT` anchors so each edge attaches to a specific port (no bundled multi-edges) and per-edge dtype colors from `cuvis_ai_schemas.extensions.ui.port_display`.
- **Breaking**: Removed the legacy `style="classic"` visualizer mode along with its `node_shape`, `node_colors`, and `node_type_resolver` knobs. Card layout is now the only output.
- Repointed `resolve_display` and `is_plugin` from the deleted local `cuvis_ai_core/pipeline/node_display.py` to the canonical `cuvis_ai_schemas.extensions.ui.node_display`. The schemas-side `is_plugin` reads only from `registry.plugin_registry` — the local copy's `__display__["plugin"]` opt-in is gone (no production consumers).
- Bumped `cuvis-ai-schemas` floor to `>=0.4.0` from PyPI; removed the editable `schemas-icons` worktree path source.
- Added `Demo_Object_Tracking` public dataset entry (XMR multi-person tracking demo) with `demo_object_tracking` snake-case alias.
- Added hyphen-form normalisation at dataset-name lookup so every dataset accepts both underscore and hyphen forms (e.g. `Demo-Object-Tracking`, `blood-perfusion`); a single `PublicDatasets._normalize` helper applied in `download_dataset` and `get_target_dir`.
- Fixed `_convert_port_spec_to_proto` so `PortSpec(dtype=torch.Tensor, …)` resolves to `D_TYPE_UNSPECIFIED` instead of raising; previously the dedicated branch was shadowed by a `hasattr(spec.dtype, "dtype")` check because `torch.Tensor` exposes a class-level `dtype` descriptor.
- Consolidated the dtype → proto dispatch into `cuvis_ai_core.grpc.helpers.dtype_to_proto`; the port-spec converter now delegates so the two paths cannot drift.
- Fixed `Predictor.predict()` tqdm progress bar inside Jupyter kernels by switching to `from tqdm.auto import tqdm` and short-circuiting `_should_disable_progress_bar()` when `IPython.get_ipython()` is not None, before the TTY check.
- Widened `requires-python` to `>=3.11, <3.14` so the package installs under Python 3.12 and 3.13 in addition to 3.11.
- Updated package description to "Cuvis.AI Core Framework" to align with the umbrella-framework branding.
- Bumped `softprops/action-gh-release` from v2 to v3 in the PyPI release workflow (folded in from #29).
- Refreshed README badges to flat-square style with reference-link form.

## 0.4.1 - 2026-04-22

- Removed the SHA-256 hash from the `torchvision==0.26.0+cu128` manylinux_x86_64 wheel entry in `uv.lock`, matching the existing unhashed precedent for the aarch64 and win_amd64 torchvision wheels. PyTorch's R2 CDN periodically re-publishes wheels under the same URL with slightly different build metadata, which drifts the sha256 and breaks every CI job at `uv sync`; this normalization eliminates the recurring hash-mismatch failure for torchvision.
- Updated README logo reference to the `github.com/.../blob/...?raw=true` form for the cuvis.sdk banner image.
- Retitled the README to "Cuvis.AI Core" and added a Cuvis.AI umbrella-framework introduction; reframed the cuvis-ai-core description as the infrastructure layer beneath Cuvis.AI. Capability bullets unchanged.

## 0.4.0 - 2026-04-22

- Fixed `_convert_port_spec_to_proto` so `PortSpec(dtype=torch.Tensor, …)` (the generic-tensor marker) resolves to `D_TYPE_UNSPECIFIED` instead of raising "Unsupported numpy dtype"; the dedicated branch was previously shadowed by a `hasattr(spec.dtype, "dtype")` check because `torch.Tensor` exposes a class-level `dtype` descriptor. Nodes declaring generic-tensor ports (e.g. `CU3SDataNode.INPUT_SPECS["cube"]`) now return populated port specs from `ListAvailableNodes`.
- Added unit tests for `_convert_port_spec_to_proto` covering torch dtypes, the `torch.Tensor` marker, numpy scalar classes, Python builtins, unsupported inputs, and symbolic shape dimensions.
- Consolidated the dtype → proto dispatch into a single public helper `cuvis_ai_core.grpc.helpers.dtype_to_proto`. `_convert_port_spec_to_proto` now delegates to it so the port-spec converter and future tensor serializers cannot drift. Added direct unit tests for `dtype_to_proto` covering every dispatch branch.

## 0.3.4 - 2026-04-10

- Added `Node.cleanup()` virtual method for releasing runtime resources held by individual nodes.
- Added `CuvisPipeline.cleanup()` that tears down nodes in reverse order, clears validation and profiling caches, and resets the graph.
- Added `SessionManager.set_pipeline()` that cleans up the previous pipeline before attaching a replacement, preventing GPU memory leaks on pipeline swap.
- Fixed gRPC session teardown to eagerly release GPU-backed resources via `gc.collect()` and `torch.cuda.empty_cache()` instead of waiting for deferred garbage collection.
- Fixed `close_session()` to explicitly nullify trainer, pipeline, and config references so they become eligible for immediate collection.
- Changed `SetupPipeline` and `RestorePipeline` gRPC handlers to route through `SessionManager.set_pipeline()` instead of directly assigning `session.pipeline`.
- Added tests for session pipeline cleanup, pipeline replacement cleanup, and pipeline introspection teardown.

## 0.3.3 - 2026-04-09

- Switched from `opencv-python` to `opencv-python-headless` to avoid file-locking conflicts when plugins install headless variant at runtime on Windows.
- Increased default gRPC max message size from 200 MB to 300 MB to match the client default.

## 0.3.2 - 2026-04-09

- Fixed torchvision wheel hash mismatch caused by inconsistent PyTorch CDN content across regions.

## 0.3.0 - 2026-04-01

- Added `cuvis_ai_core.training.Predictor` with predict-mode datamodule inference support and progress reporting that disables cleanly in non-interactive environments.
- Added automatic per-node runtime profiling APIs, summary formatting utilities, and gRPC profiling service endpoints for pipeline execution.
- Added public dataset download helpers and CLI-facing exports in `cuvis_ai_core.data`.
- Added RLE and video data utilities, hardened COCO mask decoding against swapped or missing canvas sizes, and guarded video datamodule setup against predict-time reinitialization.
- Changed gRPC pipeline discovery and lookup to use `pipeline_path` values, with path validation and alignment to the released schema field names.
- Added inference parsing support for `rgb_image`, `frame_id`, `mesu_index`, and optional `BoundingBox.object_id` values in batch inputs.
- Improved pipeline node-state serialization behavior, extra pipeline input handling, and restore utilities for long-running inference workflows.
- Switched core schema resolution to the published `cuvis-ai-schemas>=0.3.0` package and removed the local editable override from dependency wiring.
- Updated CI and release workflows to use `codecov/codecov-action@v6`, `actions/upload-artifact@v7`, and `actions/download-artifact@v8` while preserving container git safe-directory handling.

## 0.2.0 - 2026-02-27

- Added recursive pipeline discovery to find configs in subdirectories (e.g., `anomaly/adaclip/baseline`)
- Added pipeline names as relative paths from base directory instead of bare stem
- Added `TRAINABLE_BUFFERS: tuple[str, ...]` class attribute on `Node` base class
- Added `__init_subclass__` hook that validates `TRAINABLE_BUFFERS` is a tuple of strings at class definition time
- Changed `freeze()` and `unfreeze()` to iterate `TRAINABLE_BUFFERS` for automatic buffer↔parameter conversion
- Added `@grpc_handler` decorator for unified exception-to-gRPC-status mapping across all services
- Added `get_session_or_error()` and `require_pipeline()` gRPC validation helpers in `error_handling.py`
- Added session `fps` metadata property to `CuvisDataset`
- Added spectral radiance processing mode with dark-reference validation in `CuvisDataset`
- Added `@grpc_handler` to 7 service methods that were missing it (close_session, get_parameter_schema, validate_config, list_loaded_plugins, get_plugin_info, list_available_nodes, get_pipeline_visualization)
- Fixed `Pipelinees` typo — renamed to `Pipelines` across gRPC stubs, services, helpers, and tests (upstream fix in cuvis-ai-schemas PR #8)
- Changed all 8 gRPC service files to use `@grpc_handler` decorator, replacing inline try/except blocks
- Changed training configs to use `cuvis-ai-schemas` as single source of truth
- Changed `NodeConfig` usage from `params` to `hparams` across core
- Removed duplicate proto definitions now owned by `cuvis-ai-schemas`
- Removed `VALIDATE` compatibility code from execution stage handling
- Renamed `Node.freezed` to private `_frozen` attribute with read-only `frozen` property
- Removed dead code and fixed stale docstrings

## 0.1.3 - 2026-02-11

- Added changelog validation step in release workflow
- Added labels and commit-message prefixes to Dependabot configuration

## 0.1.2 - 2026-02-09

- Added input_specs and output_specs fields to NodeInfo for port validation
- Added NodeRegistry.get_builtin_class() for direct builtin node class access
- Added testable helper functions in git_and_os.py for plugin loading
- Added variadic port and optional port flag support in gRPC protocol
- Added automatic dtype and shape extraction from node port specs
- Added GitHub Actions CI workflow with testing, type checking, linting, and security
- Added automated PyPI release workflow with TestPyPI and production publishing
- Added Dependabot configuration (excludes PyTorch for CUDA compatibility)
- Added Codecov integration with 80% coverage target
- Added security scanning with pip-audit, detect-secrets, and bandit
- Added PyPI package metadata with classifiers and SPDX license identifier
- Added Apache License 2.0
- Changed NodeRegistry.load_plugin to use testable helper functions
- Improved plugin spec dtype handling for better type safety
- Changed Python version references to 3.11 across tooling
- Changed project URLs from GitLab to GitHub
- Fixed plugin installation and dependency management
- Fixed restore pipeline with improved error handling
- Fixed path string handling in coco_labels.py for Windows compatibility

## 0.1.1 - 2026-01-26

- Fixed plugin installation by auto-installing dependencies from pyproject.toml
- Improved error messaging for plugin-related issues
- Added visualization-extension input parameter for restore pipeline
- Added plugin support in pipeline loading with optional node registry parameter

## 0.1.0 - 2026-01-23

- Added initial repository with framework extracted from cuvis-ai monolith
- Added core components: Base Node, Pipeline, Training framework, gRPC services, NodeRegistry
- Added plugin system with Git and local filesystem support
- Added Pydantic-validated plugin configuration
- Added session-scoped plugin isolation with gRPC plugin management
- Added plugin management RPCs: LoadPlugins, ListLoadedPlugins, GetPluginInfo, ClearPluginCache
- Added cache management for Git repositories with version pinning
- Added 422 tests migrated from cuvis-ai with comprehensive fixtures
- Added modular service architecture with 8 service modules
- Fixed DataLoader access violation with num_workers=0
- Fixed gRPC single-threaded compatibility
