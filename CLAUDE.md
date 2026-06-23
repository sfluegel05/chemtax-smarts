# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Rust binary + library (`chemtax-smarts`) that downloads a chemical-taxonomy dataset from Zenodo and evolves a one-vs-rest SMARTS classifier for every label of every classification head the dataset declares. The actual genetic algorithm lives in the external `smarts-evolution` crate (git dependency); this repo is the experiment harness around it: dataset download, parquet loading, fold sampling, task planning/sharding, and results logging.

Three datasets are supported, selected by the required `--dataset` flag and described by static `DatasetSpec`s in `download.rs`: `npclassifier` (3 heads, Zenodo 19701295), `classyfire` (9 heads, Zenodo 20472700), and `chebi` (1 head, **local — no Zenodo record**). The *number and names of heads come from the dataset's `vocabulary.json` at runtime*, not from hardcoded structs — the code is generic over head count.

Each `DatasetSpec` carries a `DatasetSource` (`download.rs`): `Zenodo { record_id, doi }` (downloaded on demand) or `Local` (files must already exist in `--data-dir`, never downloaded). The `chebi` dataset is `Local`: its parquet splits + `vocabulary.json` are produced from `data/chebi/{classes.txt,splits_chebi248.csv,data.pkl}` by `scripts/convert_chebi.py` (Python, needs pandas/rdkit/pyarrow — the frame holds RDKit `Mol` objects in a pickle, which Rust can't read, so this preprocessing step is unavoidable). A `Local` run aborts with a "run scripts/convert_chebi.py first" message if the generated files are missing.

## Commands

```bash
# Build (release flags matter: native CPU + fat LTO; debug builds are far slower at evolution)
RUSTFLAGS="-C target-cpu=native" cargo run --release -- --dataset npclassifier --data-dir data/npclassifier --output-dir artifacts-npclassifier

cargo test --all-targets --all-features      # full test run (mirrors CI)
cargo test <name>                            # single test by substring
cargo clippy --all-targets --all-features -- -D warnings   # CI fails on any warning
cargo fmt --check                            # CI fails if unformatted
```

CI (`.github/workflows/ci.yml`) runs fmt, clippy, shellcheck (`slurm/lrc/*.sh dist/nats/*.sh`), test, and tarpaulin coverage. It pins Rust `1.95.0`; the crate's MSRV is `1.88` (edition 2024).

## Lint constraints (these are hard errors, not style preferences)

`Cargo.toml` denies `missing_docs`, all of clippy `all`/`pedantic`/`cargo`, plus `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`. `lib.rs` adds `#![forbid(unsafe_code)]`. Practical consequences when editing:

- Every public item needs a doc comment. Fallible public fns need a `# Errors` section.
- No `.unwrap()`/`.expect()`/`panic!()` in non-test code — return `Result` with an `ExperimentError` variant instead. Test code (`#[cfg(test)]`, `test_support.rs`) is exempt.
- Numeric casts go through helpers like `util::usize_to_u64` rather than `as`, to satisfy pedantic cast lints.

## Architecture

Entry: `main.rs` parses `ExperimentConfig` (clap) and calls `experiment::run_experiment`. The `nats` feature adds three alternate entry paths (seed queue / worker / merge) ahead of the normal single-machine path.

Module map (`src/`):
- `download.rs` — `DatasetSpec` registry + `DatasetSource` + `ensure_dataset` (Zenodo fetch into `--data-dir`, checksum-verified, cached; or local file-presence check). `DatasetName` is the clap enum behind `--dataset`.
- `dataset.rs` — the data model. `Vocabulary` is an ordered `IndexMap<head_name, Vec<label_name>>` (key order is canonical; `LabelHead` is just an index into it). `DatasetSplit` loads parquet via arrow, and builds per-label `FoldData` (the positives/sampled-negatives the GA trains on). Negatives are stratified per "bucket" (the head's other labels) and capped.
- `experiment.rs` — the bulk of the logic (~3k lines). Orchestrates: load inputs → build a deterministic sorted task plan (one task per qualifying label) → shard it → for each label, sample folds, run evolution (TUI dashboard if stdout is a terminal, else indicatif bars), score the leaderboard on the training, held-out validation, and held-out test splits, pick a candidate, append a JSON line to `results.jsonl`. The `distributed` submodule (`#[cfg(feature = "nats")]`) is the NATS JetStream work-queue variant.
- `util.rs` — small shared helpers (progress styling, safe casts).
- `test_support.rs` — `#[cfg(test)]` fixtures.

Key cross-cutting concepts:
- **Train/validation/test handling**: the GA trains on the published `train` split only; `validation` and `test` are held out and scored for reporting (in `run_label_task`, each split gets a `SplitEvaluator`, and `split_metrics` reports MCC, coverage, F1, and the confusion matrix per split). The training evaluator is built from a clone of the exact sampled fold the GA optimized, so training metrics match the GA's view. (An earlier revision merged `train` + `validation` into one pool via `DatasetSplit::concatenate`, which is now unused by the pipeline but kept on `DatasetSplit`.)
- **Task plan determinism**: `sorted_task_plan` sorts by training-positive count (then total positives, then ordinal) so the plan is identical on every machine. `shard_tasks` stripes it by `position % shard_count == shard_index` — this is what makes `--shard-index`/`--shard-count` and the SLURM array safe and balanced. Don't change the sort/stripe without realizing it changes which labels each shard owns.
- **Resume semantics**: a run resumes from its own `<output-dir>/results.jsonl` (rewriting it cleanly, dropping any partial trailing line) unless `--fresh`. `--resume-from <log>` (repeatable) treats *another* log's `(head, label_id)` keys as done without copying its entries — used to avoid redoing work across machines. Skipping is keyed only on `(head, label_id)`.
- **Seed corpus**: `seeds/corpus.json` (~9k curated SMARTS) is embedded via `include_str!` and parsed once into a process-global `LazyLock<SeedCorpus>`.

## Distribution wrappers

Two independent ways to fan out the embarrassingly-parallel per-label work; both rely on the sharding/resume machinery above, not on changing the core:
- `slurm/lrc/` — SLURM job-array scripts for LBL Lawrencium (uses `--shard-count`/`--shard-index`). See `slurm/lrc/README.md`. Build the binary on a compute node so `target-cpu=native` matches.
- `dist/nats/` — shell wrappers around the `nats` cargo feature (JetStream work queue). The stock build, CI binary, and SLURM binary deliberately do **not** enable `nats`, so it doesn't pull in the async-nats stack.

`data/` and `artifacts-*/` are dataset-specific working dirs. Give each dataset its own `--data-dir` and `--output-dir`: both datasets ship identically-named files and share `class`/`superclass` head names, so sharing a dir silently loads or skips the wrong data (`check_dataset_matches` guards the load case by comparing vocabulary heads against the spec).
