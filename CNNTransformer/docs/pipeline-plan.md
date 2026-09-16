# Mac Model Pipeline Implementation Plan

구현 완료(2026-09-16). 아래는 초기 작업 계획이며 실제 구현·계획 조정·검증 증거는
[pipeline-check.md](pipeline-check.md)에 기록했다. 별도 Plan/Backend 계층 대신 Pipeline 객체와
기존 도메인 객체를 연결했고, 실행 테스트는 모델을 mock 처리해 로컬 학습 금지 조건을 지켰다.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a uv-managed, logged Mac pipeline that validates data, lets the user select models, prepares causal inputs, and runs training, scoring, and backtests in dependency order.

**Architecture:** Keep `run.py` as the CLI boundary and add a focused `Pipeline` orchestrator whose execution backend calls the existing domain objects. Represent the ordered work as immutable steps so selection, deduplication, year semantics, and failure behavior can be unit-tested without training. Add a session logging context that tees existing model output to a timestamped file while structured stage messages go through `logging`.

**Tech Stack:** Python 3.11, argparse, logging, contextlib, uv, NumPy, pandas, PyArrow, Pillow, PyTorch, unittest.

---

### Task 1: Lock model selection and causal execution order

**Files:**
- Create: `stock/pipeline.py`
- Create: `stock/tests/test_pipeline.py`

- [ ] **Step 1: Write failing plan tests**

Add tests that call `Plan.build(models, years, prepare_only=False)` and assert:

```python
self.assertEqual(
    [step.kind for step in Plan.build(("cnn",), (2026,)).steps],
    ["data", "images", "train", "score", "backtest"],
)
self.assertEqual(Plan.build(("cnn",), (2026,)).steps[1].window, 20)
self.assertEqual(
    [s.window for s in Plan.build(("cnn_mean",), (2026,)).steps if s.kind == "images"],
    [5, 20, 60],
)
self.assertEqual(
    len([s for s in Plan.build(("transformer", "mfd"), (2026,)).steps
         if s.kind == "train" and s.model == "transformer"]),
    1,
)
self.assertFalse(any(s.kind == "train" and s.model == "mfd"
                     for s in Plan.build(("mfd",), (2026,)).steps))
```

Also assert every image step has `year is None`, while train, score, and backtest steps carry 2026.

- [ ] **Step 2: Run the test and confirm it fails**

Run: `python -m unittest stock.tests.test_pipeline -v`

Expected: import failure because `stock.pipeline` does not exist.

- [ ] **Step 3: Implement immutable steps and selection parsing**

Create `Step(kind, model=None, year=None, window=None)` and `Plan(steps)` dataclasses. Implement:

```python
MODELS = ("cnn", "cnn_mean", "transformer", "mfd")

@classmethod
def build(cls, models, years, prepare_only=False):
    # Expand "all", reject duplicates/unknown values, add one data step,
    # deduplicate image windows and Transformer training, then append each
    # selected model's year-specific score and backtest steps.
```

`cnn_mean` expands to image and train dependencies for windows 5, 20, and 60. `mfd` depends on a
Transformer train step but has its own score steps. Each selected model has one backtest step after every
requested year's out-of-sample score, so 2020:2026 becomes one continuous backtest rather than seven isolated
ones. `prepare_only` ends after data and image steps.

- [ ] **Step 4: Run the plan tests**

Run: `python -m unittest stock.tests.test_pipeline -v`

Expected: all Task 1 tests pass.

### Task 2: Add durable session and stage logging

**Files:**
- Create: `stock/core/log.py`
- Modify: `stock/tests/test_pipeline.py`

- [ ] **Step 1: Write failing logging tests**

Use a temporary output directory and assert that `session_log(out)` creates exactly one
`logs/pipeline-*.log`, duplicates `print("epoch output")` to the supplied terminal stream and file, records
`stage=images model=cnn window=20 status=start|done`, and retains a traceback when a staged callback raises.

- [ ] **Step 2: Run the focused test**

Run: `python -m unittest stock.tests.test_pipeline.PipelineLogTests -v`

Expected: import failure for `stock.core.log`.

- [ ] **Step 3: Implement logging contexts**

Implement a text `Tee` with `write`, `flush`, and `isatty`; a `session_log(out, terminal=None)` context that
uses `redirect_stdout` and `redirect_stderr`; and a `Stage` context manager using `time.monotonic()`:

```python
logger.info("stage=%s model=%s year=%s window=%s status=start", ...)
try:
    yield
except BaseException:
    logger.exception("stage=%s ... status=failed", ...)
    raise
else:
    logger.info("stage=%s ... status=done elapsed=%.3fs", ..., elapsed)
```

Always close file handlers in `finally` so failed and interrupted runs leave a readable log.

- [ ] **Step 4: Run logging tests**

Run: `python -m unittest stock.tests.test_pipeline.PipelineLogTests -v`

Expected: all logging tests pass.

### Task 3: Execute data, images, folds, scores, and backtests

**Files:**
- Modify: `stock/pipeline.py`
- Modify: `stock/train/run.py`
- Modify: `stock/backtest/source.py`
- Modify: `stock/tests/test_pipeline.py`
- Modify: `stock/tests/test_train.py`

- [ ] **Step 1: Write failing executor tests with a fake backend**

Define a fake backend recording calls and assert `Pipeline(plan, backend).run()` executes in exact plan order,
stops immediately after a raised error, and returns produced paths. Assert the data callback completes before any
model callback. Assert a `prepare_only` plan never calls train, score, or backtest.

- [ ] **Step 2: Write fold-boundary logging tests**

Extract `Run.fold_audit(index, year)` and test that its returned dictionary contains train and validation signal
ranges plus maximum label dates, with `train_label_end < validation_start` and
`validation_label_end < test_start`. Use horizons 5, 20, and 60. Keep the existing test proving modified or removed
future observations do not alter earlier CNN images and fixed-weight probabilities.

- [ ] **Step 3: Run focused tests and confirm failure**

Run: `python -m unittest stock.tests.test_pipeline stock.tests.test_train stock.tests.test_causality -v`

Expected: failures for the missing executor and fold audit.

- [ ] **Step 4: Implement the production backend**

Implement backend methods with existing objects:

```python
def data(self):
    Refresh(raw).build(old, current=data)       # reuses matching manifest
    Layout(input_root).publish(target)
    Snapshot(cfg.paths).inspect()

def images(self, cfg):
    return Cache(cfg).build()

def train(self, cfg):
    return Run(cfg).train()

def score(self, cfg, year):
    return Mean(cfg).score(year) if cfg.model == "cnn_mean" else Run(cfg).score(year)

def backtest(self, model, score_path):
    return Job(replace(backtest_cfg, model=model)).run(score_path)
```

For `cnn_mean` use `Mean.images/train/score` only where doing so does not duplicate plan steps; otherwise call
the existing per-window `Cache` and `Run` objects and call `Mean.score` only for aggregation. For MFD load the
Transformer checkpoint through `Run(replace(cfg, model="mfd"))` and never train an MFD network.

Extend `Source.load` to accept a sequence of yearly score paths. Read each through the existing provenance
validator, require every frame to contain only its declared evaluation year, reject duplicate dates, then concatenate
and sort. Pass that sequence once to `Job.run` so month-end holdings and metrics remain continuous across year
boundaries.

- [ ] **Step 5: Implement verified resume behavior**

For images, call `Cache.load()` before deciding to skip. For checkpoints, load the adjacent metadata and verify
year, model window/horizon, complete-outcome policy, and current data hashes. For scores, validate `info.json`,
model/year, and current hashes before reuse. Atomic backtest output directories remain authoritative; incomplete
directories are errors rather than resumable successes.

- [ ] **Step 6: Add fold audit output to training**

Before each fit, log/print a JSON record containing:

```python
{
  "year": year,
  "train_signal_start": ...,
  "train_signal_end": ...,
  "train_label_end": ...,
  "validation_signal_start": ...,
  "validation_signal_end": ...,
  "validation_label_end": ...,
  "test_start": ...,
}
```

Raise before training if either label boundary crosses its fold boundary.

- [ ] **Step 7: Run orchestration and causality tests**

Run: `python -m unittest stock.tests.test_pipeline stock.tests.test_train stock.tests.test_causality -v`

Expected: all tests pass without generating vendor images or training the production models.

### Task 4: Expose the interactive and noninteractive CLI

**Files:**
- Modify: `stock/run.py`
- Modify: `stock/tests/test_pipeline.py`
- Modify: `stock/tests/test_run.py`

- [ ] **Step 1: Write failing CLI tests**

Patch the pipeline backend and assert:

```python
main(["pipeline", "--models", "cnn,transformer", "--year", "2026", "--device", "cpu"])
```

builds the correct plan. Patch `input()` with `"5"` and assert the interactive `all` choice is selected. Patch
`sys.stdin.isatty()` to false and assert omitted `--models` exits with a clear argparse error. Confirm existing
`inspect`, `images`, `train`, `score`, and `backtest` parser tests still pass.

- [ ] **Step 2: Implement CLI arguments and prompt**

Add `pipeline` to command choices and add:

```python
parser.add_argument("--models", help="comma-separated cnn,cnn_mean,transformer,mfd or all")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--prepare-only", action="store_true")
parser.add_argument("--years", help="inclusive evaluation range such as 2020:2026")
```

Retain the existing singular `--model` for old commands. The prompt lists numbered choices and accepts one or
more comma-separated numbers. Make `--year` and `--years` mutually exclusive; parse the range as inclusive and
strictly increasing. Log the resolved models, years, device, data path, and output path before execution.

- [ ] **Step 3: Run CLI tests**

Run: `python -m unittest stock.tests.test_pipeline stock.tests.test_run -v`

Expected: all new and existing CLI tests pass.

### Task 5: Set the common default evaluation range

**Files:**
- Modify: `stock/config.json`
- Modify: `stock/cnn.json`
- Modify: `stock/cnn_mean.json`
- Modify: `stock/transformer.json`
- Modify: `stock/mfd.json`
- Modify: `stock/tests/test_pipeline.py`

- [ ] **Step 1: Write a failing configuration test**

Load all five model JSON files and assert each has `years == [2020, 2021, 2022, 2023, 2024, 2025, 2026]`.
Also assert the pipeline uses this common range when neither `--year` nor `--years` is provided.

- [ ] **Step 2: Update every model configuration**

Replace each current `years` array with the inclusive 2020~2026 range. Do not change `score_end`, horizon,
lookback, CNN window, or training hyperparameters.

- [ ] **Step 3: Run configuration tests**

Run: `python -m unittest stock.tests.test_pipeline stock.tests.test_core -v`

Expected: all configuration and pipeline default tests pass.

### Task 6: Make the folder immediately runnable with uv

**Files:**
- Modify: `stock/pyproject.toml`
- Create: `stock/.python-version`
- Create: `stock/uv.lock`
- Modify: `stock/tests/test_pipeline.py`

- [ ] **Step 1: Add packaging assertions**

Read `pyproject.toml` with `tomllib` and assert `project.scripts.stock == "stock.run:main"`, Python requires
3.11 or later, and the lock file exists. Run the installed entry point help in a subprocess and assert it contains
`pipeline`.

- [ ] **Step 2: Update package metadata**

Set `requires-python = ">=3.11,<3.13"`, retain runtime dependencies, and add:

```toml
[project.scripts]
stock = "stock.run:main"
```

Write `3.11` to `.python-version`. Do not add a CUDA-specific index; the standard PyTorch dependency must resolve
to the supported Mac wheel.

- [ ] **Step 3: Generate and verify the lock**

Run: `uv lock --project stock`

Expected: `stock/uv.lock` is created with Python and all declared packages resolved.

Run: `uv lock --check --project stock`

Expected: exit code 0.

- [ ] **Step 4: Verify the isolated environment without model execution**

Run: `uv sync --project stock --locked`

Run: `uv run --project stock stock --help`

Expected: installation succeeds and help lists `pipeline`. Do not generate images or train models in this check.

### Task 7: Document Mac operation and run completion checks

**Files:**
- Modify: `stock/README.md`
- Modify: `stock/docs/check.md`
- Modify: `stock/docs/pipeline-plan.md`

- [ ] **Step 1: Document the two-command start and year behavior**

Add `uv sync` and `uv run stock pipeline`, model menu/options, log location, resume behavior, MPS selection, disk
expectations, and the fact that image cache generation is year-independent while fold selection is causal and
year-specific.

- [ ] **Step 2: Run static and regression checks**

Run:

```bash
python -m unittest stock.tests.test_pipeline stock.tests.test_run stock.tests.test_train stock.tests.test_causality stock.tests.test_stability -v
python -m mypy stock
python -m flake8 stock
uv lock --check --project stock
```

Expected: all tests and static checks pass. The symlink test may remain skipped on Windows when developer mode is
disabled; no model training, inference, or image generation is performed by this verification suite.

- [ ] **Step 3: Audit every requirement**

Confirm from current files and command output: data validation precedes model work; selection is interactive and
scriptable; CNN images precede CNN training; image rows are year-independent but causal; Transformer base and
cross-sectional features are validated; MFD shares Transformer training; logs survive failure; uv locked install and
entry point work; each backtest year uses only its own pre-year fold; yearly out-of-sample scores form one continuous
backtest; old commands remain compatible.

- [ ] **Step 4: Commit implementation with verification evidence**

Commit only pipeline, tests, packaging, lock, and documentation files using the repository Lore trailers. Record
the exact unit/static/uv checks and state that Mac MPS production training was not run on Windows.
