# Contributing to kagiana

Issues and pull requests are welcome. This file covers the setup, the checks CI runs, and the
project rules that are easy to trip over. The reasoning behind the trickiest part of the code is in
[docs/reliability.md](docs/reliability.md).

## Setup

```bash
git clone https://github.com/ytworks/kagiana.git
cd kagiana
uv sync --extra dev
```

`uv sync --extra dev` is what CI uses. If you prefer to manage the environment yourself,
`uv pip install -e ".[dev]"` gives the same dependencies.

Note that `uv sync` and `uv run` create a `uv.lock` in the working tree. The repository neither
tracks nor ignores one, so it will show up as untracked.

## The checks

Run all three before opening a pull request. CI runs the same ones.

```bash
uv run pytest
uv run ruff check .
python scripts/check_readme_pair.py
```

CI has three jobs:

- **lint** — `ruff` (pinned to `ruff==0.17.6`, so a newer local ruff may disagree) and
  `scripts/check_readme_pair.py`.
- **test** — Ubuntu and macOS, Python 3.11, 3.12 and 3.13, six legs in all. Both platforms matter:
  the process start method differs (fork on Linux, spawn on macOS) and the worker pool is the part
  most sensitive to it. The job also drives `validate`, `pharm2d` and `pharm3d` end to end.
- **docker** — builds and smoke-tests the CPU image. The GPU image is not built in CI: it needs
  `linux/amd64` and its wheels are large.

## Both READMEs change together

`README.md` and `README.ja.md` are one document in two languages, and
`scripts/check_readme_pair.py` enforces that in CI. It compares:

- the outline — the levels of the headings from `##` down, in order;
- the fenced code blocks, which must match **apart from comments**, since only comments are
  translated;
- the links to files of the repository, and that each README links the other;
- the numbers in table cells that hold numbers only;
- that every relative link and anchor resolves, the way GitHub resolves them.

So a new section goes into both files at the same level, a command is written identically in both,
and a number added to a table is added to both in the same position. Keep the numbers of a result
in cells of their own: a cell mixing words and numbers is not compared.

## Test policy

- `pytest` runs everything. Tests that need a CUDA device are marked `gpu` and skip themselves, so
  the default outcome is the same as `-m 'not gpu'`.
- **No test may touch the network.**
- **A test asserting current behaviour is a contract.** If a change makes one fail, decide whether
  the behaviour or the test is wrong, and say which in the commit message.
- **Reproduce a bug before fixing it, and leave the reproduction as a test.**
  `tests/test_review_fixes.py` is one test per fixed defect, each named for the condition rather
  than for the fix.
- Worker initializers used by tests live in `tests/helpers.py`. The spawn start method re-imports
  the module a callable comes from, so they cannot be defined inside a test function.
- `tests/data/` holds the canonical inputs for the happy paths; malformed inputs are written to
  `tmp_path` as inline strings in the test that needs them. `examples/` is a separate copy for the
  README's quickstart — changing a fixture under `tests/data/` does not change the documented
  example, and vice versa.
- There are two params fixtures, and they are not interchangeable. `params.json` has narrow
  distance bins and must be used with an explicit `--fdef`; its bins cannot sign the reference
  ligand against the richer definitions a run falls back to when `--fdef` is omitted.
  `params_wide.json` is the one for that case. A `pharm2d` test that omits `--fdef` and uses
  `params.json` fails with exit code 2.

## Rules the code is built to

- **A deadline is a deadline.** A molecule that overruns `--timeout` is reported as `timeout`,
  whether the delay was in the work, in the worker starting up, or in the parent reading the
  result. Both are judged on one clock, against the deadline set at dispatch. Read
  [docs/reliability.md](docs/reliability.md) before changing the worker pool, the resume logic or
  the error log: those three are one design, not three.
- **`--resume` trusts the record, never the filesystem.** A file under its final name is complete,
  but says nothing about which run produced it. Any setting that changes what a row says belongs in
  the generation key.
- **Preserve CPU hits by default.** Reject by sampled geometry only with `--approximate-prefilter`.
  An inconclusive measurement always goes to the CPU.
- **Library cells are the caller's data.** They are read as text and passed through unchanged. An
  identifier of `00123` must not come back as `123`. Never route the library through type
  inference.
- **Never substitute a molecule, and never let one bad molecule end a run.** A cell that does not
  describe a molecule is reported with a reason; failures are per row, and the exit code reports
  the run rather than the rows.
- **Never report a number you have not measured.** Every figure in the READMEs came from a run that
  is reproducible by the command beside it. Do not fill a gap with an estimate, and keep the
  verification-status sections honest about what has and has not been run on hardware.

## Style

`ruff` with a 120-column line length; the configuration is in `pyproject.toml`. Immutable data
where it costs nothing, small focused modules, explicit error handling, no silently swallowed
exceptions, named constants rather than magic numbers. Docstrings say *why*, not what the signature
already says.

## License

Apache-2.0. See [LICENSE](LICENSE).
