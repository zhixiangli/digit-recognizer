# Contributing

Contributions are welcome. Keep pull requests small, focused on one change, and targeted at `master`.

## Local Setup

Requires **Python 3.12+** and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/zhixiangli/digit-recognizer.git && cd digit-recognizer
uv sync --locked
```

`uv sync --locked` installs both runtime and `dev` dependencies (`pytest`) using the locked versions in `uv.lock`, resolving CPU-only PyTorch (`torch==2.16.0+cpu`) from the explicit `pytorch-cpu` index on Linux and Windows.

## Checks Before Opening a PR

Run the same checks configured in `.github/workflows/ci.yml`:

```bash
uv run pytest
uv run digit-recognizer --help
```

All tests must run offline using synthetic data and must not make network requests (block `urllib.request.urlopen` when adding MNIST loader tests).

If you change dependencies in [pyproject.toml](pyproject.toml), regenerate the lockfile and confirm no CUDA packages enter it (the `grep` command below should print nothing and exit 1):

```bash
uv lock && uv sync --locked
grep -inE 'nvidia|cuda|triton' uv.lock
```

## Guidelines

- **Conventional commits:** Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages (for example, `feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`).
- **Focused PRs:** Separate bug fixes, dependency updates, and documentation changes into distinct pull requests against `master`.
- **Tests:** Add or update offline tests for behavior changes and bug fixes.
- **No datasets or model binaries:** Do not commit `.csv`, `.zip`, `.pt`, `.onnx`, `.keras`, `.h5`, or `data/` files (ignored via [.gitignore](.gitignore)), and avoid committing generated training plots such as `training_curve.png` unless intentionally updating documented metrics.
- **License:** Contributions to repository code are submitted under the Apache License 2.0 ([LICENSE](LICENSE)).
