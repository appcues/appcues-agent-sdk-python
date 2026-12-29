# Contributing

Thanks for helping improve the Appcues agent SDK. Here are a few guidelines.

## Before you start

Open an issue before a large change or anything that changes the public API, so we can agree on the approach first. This SDK has sibling SDKs in [JavaScript](https://github.com/appcues/appcues-agent-sdk-js) and [Elixir](https://github.com/appcues/appcues-agent-sdk-elixir) that send exactly the same requests. A behavior change usually has to land in all three, so the maintainers coordinate those.

Keep pull requests small: one feature or fix each.

## Getting started

```bash
git clone https://github.com/appcues/appcues-agent-sdk-python.git
cd appcues-agent-sdk-python
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest "ruff~=0.17.0"
```

## Before you open a pull request

```bash
pytest
ruff check src tests scripts
ruff format --check src tests scripts
```

CircleCI runs these on Python 3.11, 3.12 and 3.13, and builds the package.

- Add tests for new behavior. A bug fix should come with a test that fails without it.
- Update the README when the public API or behavior changes.
- Add a line under **Unreleased** in `CHANGELOG.md`.
- Write commit messages in the imperative mood ("Add a timeout to context calls").

Never rename an event or attribute the SDK sends without calling it out: Appcues analytics reads them.

## Review

A maintainer must approve each pull request, and all checks must pass. Changes to what the SDK sends get the closest review.

## Releasing (maintainers)

Releases are made from your machine with `scripts/release.sh`. You need a PyPI API token for `appcues-agent` (`TWINE_USERNAME=__token__` and `TWINE_PASSWORD`, or a `[pypi]` section in `~/.pypirc`), `gh` logged in, and pytest, build and twine in the venv.

1. Make sure the release notes are under **Unreleased** in `CHANGELOG.md`, and that you're on an up-to-date `main` with a clean tree.
2. Run `./scripts/release.sh 0.2.0`. It checks all of the above and that the version is greater than the current one, shows the notes and asks you to confirm. It then runs the tests, sets the version in `pyproject.toml`, `src/appcues_agent/_version.py` and the CHANGELOG heading, builds and checks the package, commits, uploads to PyPI, then pushes to `main` and creates the GitHub release `0.2.0` with the notes. If the upload fails, nothing is pushed.

`DRY_RUN=1 ./scripts/release.sh 0.2.0` does everything up to the build and prints the upload, push and release instead; `git checkout -- .` drops the bump afterwards.
