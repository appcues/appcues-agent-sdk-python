#!/usr/bin/env bash
# Releases appcues-agent to PyPI: bumps the version, uploads the package, then tags a GitHub release.
#
# Usage: ./scripts/release.sh <version>      e.g. ./scripts/release.sh 0.2.0
#
# Set DRY_RUN=1 to run every check, the tests, the version bump and the build, then print the
# upload, the push and the release instead of running them. The bump stays uncommitted in the
# working tree; `git checkout -- .` drops it.
#
# Set PYTHON to choose the interpreter (default: .venv/bin/python if it exists, else python3).
# It needs pytest, build and twine installed.

set -euo pipefail

cd "$(dirname "$0")/.."

if [ -n "${PYTHON:-}" ]; then
	python="$PYTHON"
elif [ -x .venv/bin/python ]; then
	python=.venv/bin/python
else
	python=python3
fi
dry_run="${DRY_RUN:-}"

run() {
	if [ -n "$dry_run" ]; then
		echo "[dry run] would run: $*"
	else
		"$@"
	fi
}

# A PyPI token for twine: TWINE_PASSWORD, or a [pypi] section in ~/.pypirc with a password.
if [ -z "${TWINE_PASSWORD:-}" ] && ! awk '/^\[pypi\]/{s=1;next} /^\[/{s=0} s && /^[[:space:]]*password[[:space:]]*[:=]/{f=1} END{exit !f}' ~/.pypirc 2>/dev/null; then
	echo "No PyPI token for twine. Set TWINE_USERNAME=__token__ and TWINE_PASSWORD=<token>,"
	echo "or add a [pypi] section with username = __token__ and password = <token> to ~/.pypirc."
	exit 1
fi

if ! command -v gh >/dev/null 2>&1; then
	echo "The GitHub CLI is required: brew install gh"
	exit 1
fi
if ! gh auth status >/dev/null 2>&1; then
	echo "The GitHub CLI isn't logged in: gh auth login"
	exit 1
fi

for module in pytest build twine; do
	if ! "$python" -c "import $module" 2>/dev/null; then
		echo "$python can't import $module: $python -m pip install pytest build twine"
		exit 1
	fi
done

branch=$(git rev-parse --abbrev-ref HEAD)
if [ "$branch" != main ]; then
	echo "Releases are made from main. You are on $branch."
	exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
	echo "The working tree has uncommitted changes. Commit or stash them first."
	exit 1
fi
git fetch --quiet origin main
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
	echo "Your main isn't origin/main. Pull (or push) first."
	exit 1
fi
start=$(git rev-parse HEAD)

version=$("$python" -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
echo "appcues-agent's current version: $version"

if [ $# -eq 0 ]; then
	echo ""
	echo "Usage: ./scripts/release.sh <version>"
	echo "   e.g. ./scripts/release.sh 0.2.0"
	exit 0
fi

new_version="$1"
if ! [[ "$new_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
	echo "$new_version isn't a version like 1.2.3 or 1.2.3-rc.1."
	exit 1
fi
if [ "$(./scripts/semver.sh "$new_version" "$version")" != 1 ]; then
	echo "The new version must be greater than $version."
	exit 1
fi
if git rev-parse --quiet --verify "refs/tags/$new_version" >/dev/null; then
	echo "The tag $new_version already exists."
	exit 1
fi

notes=$(awk '/^## Unreleased[[:space:]]*$/{s=1;next} /^## /{if(s)exit} s' CHANGELOG.md | sed -e '/./,$!d')
if [ -z "$(echo "$notes" | tr -d '[:space:]')" ]; then
	echo "CHANGELOG.md has no notes under '## Unreleased'. Add them first."
	exit 1
fi

echo ""
echo "Release notes for $new_version (from CHANGELOG.md):"
echo "$notes"
echo ""
read -r -p "Release $new_version to PyPI? [y/N] " response
case "$response" in
	[yY][eE][sS] | [yY]) ;;
	*) exit 1 ;;
esac

echo "Running the tests..."
"$python" -m pytest -q

echo "Updating the version to $new_version..."
"$python" - "$new_version" <<'EOF'
import pathlib
import re
import sys

new = sys.argv[1]


def replace(path, pattern, replacement):
    file = pathlib.Path(path)
    text, count = re.subn(pattern, replacement, file.read_text(), count=1, flags=re.MULTILINE)
    if count != 1:
        sys.exit(f"{path}: no match for {pattern}")
    file.write_text(text)


replace("pyproject.toml", r'^version = "[^"]+"', f'version = "{new}"')
replace("src/appcues_agent/_version.py", r'^SDK_VERSION = "[^"]+"', f'SDK_VERSION = "{new}"')
replace("CHANGELOG.md", r"^## Unreleased[ \t]*$", f"## {new}")
EOF
"$python" scripts/check_version.py "$new_version"

echo "Building..."
rm -rf dist
"$python" -m build
"$python" -m twine check dist/*

run git commit -m "Release $new_version" -- pyproject.toml src/appcues_agent/_version.py CHANGELOG.md
release_commit=$(git rev-parse HEAD)

# main may have moved during the prompt, the tests and the build. A push rejected after the
# upload is the costly failure, so check again just before it.
git fetch --quiet origin main
if [ "$(git rev-parse origin/main)" != "$start" ]; then
	echo "origin/main moved since the release started. Nothing was uploaded; git reset --hard origin/main drops the release commit, then run the release again."
	exit 1
fi

# Upload before the push and the release, so a refused upload leaves only a local commit.
if ! run "$python" -m twine upload dist/*; then
	echo "The upload to PyPI failed and nothing was pushed. Check https://pypi.org/project/appcues-agent/$new_version/ before anything else."
	echo "If no file is there: git reset --hard origin/main drops the release commit. If one is: keep commit $release_commit and dist/,"
	echo "upload only the missing file with $python -m twine upload --skip-existing dist/*, then push that commit to main and make the GitHub release $new_version on it."
	exit 1
fi

if ! run git push origin main; then
	# If main moved, the published commit is tagged as it is and rebased onto main.
	echo "$new_version is on PyPI, but the push to main failed. Don't upload again. Tag the published commit: git push origin $release_commit:refs/tags/$new_version."
	echo "Then git pull --rebase origin main && git push origin main, and gh release create $new_version --verify-tag --title $new_version, with its notes from CHANGELOG.md."
	exit 1
fi

notes_file=$(mktemp)
trap 'rm -f "$notes_file"' EXIT
echo "$notes" >"$notes_file"
# gh makes the tag on the release commit (not main, which may have moved) and the release.
if ! run gh release create "$new_version" --target "$release_commit" --title "$new_version" --notes-file "$notes_file"; then
	echo "$new_version is on PyPI and main is pushed, but the GitHub release failed. Finish it: gh release create $new_version --target $release_commit --title $new_version, with its notes from CHANGELOG.md."
	exit 1
fi

if [ -n "$dry_run" ]; then
	echo "Dry run done. The version bump is uncommitted in the working tree; git checkout -- . drops it."
else
	echo "Released $new_version: https://pypi.org/project/appcues-agent/$new_version/"
fi
