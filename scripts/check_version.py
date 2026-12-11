"""Fails unless pyproject.toml, src/appcues_agent/_version.py and (when given) the release tag agree
on the version. Usage: python scripts/check_version.py [v1.2.3]"""

import pathlib
import re
import sys
import tomllib

root = pathlib.Path(__file__).parent.parent
package = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
match = re.search(r'SDK_VERSION = "([^"]+)"', (root / "src/appcues_agent/_version.py").read_text())
source = match.group(1) if match else None
tag = sys.argv[1].removeprefix("v") if len(sys.argv) > 1 and sys.argv[1] else None

problems = []
if source != package:
    problems.append(f"src/appcues_agent/_version.py has {source}, pyproject.toml has {package}")
if tag and tag != package:
    problems.append(f"the tag is {tag}, pyproject.toml has {package}")
if problems:
    sys.exit("\n".join(problems))
print(f"version {package}")
