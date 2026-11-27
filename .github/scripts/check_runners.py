"""Check that every GitHub Actions job selects the dedicated local runner."""

import sys
from pathlib import Path

from ruamel.yaml import YAML

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
LOCAL_RUNNER = ["self-hosted", "linux", "x64", "frigatecam-144"]


def routing_errors(directory: Path) -> list[str]:
    """Return jobs not pinned to the local runner or an inspected local workflow."""
    files = sorted(p for p in directory.iterdir() if p.suffix in {".yml", ".yaml"})
    local_calls = {f"./.github/workflows/{p.name}" for p in files}
    errors = []
    yaml = YAML(typ="safe")
    for path in files:
        for name, job in yaml.load(path)["jobs"].items():
            if "uses" in job:
                if job["uses"] not in local_calls:
                    errors.append(f"{path.name}:{name}: workflow is not local")
            elif job.get("runs-on") != LOCAL_RUNNER:
                errors.append(f"{path.name}:{name}: expected runs-on: {LOCAL_RUNNER}")
    return errors


if __name__ == "__main__":
    if errors := routing_errors(WORKFLOWS):
        sys.exit("\n".join(errors))
