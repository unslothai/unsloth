"""Keep the two README installation entry points usable independently."""

import re
from pathlib import Path


def test_install_entry_points_agree():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding = "utf-8")
    sections = re.split(r"^## ", readme, flags = re.MULTILINE)
    quick = next(s for s in sections if s.splitlines()[0].endswith("Get started"))
    install = next(s for s in sections if s.splitlines()[0].endswith(" Install"))

    def downloads(section):
        return set(re.findall(r"^\| ([^|]+?) \| \[Download\]\(([^)]+)\)", section, re.MULTILINE))

    assert downloads(quick)
    assert downloads(quick) == downloads(install)
    commands = re.findall(r"^```(?:bash|powershell)\n(.*?)\n```", quick, re.MULTILINE | re.DOTALL)
    detailed = re.findall(r"^```(?:bash|powershell)\n(.*?)\n```", install, re.MULTILINE | re.DOTALL)
    for prefix in ("curl ", "irm ", "brew ", "winget "):
        shared = [cmd for cmd in commands if cmd.startswith(prefix)]
        assert len(shared) == 1, f"Expected a quick-start command beginning with {prefix!r}"
        assert shared[0] in detailed, f"Detailed installation is missing {shared[0]!r}"
    docker_hub = "https://hub.docker.com/r/unsloth/unsloth)"
    assert docker_hub in quick and docker_hub in install
