# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Both scanners are continue-on-error, so a blocked host or hidden result still shows green."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "security-audit.yml"
TEXT = WORKFLOW.read_text(encoding = "utf-8")
STEPS = yaml.safe_load(TEXT)["jobs"]["advisory-audit"]["steps"]


def _step(uses: str) -> dict:
    return next(step for step in STEPS if uses in step.get("uses", ""))


def test_scanner_hosts_are_reachable() -> None:
    config = _step("step-security/harden-runner")["with"]
    assert config["egress-policy"] == "block"
    needed = {"api.osv.dev:443", "ghcr.io:443", "pkg-containers.githubusercontent.com:443"}
    assert needed <= set(config["allowed-endpoints"].split())


def test_trufflehog_image_is_pinned_to_the_action_release() -> None:
    release = re.search(r"trufflesecurity/trufflehog@[0-9a-f]{40}\s+# v(\S+)", TEXT).group(1)
    version = _step("trufflesecurity/trufflehog")["with"].get("version", "latest")
    assert re.fullmatch(re.escape(release) + r"@sha256:[0-9a-f]{64}", version), (
        f"set `version:` to {release}@<digest of ghcr.io/trufflesecurity/trufflehog:{release}>, "
        f"not {version}"
    )


def test_trufflehog_reports_secrets_it_could_not_verify() -> None:
    args = _step("trufflesecurity/trufflehog")["with"]["extra_args"].split()
    assert "--only-verified" not in args
    assert "--results=verified,unknown" in args
