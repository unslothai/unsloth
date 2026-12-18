"""Permission-boundary checks for the desktop release workflow."""

import re
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-desktop.yml"
UPDATER_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "publish-desktop-updater.yml"


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))


def test_only_publish_job_can_write_repository_contents():
    workflow = _workflow()
    assert workflow["permissions"] == {"contents": "read"}

    write_jobs = [
        name
        for name, job in workflow["jobs"].items()
        if job.get("permissions", {}).get("contents") == "write"
    ]
    assert write_jobs == ["publish-release"]


def _poll_loop_body(script):
    """Returns the first while loop body the shell enters; its condition must be : or true, not false."""
    lines = script.split("\n")
    opener = re.compile(r"\s*while\s+(?P<condition>.*?)\s*;\s*do\s*$")
    starts = [
        index
        for index, line in enumerate(lines)
        if (match := opener.match(line)) and match.group("condition") in (":", "true")
    ]
    assert starts, f"no live (`while :` / `while true`) poll loop in the wait step:\n{script}"

    start = starts[0]
    depth = 0
    for index in range(start, len(lines)):
        line = lines[index]
        if re.search(r"(?:^|;)\s*do\s*$", line):
            depth += 1
        if re.match(r"\s*done\b", line):
            depth -= 1
            if depth == 0:
                return "\n".join(lines[start + 1 : index])
    raise AssertionError(f"unterminated `while` loop in the wait step:\n{script}")


def test_build_matrix_hands_off_assets_without_release_credentials():
    """The build matrix holds no release token; publish-release waits for it before releasing."""
    jobs = _workflow()["jobs"]
    build = jobs["build"]
    publish = jobs["publish-release"]

    assert "permissions" not in build
    tauri_steps = [
        step
        for step in build["steps"]
        if step.get("uses", "").startswith("tauri-apps/tauri-action@")
    ]
    assert len(tauri_steps) == 4
    for step in tauri_steps:
        assert "GITHUB_TOKEN" not in step.get("env", {})
        assert not {"releaseId", "tagName", "releaseName"} & step.get("with", {}).keys()

    assert any(
        step.get("uses", "").startswith("actions/upload-artifact@") for step in build["steps"]
    )
    assert any(
        step.get("uses", "").startswith("actions/download-artifact@") for step in publish["steps"]
    )
    # publish-release does not `needs: build`, so the wait step is the whole gate.
    assert publish["needs"] == ["prepare-version"]
    wait = next(
        step for step in publish["steps"] if step.get("name") == "Wait for the build matrix"
    )
    wait_run = wait["run"]

    matrix_legs = {f"Build {entry['label']}" for entry in build["strategy"]["matrix"]["include"]}
    # Both Windows legs share one build_windows step, so legs can outnumber tauri steps.
    assert len(matrix_legs) >= len(tauri_steps)
    leg_platforms = {entry["platform"] for entry in build["strategy"]["matrix"]["include"]}
    for step in tauri_steps:
        assert any(platform in step.get("if", "") for platform in leg_platforms), step.get("name")
    for leg in matrix_legs:
        assert f"'{leg}'" in wait_run, leg

    assert "refusing to publish, these build jobs did not succeed" in wait_run
    assert "refusing to publish without confirming they ran" in wait_run
    assert wait_run.count("exit 1") >= 3

    # Assert inside the loop body: a one-shot read beside a dead `while` matches the same strings.
    loop_body = _poll_loop_body(wait_run)
    assert "actions/runs/${GITHUB_RUN_ID}/jobs" in loop_body, wait_run
    assert ".status" in loop_body and ".conclusion" in loop_body, wait_run
    # Not finished yet is "keep waiting"; finished but not `success` is a refusal.
    assert re.search(r'!=\s*"completed"', loop_body), wait_run
    assert re.search(r'!=\s*"success"', loop_body), wait_run
    assert re.search(r"^\s*sleep\b", loop_body, re.MULTILINE), wait_run
    assert re.search(r"^\s*break\b", loop_body, re.MULTILINE), wait_run

    names = [step.get("name") for step in publish["steps"]]
    assert names.index("Wait for the build matrix") < names.index("Publish release assets")
    # It must clear before the download, or publish-release races the legs.
    download = next(
        index
        for index, step in enumerate(publish["steps"])
        if step.get("uses", "").startswith("actions/download-artifact@")
    )
    assert names.index("Wait for the build matrix") < download, names

    release_step = next(
        step for step in publish["steps"] if step.get("name") == "Validate versioned release state"
    )
    assert 'gh api "repos/${GH_REPO}/releases/tags/${DESKTOP_RELEASE_TAG}"' in release_step["run"]
    assert "already carries desktop assets" in release_step["run"]

    assert not any("gh release create" in step.get("run", "") for step in publish["steps"])
    assert not any("gh release edit" in step.get("run", "") for step in publish["steps"])


def test_windows_installer_starts_with_the_matrix_and_gates_on_both_windows_legs():
    """The packager queues beside the build matrix instead of after its slowest leg, so its
    wait step is the only thing standing between a failed Windows leg and a signed bundle."""
    workflow = _workflow()
    build = workflow["jobs"]["build"]
    installer = workflow["jobs"]["windows-installer"]
    publish = workflow["jobs"]["publish-release"]

    assert installer["needs"] == ["prepare-version"]
    assert installer["permissions"] == {"contents": "read", "actions": "read"}

    wait = next(
        step for step in installer["steps"] if step.get("name") == "Wait for the Windows builds"
    )
    assert wait["shell"] == "bash"
    wait_run = wait["run"]
    windows_legs = {
        f"Build {entry['label']}"
        for entry in build["strategy"]["matrix"]["include"]
        if entry["platform"] == "windows-latest"
    }
    assert windows_legs == {"Build Windows (x64)", "Build Windows (ARM64)"}
    for leg in windows_legs:
        assert f"'{leg}'" in wait_run, leg
    assert "refusing to package, these build jobs did not succeed" in wait_run
    assert "refusing to package without confirming they ran" in wait_run

    loop_body = _poll_loop_body(wait_run)
    assert "actions/runs/${GITHUB_RUN_ID}/jobs" in loop_body, wait_run
    assert re.search(r'!=\s*"completed"', loop_body), wait_run
    assert re.search(r'!=\s*"success"', loop_body), wait_run
    assert re.search(r"^\s*sleep\b", loop_body, re.MULTILINE), wait_run
    assert re.search(r"^\s*break\b", loop_body, re.MULTILINE), wait_run

    # It must clear before the native installers are downloaded or anything is signed.
    names = [step.get("name") for step in installer["steps"]]
    download = next(
        index
        for index, step in enumerate(installer["steps"])
        if step.get("uses", "").startswith("actions/download-artifact@")
    )
    assert names.index("Wait for the Windows builds") < download, names
    assert names.index("Wait for the Windows builds") < names.index(
        "Package and sign both architectures"
    )

    # publish-release now sees the packager's job record from the start and gates on it directly.
    publish_wait = next(
        step for step in publish["steps"] if step.get("name") == "Wait for the build matrix"
    )["run"]
    assert "'Package Windows installer'" in publish_wait
    assert installer["name"] == "Package Windows installer"


def test_post_publish_scan_job_holds_no_release_credentials():
    """virustotal-scan uploads release assets to a third party, so it must hold no release token."""
    scan = _workflow()["jobs"]["virustotal-scan"]

    assert scan["permissions"] == {"contents": "read", "actions": "read"}
    assert "GITHUB_TOKEN" not in scan.get("env", {})
    assert "GH_TOKEN" not in scan.get("env", {})

    for step in scan["steps"]:
        env = step.get("env", {})
        assert "GITHUB_TOKEN" not in env, step.get("name")
        if step.get("name") == "Wait for the published release":
            assert env == {"GH_TOKEN": "${{ github.token }}"}
            assert "gh api" in step["run"] and "upload" not in step["run"]
        else:
            assert "GH_TOKEN" not in env, step.get("name")
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] is False
        assert "gh release" not in (step.get("run") or "")

    secrets = {
        value
        for step in scan["steps"]
        for value in step.get("env", {}).values()
        if isinstance(value, str) and "secrets." in value
    }
    assert secrets == {"${{ secrets.VIRUS_TOTAL_API_TOKEN }}"}


def test_versioned_release_hides_updater_signature_assets():
    steps = _workflow()["jobs"]["publish-release"]["steps"]
    publish = next(step for step in steps if step.get("name") == "Publish release assets")

    assert '[[ "$asset" == *.sig ]] || release_assets+=("$asset")' in publish["run"]
    assert '"${release_assets[@]}"' in publish["run"]
    assert "--clobber" not in publish["run"]


def test_publishing_draft_validates_normal_release_without_rebuilding():
    workflow = yaml.safe_load(UPDATER_WORKFLOW.read_text(encoding = "utf-8"))
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["queue"] == "max"

    job = workflow["jobs"]["publish-updater"]
    assert "build" not in workflow["jobs"]
    assert job["permissions"] == {"contents": "write"}
    assert "startsWith(inputs.release_tag, 'v')" in job["if"]
    assert "prerelease" not in job["if"]
    assert not any("actions/checkout" in step.get("uses", "") for step in job["steps"])
    assert any("gh release delete-asset" in step.get("run", "") for step in job["steps"])

    validate = next(
        step for step in job["steps"] if step.get("name") == "Validate updater metadata"
    )
    assert "source-release.json" in validate["run"]
    assert "bundle_name not in release_assets" in validate["run"]
    assert "source.get('prerelease')" in validate["run"]
    assert "'/releases/latest/'" in validate["run"]

    downgrade = next(
        step for step in job["steps"] if step.get("name") == "Prevent GitHub latest downgrade"
    )
    assert "Refusing to replace GitHub latest" in downgrade["run"]
    assert "releases/latest" in downgrade["run"]

    promote = next(
        step
        for step in job["steps"]
        if step.get("name") == "Mark published release as GitHub latest"
    )
    # The API documents make_latest as a string, so -f, not -F.
    assert "-f make_latest=true" in promote["run"]
    assert "releases/latest" in promote["run"]

    bridge = next(
        step
        for step in job["steps"]
        if step.get("name") == "Bridge legacy desktop-latest clients once"
    )
    assert "inputs.bridge_legacy_channel" in bridge["if"]
    assert "steps.gate.outputs.proceed == 'true'" in bridge["if"]
    assert "gh release create desktop-latest" not in bridge["run"]
    assert "gh release upload desktop-latest" in bridge["run"]
    assert "--clobber" in bridge["run"]

    assert "Refusing to move desktop-latest" in bridge["run"]
    assert 'releases/latest" --jq .tag_name' in bridge["run"]

    ordinary_steps = [
        step
        for step in job["steps"]
        if step.get("name") != "Bridge legacy desktop-latest clients once"
    ]
    assert not any(
        "gh release upload desktop-latest" in step.get("run", "") for step in ordinary_steps
    )


def test_the_updater_workflow_skips_releases_without_desktop_bundles():
    job = yaml.safe_load(UPDATER_WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["publish-updater"]
    steps = {step.get("name"): step for step in job["steps"]}
    gate = steps["Check for desktop bundles"]
    assert gate["id"] == "gate"
    assert gate["env"]["REPAIR_POINTER"] == "${{ inputs.repair_pointer }}"
    # A repair dispatch must never be turned away by the state it exists to repair.
    assert "[ \"$REPAIR_POINTER\" = 'true' ]" in gate["run"]
    assert "grep -q '^Unsloth-Desktop-'" in gate["run"]
    assert "refusing to advance the channel" in gate["run"]
    for step_name in (
        "Check for desktop bundles",
        "Validate updater metadata",
        "Mark published release as GitHub latest",
    ):
        run = steps[step_name]["run"]
        for suffix in ("MacOS.dmg", "Linux.AppImage", "Ubuntu.deb", "Windows.exe"):
            assert suffix in run, (step_name, suffix)
        assert "Unsloth-Desktop" in run, step_name
        assert "version" in run, step_name

    for name in (
        "Download updater metadata",
        "Validate updater metadata",
        "Remove standalone signature assets",
        "Prevent GitHub latest downgrade",
        "Mark published release as GitHub latest",
    ):
        assert "steps.gate.outputs.proceed == 'true'" in steps[name]["if"], name

    # The v... release is shared, so the sweep must not reach past desktop assets.
    assert 'startswith("Unsloth-Desktop-")' in steps["Remove standalone signature assets"]["run"]


def test_the_updater_workflow_validates_the_target_before_deleting_its_assets():
    """Tag checks must run before the asset sweep, because deleted release assets cannot be recovered."""
    job = yaml.safe_load(UPDATER_WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["publish-updater"]
    order = [step.get("name") for step in job["steps"]]

    remove = order.index("Remove standalone signature assets")
    for name in ("Validate updater metadata", "Prevent GitHub latest downgrade"):
        assert order.index(name) < remove, name
    assert remove < order.index("Mark published release as GitHub latest")


def test_the_updater_workflow_is_manual_dispatch_only():
    """It shares a concurrency group with release-desktop.yml, so an auto-fired
    run queues ahead of the desktop build dispatched right after it and stalls
    the release. Nothing may start this workflow except a maintainer."""
    workflow = yaml.safe_load(UPDATER_WORKFLOW.read_text(encoding = "utf-8"))
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch"}, triggers

    job = workflow["jobs"]["publish-updater"]
    # A leftover github.event.release ref is null under dispatch: silently false, not an error.
    conditions = [job["if"]] + [step["if"] for step in job["steps"] if "if" in step]
    for condition in conditions:
        assert "github.event" not in condition, condition

    restore = next(
        step
        for step in job["steps"]
        if step.get("name") == "Restore latest complete Desktop release"
    )
    assert "inputs.repair_pointer" in restore["if"]
    assert "gh release upload" not in restore["run"]
    assert "-f make_latest=true" in restore["run"]
    assert triggers["workflow_dispatch"]["inputs"]["repair_pointer"]["default"] is False


def test_discord_announce_runs_after_publish_in_parallel_with_the_scan():
    """Release Desktop announces on Discord once publish-release succeeds, beside the VirusTotal scan."""
    workflow = _workflow()
    announce = workflow["jobs"]["discord-announce"]

    assert announce["needs"] == ["prepare-version"]
    assert "!inputs.draft" in announce["if"]
    assert "github.repository == 'unslothai/unsloth'" in announce["if"]
    assert announce["permissions"] == {"contents": "read", "actions": "read"}
    # A failed post must show; only virustotal-scan may be advisory.
    assert "continue-on-error" not in announce

    names = [step.get("name") for step in announce["steps"]]
    wait = names.index("Wait for the published release")
    post = names.index("Post to Discord")
    assert wait < post

    wait_run = announce["steps"][wait]["run"]
    assert "LEGS=('Publish desktop release')" in wait_run
    assert "Package Windows installer" not in wait_run
    assert "VirusTotal" not in wait_run
    assert "refusing to announce, these jobs did not succeed" in wait_run
    loop = _poll_loop_body(wait_run)
    assert '!= "completed"' in loop and '!= "success"' in loop

    step = announce["steps"][post]
    assert step["env"]["TAG"] == "${{ needs.prepare-version.outputs.desktop_release_tag }}"
    assert step["env"]["DISCORD_RELEASES_WEBHOOK"] == "${{ secrets.DISCORD_RELEASES_WEBHOOK }}"
    assert "discord_release_announce.py" in step["run"]
    for s in announce["steps"]:
        if s.get("uses", "").startswith("actions/checkout@"):
            assert s["with"]["persist-credentials"] is False
        assert "gh release" not in (s.get("run") or "")

    # The scan does not gate the announcement, and only one path posts automatically.
    assert "discord-announce" not in str(workflow["jobs"]["virustotal-scan"].get("needs"))
    standalone = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "discord-release-announce.yml").read_text(
            encoding = "utf-8"
        )
    )
    triggers = standalone.get("on", standalone.get(True))
    assert set(triggers) == {"workflow_dispatch"}
