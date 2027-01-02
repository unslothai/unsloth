# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

import pytest

WORKDIR = Path(__file__).resolve().parents[2]


def _source_path(relative_path: str) -> Path:
    direct = WORKDIR / relative_path
    if direct.exists():
        return direct
    return WORKDIR / "unsloth_repo" / relative_path


HOOK = _source_path("studio/frontend/src/features/chat/hooks/use-chat-model-runtime.ts")
CHAT_PAGE = _source_path("studio/frontend/src/features/chat/chat-page.tsx")
# Inlined, not stubbed: the gate is shared with the send-path poll.
WAIT_GATE = _source_path("studio/frontend/src/features/chat/lib/server-model-wait.ts")
DISPLACED = _source_path("studio/frontend/src/features/chat/lib/displaced-chat-model.ts")
TEMP = WORKDIR / "temp" / "chat_mount_cli_load_adoption"
OUTGOING = "org/outgoing-A-GGUF"
INCOMING = "org/incoming-B-GGUF"

# A missing name is a ReferenceError the sync's catch turns into a misleading toast.
PREAMBLE = """
export const EVENTS: any[] = [];

type Scenario = {
  status: (elapsedMs: number) => any;
  models: any[];
  /** Per-call listModels() latency, last entry repeating: lets a later refresh answer first. */
  listModelsDelays?: number[];
  /** 1-based /status reads that only end on abort (or 5s). Indexed, so their neighbours answer. */
  hangStatusReads?: number[];
  listLorasFails?: boolean;
};
let SCENARIO: Scenario = { status: () => ({}), models: [] };
let scenarioStart = 0;
let listModelsCalls = 0;
export function setScenario(next: Scenario): void {
  SCENARIO = next;
  scenarioStart = Date.now();
  listModelsCalls = 0;
  statusReads = 0;
}

let STATE: Record<string, any> = {};
export function setStoreState(next: Record<string, any>): void {
  STATE = { ...next, ...ACTIONS };
}
export function storeState(): Record<string, any> {
  return STATE;
}

const ACTIONS = {
  setModels(models: any[]) {
    STATE.models = models;
    EVENTS.push({ kind: "setModels", ids: models.map((model: any) => model.id) });
  },
  setLoras(loras: any[]) {
    STATE.loras = loras;
  },
  setModelsError(message: string | null) {
    STATE.modelsError = message;
    if (message) EVENTS.push({ kind: "modelsError", message });
  },
  setCheckpoint(checkpoint: string, ggufVariant?: string | null) {
    STATE.params = { ...STATE.params, checkpoint };
    STATE.activeGgufVariant = ggufVariant ?? null;
    EVENTS.push({ kind: "setCheckpoint", checkpoint });
  },
  clearCheckpoint() {
    STATE.params = { ...STATE.params, checkpoint: "" };
    EVENTS.push({ kind: "clearCheckpoint" });
  },
};

export const useChatRuntimeStore = {
  getState: () => STATE,
  setState: (patch: Record<string, any>) => {
    STATE = { ...STATE, ...patch };
    EVENTS.push({ kind: "setState", patch });
  },
};

export async function listModels(): Promise<any> {
  const delays = SCENARIO.listModelsDelays ?? [];
  const delay = delays[Math.min(listModelsCalls, delays.length - 1)] ?? 0;
  listModelsCalls += 1;
  if (delay > 0) await new Promise((resolve) => setTimeout(resolve, delay));
  return { models: SCENARIO.models };
}
export async function listLoras(): Promise<any> {
  if (SCENARIO.listLorasFails) throw new Error("lora scan failed");
  return { loras: [] };
}
let statusReads = 0;
export async function getInferenceStatus(signal?: AbortSignal): Promise<any> {
  statusReads += 1;
  if ((SCENARIO.hangStatusReads ?? []).includes(statusReads)) {
    EVENTS.push({ kind: "status.hang", signalled: Boolean(signal) });
    // Bounded so an unfixed source fails on the assertion below rather than hanging.
    await new Promise((resolve, reject) => {
      const timer = setTimeout(resolve, 5000);
      signal?.addEventListener("abort", () => {
        clearTimeout(timer);
        reject(new Error("aborted"));
      });
    });
  }
  const status = SCENARIO.status(Date.now() - scenarioStart);
  EVENTS.push({ kind: "status", active_model: status.active_model, loading: status.loading });
  return status;
}
export async function loadOpenAIAutoSwitchSettings(): Promise<any> {
  return { idleUnloadActive: false };
}

// Follows Keep multiple models loaded from each status read; no scenario here sets a mode.
export function syncKeepModelsLoaded(_mode: unknown): void {}
export const toChatModelRow = (model: any) => model;
export const toLoraSummary = (lora: any) => lora;
export const isExternalModelId = (id: unknown) =>
  typeof id === "string" && id.startsWith("external:");
export const isSpeechOnlyStatus = (status: any) => Boolean(status?.speechOnly);
// No scenario serves a translation model, so both read as "not one".
export const isTranslationOnlyRepo = (_id: any) => false;
export const isTranslationHeldSlot = (_active: any, _selection: any) => false;
export const isIdleUnloadedStatus = (status: any, _armed: boolean) =>
  Boolean(status?.idleUnloaded);
export const resolveInferenceCheckpointId = (status: any) =>
  status?.model_identifier ?? status?.active_model ?? null;

export function applyActiveModelStatusToStore(status: any, _options: any): void {
  STATE.residentCheckpoint = resolveInferenceCheckpointId(status);
  EVENTS.push({ kind: "applyActiveModel", checkpoint: STATE.residentCheckpoint });
}
export function syncModelCapabilities(_checkpoint: string, _status: any): void {}
export function refreshContextUsage(_options: any): void {}
// No scenario loads two quants of one repo, so a checkpoint is served under its own name.
export const servedCheckpoint = (_loaded: any, checkpoint: string, _variant: any) => checkpoint;

// Stubbed at the module boundary it really crosses, but keeping the three refusals: "a pick
// already landed" is what a concurrent refresh produces, and adopting anyway would hide the bug.
export async function tryAdoptServerActiveModel(options: any): Promise<boolean> {
  if (STATE.params.checkpoint) return true;
  const status = options?.status;
  if (!status?.active_model) return false;
  if ((status.loading?.length ?? 0) > 0) return false;
  if (isSpeechOnlyStatus(status)) return false;
  const checkpoint = resolveInferenceCheckpointId(status);
  if (!checkpoint) return false;
  ACTIONS.setCheckpoint(checkpoint, status.gguf_variant ?? null);
  STATE.residentCheckpoint = checkpoint;
  EVENTS.push({ kind: "adopt", checkpoint });
  return true;
}

export const toast = {
  info: (title: string, options?: any) => EVENTS.push({ kind: "toast.info", title, options }),
  error: (title: string, options?: any) => EVENTS.push({ kind: "toast.error", title, options }),
};

// No desktop update runs here, so every failure must report.
export const isBackendDownForDesktopUpdate = () => false;
export const isSilencedDesktopUpdateFailure = () => false;

// The two ponyfills server-model-wait.ts imports. Its own per-read cap is 30s, which no test
// should wait out, so the timeout here is short and the real constant is asserted separately.
export const TEST_POLL_TIMEOUT_MS = 1200;
export function disposableTimeoutSignal(_ms: number) {
  const controller = new AbortController();
  const timer = setTimeout(
    () => controller.abort(new DOMException("The operation timed out.", "TimeoutError")),
    TEST_POLL_TIMEOUT_MS,
  );
  return { signal: controller.signal, dispose: () => clearTimeout(timer) };
}
export function pollSignal(parent: AbortSignal, _ms: number) {
  const timeout = disposableTimeoutSignal(_ms);
  const controller = new AbortController();
  const onAbort = (reason: unknown) => {
    if (!controller.signal.aborted) controller.abort(reason);
  };
  const a = () => onAbort(parent.reason);
  const b = () => onAbort(timeout.signal.reason);
  parent.addEventListener("abort", a, { once: true });
  timeout.signal.addEventListener("abort", b, { once: true });
  if (parent.aborted) a();
  return {
    signal: controller.signal,
    dispose: () => {
      parent.removeEventListener("abort", a);
      timeout.signal.removeEventListener("abort", b);
      timeout.dispose();
    },
  };
}
"""


def _require_node() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not available")
    if not HOOK.exists():
        pytest.skip("studio chat sources not present")
    try:
        result = subprocess.run(
            ["node", "--experimental-strip-types", "--version"],
            capture_output = True,
            text = True,
            # A cold Windows runner is slow to start node.
            timeout = 60,
        )
    except (OSError, subprocess.SubprocessError):
        pytest.skip("node could not be started")
    if result.returncode != 0:
        pytest.skip("node --experimental-strip-types not available")


def _between(source: str, start: str, end: str) -> str:
    first = source.find(start)
    assert first != -1, f"could not locate {start!r} in {HOOK.name}"
    last = source.find(end, first)
    assert last != -1, f"could not locate {end!r} after {start!r} in {HOOK.name}"
    return source[first:last]


def _build_harness(run_dir: Path) -> None:
    source = HOOK.read_text(encoding = "utf-8")
    gate = "\n".join(
        line
        for line in WAIT_GATE.read_text(encoding = "utf-8").splitlines()
        if not line.startswith(
            (
                "import ",
                "  disposableTimeoutSignal,",
                "  pollSignal,",
                "  type PollSignal,",
                '} from "@/features/hub',
            )
        )
    ).replace(": PollSignal", "")
    assert "export function beginServerModelWait(" in gate
    displaced = DISPLACED.read_text(encoding = "utf-8")
    assert "export function isDisplacedChatSelection(" in displaced
    assert "\nimport " not in displaced
    file_access = _between(source, "const fileAccessByLoad =", "type PendingReplacementRollback =")
    assert "function rememberFileAccess(" in file_access
    poll = _between(source, "const CLI_LOAD_POLL_IDLE_MS", "function parseTrailingEpoch(")
    assert "async function waitForServerModel(" in poll
    sync = _between(
        source,
        "let syncGeneration = 0;",
        "export async function resyncInferenceStatusAfterServerModelChange(",
    )
    assert "async function syncInferenceStatusToStore(" in sync
    match = re.search(
        r"const refresh = useCallback\(\n"
        r"    async \(options\?: \{(?P<params>.*?)\}\) => \{(?P<body>.*?)\n"
        r"    \},\n    \[account\],\n  \);",
        source,
        re.S,
    )
    assert match, "could not locate the refresh callback in use-chat-model-runtime.ts"
    refresh = (
        # The hook closes over the picker account. Ordinary Chat has no account argument.
        f"export async function refresh(options?: {{{match.group('params')}}}, account?: ModelPickAccount) "
        f"{{{match.group('body')}\n}}\n"
    )
    assert "syncInferenceStatusToStore(account ? { ...options, account } : options)" in refresh
    assert "async function refreshAndWaitForServerModel(" in sync
    (run_dir / "harness.ts").write_text(
        "// @ts-nocheck\n"
        + PREAMBLE
        + "\n"
        + displaced
        + "\n"
        + gate
        + "\n"
        + file_access
        + "export { rememberFileAccess };\n"
        + poll
        + "\n"
        + sync
        + "\n"
        + refresh,
        encoding = "utf-8",
    )


def _run(script_body: str, fails: bool = False) -> dict:
    _require_node()
    TEMP.mkdir(parents = True, exist_ok = True)
    # Own directory per invocation: a shared file lets one runner read another's rewrite.
    run_dir = Path(tempfile.mkdtemp(prefix = "run", dir = TEMP))
    _build_harness(run_dir)
    script = (
        textwrap.dedent(
            """
        // @ts-nocheck
        import {
          EVENTS,
          beginServerModelWait,
          refresh,
          rememberFileAccess,
          setScenario,
          setStoreState,
          storeState,
        } from "./harness.ts";

        const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

        function emptyStore(over = {}) {
          return {
            params: { checkpoint: "" },
            modelLoading: false,
            residentCheckpoint: undefined,
            activeGgufVariant: null,
            contextUsage: null,
            activeThreadId: null,
            ggufContextLength: null,
            models: [],
            loras: [],
            loadedModels: [],
            ...over,
          };
        }

        const REPLACING = {
          active_model: "%(outgoing)s",
          model_identifier: "%(outgoing)s",
          is_gguf: true,
          gguf_variant: "Q4_K_M",
          loading: ["%(incoming)s"],
        };
        const SETTLED_ON_INCOMING = {
          active_model: "%(incoming)s",
          model_identifier: "%(incoming)s",
          is_gguf: true,
          gguf_variant: "Q4_K_M",
          loading: [],
        };
        const IDLE = { active_model: null, model_identifier: null, loading: [] };
        const STARTING = {
          active_model: null,
          model_identifier: null,
          is_gguf: true,
          loading: ["%(incoming)s"],
        };
        const settlesAfter = (ms) => (elapsed) =>
          elapsed < ms ? REPLACING : SETTLED_ON_INCOMING;
        """
            % {"outgoing": OUTGOING, "incoming": INCOMING}
        )
        + textwrap.dedent(script_body)
        + textwrap.dedent(
            """
        console.log(
          JSON.stringify({
            checkpoint: storeState().params.checkpoint,
            residentCheckpoint: storeState().residentCheckpoint ?? null,
            models: (storeState().models ?? []).map((model) => model.id),
            events: EVENTS,
          }),
        );
        """
        )
    )
    (run_dir / "run.mts").write_text(script, encoding = "utf-8")
    completed = subprocess.run(
        ["node", "--experimental-strip-types", "--no-warnings", "run.mts"],
        cwd = str(run_dir),
        capture_output = True,
        text = True,
        # Text mode alone decodes with the Windows ANSI code page and mangles node's UTF-8.
        encoding = "utf-8",
        timeout = 120,
        env = dict(os.environ, NODE_NO_WARNINGS = "1"),
    )
    assert completed.returncode == 0, f"stderr: {completed.stderr}\nstdout: {completed.stdout}"
    last = [line for line in completed.stdout.strip().splitlines() if line.strip()][-1]
    out = json.loads(last)
    errors = [event for event in out["events"] if event["kind"] == "modelsError"]
    # Such as "X is not defined": the hook uses a name that _build_harness does not copy yet.
    assert fails or not errors, f"the refresh failed: {errors}"
    return out


MOUNT = """
        setStoreState(emptyStore());
        const mount = refresh({
          includeLoras: false,
          signal: new AbortController().signal,
          waitForServerModel: true,
        });
"""


def test_refresh_discards_status_after_a_picker_account_switch():
    out = _run(
        """
        setStoreState(emptyStore());
        setScenario({ models: [{ id: "new" }], status: () => SETTLED_ON_INCOMING });
        let active = true;
        const pending = refresh({ includeLoras: false }, { active: () => active });
        active = false;
        await pending;
        """
    )
    assert any(event["kind"] == "status" for event in out["events"])
    assert out["models"] == []
    assert out["residentCheckpoint"] is None
    assert out["checkpoint"] == ""


def test_mount_adopts_the_incoming_cli_model_not_the_outgoing_one():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }, { id: "%(incoming)s" }],
          status: settlesAfter(700),
        });
        """
        % {"outgoing": OUTGOING, "incoming": INCOMING}
        + MOUNT
        + "        await mount;\n"
    )
    assert out["checkpoint"] == INCOMING
    assert out["residentCheckpoint"] == INCOMING


def test_a_refresh_landing_mid_wait_does_not_end_it_on_the_outgoing_model():
    """ChatPage, the lifecycle bus and a returning tab refresh again without asking to wait."""
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }, { id: "%(incoming)s" }],
          status: settlesAfter(1500),
        });
        """
        % {"outgoing": OUTGOING, "incoming": INCOMING}
        + MOUNT
        + """
        await sleep(600);
        await refresh({ includeLoras: false });
        await mount;
        """
    )
    assert out["checkpoint"] == INCOMING
    assert out["residentCheckpoint"] == INCOMING


def test_mount_waits_for_a_cli_load_that_starts_after_it():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(incoming)s" }],
          status: (elapsed) =>
            elapsed < 600 ? IDLE : elapsed < 1600 ? STARTING : SETTLED_ON_INCOMING,
        });
        """
        % {"incoming": INCOMING}
        + MOUNT
        + "        await mount;\n"
    )
    assert out["checkpoint"] == INCOMING
    assert out["residentCheckpoint"] == INCOMING


def test_a_refresh_that_answers_before_the_mount_sync_does_not_end_the_wait():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }, { id: "%(incoming)s" }],
          status: settlesAfter(1500),
          listModelsDelays: [400, 0],
        });
        """
        % {"outgoing": OUTGOING, "incoming": INCOMING}
        + MOUNT
        + """
        await sleep(50);
        await refresh({ includeLoras: false });
        await mount;
        """
    )
    assert out["checkpoint"] == INCOMING
    assert out["residentCheckpoint"] == INCOMING


def test_aborting_the_mount_releases_the_wait_even_on_a_stalled_status_read():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }],
          status: () => REPLACING,
          // The observer's first poll: the reads on either side of it still answer.
          hangStatusReads: [2],
        });
        setStoreState(emptyStore());
        const controller = new AbortController();
        const mount = refresh({
          includeLoras: false,
          signal: controller.signal,
          waitForServerModel: true,
        });
        await sleep(300);
        controller.abort();
        await sleep(50);
        await refresh({ includeLoras: false });
        await mount;
        """
        % {"outgoing": OUTGOING}
    )
    assert out["checkpoint"] == OUTGOING
    assert out["residentCheckpoint"] == OUTGOING


def test_aborting_the_mount_releases_the_wait_even_on_an_unsignalled_read():
    """listModels and listLoras take no AbortSignal, so the gate must drop on the abort itself."""
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }],
          status: () => REPLACING,
          listModelsDelays: [2500, 0],
        });
        setStoreState(emptyStore());
        const controller = new AbortController();
        const mount = refresh({
          includeLoras: false,
          signal: controller.signal,
          waitForServerModel: true,
        });
        await sleep(300);
        controller.abort();
        await sleep(50);
        await refresh({ includeLoras: false });
        await mount;
        """
        % {"outgoing": OUTGOING}
    )
    assert out["checkpoint"] == OUTGOING
    assert out["residentCheckpoint"] == OUTGOING


def test_mount_publishes_the_model_list_while_it_waits():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }, { id: "%(incoming)s" }],
          status: settlesAfter(700),
        });
        """
        % {"outgoing": OUTGOING, "incoming": INCOMING}
        + MOUNT
        + "        await mount;\n"
    )
    kinds = [event["kind"] for event in out["events"]]
    assert out["models"] == [OUTGOING, INCOMING]
    assert kinds.index("setModels") < kinds.index("setCheckpoint")


def test_mount_still_adopts_a_settled_model_with_no_load_in_flight():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(incoming)s" }],
          status: settlesAfter(0),
        });
        """
        % {"incoming": INCOMING}
        + MOUNT
        + "        await mount;\n"
    )
    assert out["checkpoint"] == INCOMING
    assert [event["kind"] for event in out["events"]].count("status") == 1


@pytest.mark.parametrize(
    "load_id, token, expires", [("picked", "file-token", 123), ("other-window", None, None)]
)
def test_mount_gives_back_the_file_access_of_the_load_it_adopts(load_id, token, expires):
    """Reload needs the token of the file that this window picked, and never another load's."""
    out = _run(
        """
        rememberFileAccess("picked", "file-token", 123);
        setScenario({
          models: [{ id: "%(incoming)s" }],
          status: () => ({ ...SETTLED_ON_INCOMING, native_load_id: "%(load_id)s" }),
        });
        """
        % {"incoming": INCOMING, "load_id": load_id}
        + MOUNT
        + "        await mount;\n"
    )
    assert out["checkpoint"] == INCOMING
    patches = [e["patch"] for e in out["events"] if e["kind"] == "setState"]
    assert {"activeNativePathToken": token, "activeNativePathExpiresAtMs": expires} in patches


def test_a_failing_lora_scan_takes_the_model_list_with_it():
    """The three reads share one Promise.all, so a LoRA failure also skips setModels."""
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }],
          status: () => SETTLED_ON_INCOMING,
          listLorasFails: true,
        });
        setStoreState(emptyStore());
        await refresh({ includeLoras: true });
        """
        % {"outgoing": OUTGOING},
        fails = True,
    )
    assert out["models"] == []
    assert [e["message"] for e in out["events"] if e["kind"] == "modelsError"] == [
        "lora scan failed"
    ]


def test_the_mount_refresh_does_not_wait_on_the_lora_inventory():
    source = CHAT_PAGE.read_text(encoding = "utf-8")
    effect = _between(source, "if (getTrainingCompareHandoff()) return;", "}, 1200);")
    assert re.search(r"void refresh\(\{\s*includeLoras: false,", effect), effect
    assert "waitForServerModel: !useChatRuntimeStore.getState().params.checkpoint" in effect
    assert "refreshDeferredModelInventories();" in effect


def test_a_wait_from_the_send_path_also_stops_a_refresh_publishing_the_outgoing_model():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }],
          status: () => REPLACING,
        });
        setStoreState(emptyStore());
        const release = beginServerModelWait();
        await refresh({ includeLoras: false });
        const during = storeState().params.checkpoint;
        release();
        await refresh({ includeLoras: false });
        EVENTS.push({ kind: "duringWait", checkpoint: during });
        """
        % {"outgoing": OUTGOING}
    )
    during = [e for e in out["events"] if e["kind"] == "duringWait"][0]["checkpoint"]
    assert during == "", "a refresh published the outgoing model while a wait was outstanding"
    assert out["checkpoint"] == OUTGOING


def test_a_stalled_status_read_does_not_park_the_poll_on_one_request():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(incoming)s" }],
          // Reads 2 and 3 are the observer's, and neither ever answers.
          hangStatusReads: [2, 3],
          status: (elapsed) => (elapsed < 4000 ? STARTING : SETTLED_ON_INCOMING),
        });
        """
        % {"incoming": INCOMING}
        + MOUNT
        + "        await mount;\n"
    )
    assert out["checkpoint"] == INCOMING
    assert [event["kind"] for event in out["events"]].count("status.hang") == 2
    assert [event["kind"] for event in out["events"]].count("status") >= 3


def test_the_shipped_per_read_cap_is_the_one_the_harness_stands_in_for():
    gate = WAIT_GATE.read_text(encoding = "utf-8")
    assert "export const STATUS_POLL_TIMEOUT_MS = 30_000;" in gate
    assert re.search(r"return parent\s*\?\s*pollSignal\(parent, STATUS_POLL_TIMEOUT_MS\)", gate)
    adapter = _source_path("studio/frontend/src/features/chat/api/chat-adapter.ts").read_text(
        encoding = "utf-8"
    )
    assert "statusPollSignal(options?.abortSignal)" in adapter
    assert "beginServerModelWait(options?.abortSignal)" in adapter


def test_a_refresh_that_is_not_the_mount_waiter_still_publishes_residency():
    out = _run(
        """
        setScenario({
          models: [{ id: "%(outgoing)s" }],
          status: () => REPLACING,
        });
        setStoreState(emptyStore());
        await refresh({ includeLoras: false });
        """
        % {"outgoing": OUTGOING}
    )
    assert out["checkpoint"] == OUTGOING
    assert out["residentCheckpoint"] == OUTGOING
