// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState } from "react";
import { isTauri } from "@/lib/api-base";
import { engineUpdateInFlight } from "@/lib/desktop-update-activity";
import {
  copySupportDiagnostics,
  type CopySupportDiagnosticsResult,
} from "@/lib/tauri-diagnostics";
import {
  checkDesktopUpdate,
  desktopUpdateBundleStatus,
  downloadDesktopUpdate,
  installDesktopUpdate,
  listenDesktopUpdateDownload,
  sameUpdateVersion,
  type DesktopUpdateMetadata,
} from "@/lib/tauri-updater";
import { toast } from "@/lib/toast";

export type UpdateStatus =
  | "idle"
  | "checking"
  | "available"
  | "updating-backend"
  | "downloading"
  | "installing"
  | "error";

export interface UpdateInfo {
  version: string;
  currentVersion: string;
  // Backend release this build pins, which preflight checks against.
  pypiVersion?: string;
  // latest.json's static download blurb; kept as metadata, not shown.
  body?: string;
  date?: string;
}

export type UpdatePhase =
  | "backend"
  | "shell_download"
  | "shell_install"
  | "recovered_after_shell_failure";

export type DesktopUpdatePolicyMode = "in_app" | "manual_linux_package";

interface DesktopUpdatePolicy {
  mode: DesktopUpdatePolicyMode;
  releasePageBaseUrl: string;
  releaseTagPrefix: string;
}

interface ManualUpdateInfo {
  version: string;
  currentVersion: string;
  pypiVersion?: string | null;
  body?: string;
  date?: string;
}

function rawPypiVersion(raw: Record<string, unknown>): string | undefined {
  const value = raw.pypi_version;
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

export interface RetainedUpdateFailure {
  error: string;
  phase: UpdatePhase;
  progress: number;
  logs: string[];
}

const DEFAULT_UPDATE_POLICY: DesktopUpdatePolicy = {
  mode: "in_app",
  releasePageBaseUrl: "https://github.com/unslothai/unsloth/releases/tag/",
  releaseTagPrefix: "v",
};
const STARTUP_UPDATE_CHECK_DELAY_MS = 5000;
const PERIODIC_UPDATE_CHECK_INTERVAL_MS = 60 * 60 * 1000;
const BUNDLE_DOWNLOAD_POLL_MS = 500;
// A stalled native download would otherwise hold the update forever.
const BUNDLE_DOWNLOAD_WAIT_MS = 10 * 60 * 1000;

// Desktop quit never fires beforeunload, and only the renderer sees the shell installer.
function publishShellUpdateActive(active: boolean): void {
  if (!isTauri) return;
  void import("@tauri-apps/api/core")
    .then(({ invoke }) =>
      invoke("set_renderer_activity", { kind: "shell_update", active }),
    )
    .catch(() => {});
}

const UPDATE_VERSION_RE = /^v?\d+\.\d+\.\d+(?:(?:[-+][0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)|(?:\.(?:post|dev|rc)\d*)|(?:(?:post|dev|rc|a|b)\d*))?$/;

function normalizeUpdateVersion(version: string): string | null {
  const trimmed = version.trim();
  if (!UPDATE_VERSION_RE.test(trimmed)) return null;
  return trimmed.startsWith("v") ? trimmed.slice(1) : trimmed;
}

function manualReleasePageUrl(
  policy: DesktopUpdatePolicy,
  version: string,
): string | null {
  const normalized = normalizeUpdateVersion(version);
  if (!normalized) return null;
  return `${policy.releasePageBaseUrl}${policy.releaseTagPrefix}${normalized}`;
}

/** How the update drives the backend hook's attachment while it stops an attached server. */
export interface AttachedServerControl {
  /** Stop the health poll, or the shutdown reads as a crash and unmounts the update screen. */
  pause: () => void;
  /** The server survived the update: keep watching it. */
  resume: (port: number) => void;
  /** The server is gone: leave attached mode. */
  release: () => void;
  /** Rerun desktop preflight: reattach to whatever serves the install now, or start our own. */
  recover: () => void;
}

const NO_ATTACHED_SERVER: AttachedServerControl = {
  pause: () => {},
  resume: () => {},
  release: () => {},
  recover: () => {},
};

export function useTauriUpdate(
  externalServerPort: number | null = null,
  attachedServer: AttachedServerControl = NO_ATTACHED_SERVER,
) {
  const isExternalServer = externalServerPort !== null;
  const attachedServerRef = useRef(attachedServer);
  attachedServerRef.current = attachedServer;
  // Read at click time, so a retry after the server went away does not target its old port.
  const attachedPortRef = useRef(externalServerPort);
  attachedPortRef.current = externalServerPort;
  // The update in progress (or its retries) began attached, so a skip must not assume the port is free.
  const attachedUpdateRef = useRef(false);
  const [status, setStatus] = useState<UpdateStatus>("idle");
  const statusRef = useRef<UpdateStatus>("idle");
  const [info, setInfo] = useState<UpdateInfo | null>(null);
  const infoRef = useRef<UpdateInfo | null>(null);
  const [hasChecked, setHasChecked] = useState(false);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const progressRef = useRef(0);
  const [logs, setLogs] = useState<string[]>([]);
  const logsRef = useRef<string[]>([]);
  const [phase, setPhase] = useState<UpdatePhase | null>(null);
  const phaseRef = useRef<UpdatePhase | null>(null);
  const [dismissed, setDismissed] = useState(false);
  // An engine update was already installing when this app update started.
  const [withEngines, setWithEngines] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastFailure, setLastFailure] = useState<RetainedUpdateFailure | null>(null);
  const [updatePolicy, setUpdatePolicy] = useState<DesktopUpdatePolicy>(DEFAULT_UPDATE_POLICY);
  const updateRef = useRef<DesktopUpdateMetadata | null>(null);
  const checkedRef = useRef(false);
  const lastCheckAtRef = useRef<number | null>(null);
  const checkingRef = useRef(false);
  const updatingRef = useRef(false);
  // Windows kill-on-close: false after a failed re-arm; every backend start must check it. A reload
  // resets this ref, so the first gate asks natively.
  const cleanupRearmedRef = useRef(true);
  const cleanupCheckedRef = useRef(false);

  async function resumeCleanup(): Promise<boolean> {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      await invoke("resume_desktop_update_cleanup");
      cleanupRearmedRef.current = true;
    } catch (e) {
      console.error("Could not re-arm crash cleanup after a failed update:", e);
      cleanupRearmedRef.current = false;
    }
    return cleanupRearmedRef.current;
  }

  function updateStatus(next: UpdateStatus) {
    statusRef.current = next;
    setStatus(next);
  }

  // Only the native command's word that the server is gone ends attached mode; anything else
  // (a refusal, a failed stop, an IPC error) stays attached, so a skip starts no second backend.
  function settleAttachedServer(port: number, gone: boolean) {
    if (gone) {
      attachedPortRef.current = null;
      attachedServerRef.current.release();
    } else {
      attachedServerRef.current.resume(port);
    }
  }

  async function restartBackend() {
    // Still attached: the server never stopped, so there is nothing to restart.
    if (attachedPortRef.current !== null) return;
    if (attachedUpdateRef.current) {
      // A supervisor may have brought the stopped server back: let preflight reattach or start one.
      attachedServerRef.current.recover();
      return;
    }
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("start_server", { port: 8888 });
  }

  function replaceInfo(nextInfo: UpdateInfo | null) {
    infoRef.current = nextInfo;
    setInfo(nextInfo);
  }

  function offerUpdate(nextInfo: UpdateInfo) {
    const isNewOffer = infoRef.current?.version !== nextInfo.version;
    replaceInfo(nextInfo);
    if (isNewOffer) {
      setLastFailure(null);
      setError(null);
      setDismissed(false);
    }
    // An hourly re-offer of the same version must not reopen a dismissed banner.
    updateStatus("available");
  }

  function replaceLogs(nextLogs: string[]) {
    logsRef.current = nextLogs;
    setLogs(nextLogs);
  }

  function appendLog(line: string) {
    setLogs((prev) => {
      const next = [...prev.slice(-499), line];
      logsRef.current = next;
      return next;
    });
  }

  function setUpdateProgress(nextProgress: number) {
    progressRef.current = nextProgress;
    setProgress(nextProgress);
  }

  function setUpdatePhase(nextPhase: UpdatePhase | null) {
    phaseRef.current = nextPhase;
    setPhase(nextPhase);
  }

  function retainFailure(
    nextError: string,
    nextPhase: UpdatePhase = phaseRef.current ?? "backend",
  ) {
    const failure = {
      error: nextError,
      phase: nextPhase,
      progress: progressRef.current,
      logs: logsRef.current,
    };
    setLastFailure(failure);
    return failure;
  }

  /** `resolved` is false when the policy is a fail-safe guess. */
  async function resolveUpdatePolicy(): Promise<{
    policy: DesktopUpdatePolicy;
    resolved: boolean;
  }> {
    if (!isTauri) return { policy: DEFAULT_UPDATE_POLICY, resolved: true };
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const policy = await invoke<DesktopUpdatePolicy>("desktop_update_policy");
      setUpdatePolicy(policy);
      return { policy, resolved: true };
    } catch (e) {
      console.warn("Desktop update policy check failed:", e);
      const failSafePolicy: DesktopUpdatePolicy = {
        ...DEFAULT_UPDATE_POLICY,
        mode: "manual_linux_package",
      };
      setUpdatePolicy(failSafePolicy);
      return { policy: failSafePolicy, resolved: false };
    }
  }

  async function checkManualUpdate(policy: DesktopUpdatePolicy) {
    if (policy.mode !== "manual_linux_package") return false;
    const { invoke } = await import("@tauri-apps/api/core");
    const manualUpdate = await invoke<ManualUpdateInfo | null>(
      "check_desktop_manual_update",
    );
    if (!manualUpdate) return false;
    updateRef.current = null;
    offerUpdate({
      version: manualUpdate.version,
      currentVersion: manualUpdate.currentVersion,
      pypiVersion: manualUpdate.pypiVersion ?? undefined,
      body: manualUpdate.body,
      date: manualUpdate.date,
    });
    return true;
  }

  async function openManualUpdatePage(policy: DesktopUpdatePolicy, version: string) {
    const url = manualReleasePageUrl(policy, version);
    if (!url) {
      throw new Error(`Invalid desktop update version: ${version}`);
    }
    const { openUrl } = await import("@tauri-apps/plugin-opener");
    await openUrl(url);
  }

  async function checkForUpdate() {
    if (checkingRef.current || updatingRef.current) return;
    // A manual check covers startup, so the delayed timer must not repeat it.
    checkedRef.current = true;
    lastCheckAtRef.current = Date.now();
    checkingRef.current = true;
    setCheckError(null);
    updateStatus("checking");

    try {
      const { policy, resolved } = await resolveUpdatePolicy();

      if (policy.mode === "manual_linux_package") {
        // Self-gates on the real target_os, so it is authoritative even if policy is a guess.
        if (await checkManualUpdate(policy)) return;
        if (resolved) {
          // Rust resolved manual mode: rpm, tarball, or a .deb whose updater failed; latest.json's
          // linux-x86_64 entry is an AppImage they cannot apply.
          updateRef.current = null;
          replaceInfo(null);
          updateStatus("idle");
          return;
        }
        // Guessed policy, no manual offer: macOS, Windows, AppImage and .deb have an in-app path.
      }

      const update = await checkDesktopUpdate();
      if (update) {
        updateRef.current = update;
        offerUpdate({
          version: update.version,
          currentVersion: update.currentVersion,
          pypiVersion: rawPypiVersion(update.rawJson),
          body: update.body,
          date: update.date,
        });
      } else {
        updateRef.current = null;
        replaceInfo(null);
        updateStatus("idle");
      }
    } catch (e) {
      console.error("Update check failed:", e);
      setCheckError(String(e));
      updateStatus(infoRef.current ? "available" : "idle");
    } finally {
      checkingRef.current = false;
      setHasChecked(true);
    }
  }

  function checkForUpdateWhenSafe() {
    // Recovery owns version-specific state until the user settles it.
    if (statusRef.current === "error") return;
    void checkForUpdate();
  }

  const scheduledCheckRef = useRef(checkForUpdateWhenSafe);

  useEffect(() => {
    if (!isTauri) return;

    const startupTimer = setTimeout(() => {
      if (checkedRef.current) return;
      scheduledCheckRef.current();
    }, STARTUP_UPDATE_CHECK_DELAY_MS);
    const periodicTimer = setInterval(() => {
      scheduledCheckRef.current();
    }, PERIODIC_UPDATE_CHECK_INTERVAL_MS);
    const checkWhenVisibleAndDue = () => {
      if (document.hidden) return;
      const lastCheckAt = lastCheckAtRef.current;
      if (lastCheckAt === null) return;
      const elapsed = Date.now() - lastCheckAt;
      if (
        elapsed >= 0 &&
        elapsed < PERIODIC_UPDATE_CHECK_INTERVAL_MS
      ) {
        return;
      }
      scheduledCheckRef.current();
    };
    window.addEventListener("focus", checkWhenVisibleAndDue);
    document.addEventListener("visibilitychange", checkWhenVisibleAndDue);

    return () => {
      clearTimeout(startupTimer);
      clearInterval(periodicTimer);
      window.removeEventListener("focus", checkWhenVisibleAndDue);
      document.removeEventListener("visibilitychange", checkWhenVisibleAndDue);
    };
  }, []);

  async function ensureBundleDownloaded(): Promise<void> {
    setUpdatePhase("shell_download");
    updateStatus("downloading");
    setUpdateProgress(0);
    const version = updateRef.current?.version;
    if (!version) throw new Error("No desktop update has been checked.");
    let unlisten: (() => void) | null = null;
    const waitUntil = Date.now() + BUNDLE_DOWNLOAD_WAIT_MS;
    try {
      for (;;) {
        // A bundle retained by an earlier attempt is reused.
        const bundle = await desktopUpdateBundleStatus();
        if (bundle.downloaded && sameUpdateVersion(bundle.version, version)) {
          setUpdateProgress(100);
          return;
        }
        // A reload leaves the native download running with no listener, and a second one is refused.
        if (!bundle.downloading) break;
        if (Date.now() >= waitUntil) break;
        if (!unlisten) {
          unlisten = await listenDesktopUpdateDownload(version, setUpdateProgress);
        }
        await new Promise((resolve) =>
          setTimeout(resolve, BUNDLE_DOWNLOAD_POLL_MS),
        );
      }
    } finally {
      unlisten?.();
    }
    await downloadDesktopUpdate(version, setUpdateProgress);
  }

  async function runInstall(retry: boolean) {
    if (updatingRef.current) return;
    updatingRef.current = true;

    const cleanups: (() => void)[] = [];
    // Set while the attached server's poll is paused; settled exactly once, in finally at the latest.
    let attached: { port: number; gone: boolean } | null = null;
    try {
      // A retry re-enters here, and start_backend_update spawns a mutating child of its own.
      if (!(await crashCleanupReady())) return;
      const { policy } = await resolveUpdatePolicy();
      if (policy.mode === "manual_linux_package") {
        const version = info?.version ?? updateRef.current?.version;
        if (!version) return;
        try {
          await openManualUpdatePage(policy, version);
          setDismissed(true);
          setError(null);
        } catch (manualError) {
          const msg = String(manualError);
          setError(msg);
          toast.error("Could not open release page", { description: msg });
        }
        return;
      }

      const update = updateRef.current;
      if (!update) return;

      const { invoke } = await import("@tauri-apps/api/core");
      if (!(await invoke<boolean>("confirm_backend_update"))) return;
      // A retry keeps the first attempt's answer: its engine install died with the backend.
      if (!retry) setWithEngines(engineUpdateInFlight());
      const stopAttachedPort = attachedPortRef.current;
      attachedUpdateRef.current =
        stopAttachedPort !== null || (retry && attachedUpdateRef.current);
      setUpdatePhase("backend");
      updateStatus("updating-backend");
      replaceLogs([]);
      setUpdateProgress(0);
      setError(null);
      setCheckError(null);
      setLastFailure(null);
      setDismissed(false);

      const { listen } = await import("@tauri-apps/api/event");
      const unlistenProgress = await listen<string>(
        "update-progress",
        (e) => {
          appendLog(e.payload);
        },
      );
      cleanups.push(unlistenProgress);
      if (stopAttachedPort !== null) {
        const unlistenAttached = await listen<string>(
          "update-attached-server",
          () => {
            if (attached) attached.gone = true;
          },
        );
        cleanups.push(unlistenAttached);
        attached = { port: stopAttachedPort, gone: false };
        attachedServerRef.current.pause();
      }

      // The command's own result, not an event: a listener that failed to register would wait forever.
      let backendResult: "complete" | string;
      try {
        await invoke("start_backend_update", { stopAttachedPort });
        backendResult = "complete";
      } catch (e) {
        backendResult = String(e);
      }
      if (attached) {
        settleAttachedServer(attached.port, attached.gone);
        attached = null;
      }

      if (backendResult !== "complete") {
        retainFailure(backendResult, "backend");
        setError(backendResult);
        updateStatus("error");
        return;
      }

      await ensureBundleDownloaded();
      setUpdatePhase("shell_install");
      updateStatus("installing");

      // `update::is_update_running` is already false; quitting mid-install leaves a half-updated app.
      publishShellUpdateActive(true);
      try {
        await installDesktopUpdate();
      } catch (installError) {
        // Failed or cancelled: bring the stood-down cleanup back.
        await resumeCleanup();
        throw installError;
      } finally {
        publishShellUpdateActive(false);
      }

      // No kill-on-close re-arm: relaunch() starts the replacement as a child inheriting this job.
      // Kept in the recovery scope so a throw restores cleanup.
      try {
        // relaunch() re-execs with the original argv, so flag the inherited --hidden as not a login start.
        await invoke("mark_in_app_relaunch");
        const { relaunch } = await import("@tauri-apps/plugin-process");
        await relaunch();
      } catch (relaunchError) {
        // No replacement process, so the marker would unhide a later login start.
        await invoke("clear_in_app_relaunch").catch(() => {});
        await resumeCleanup();
        throw relaunchError;
      }
    } catch (e) {
      console.error("Update failed:", e);
      const msg = String(e);

      if (phaseRef.current === "shell_download" || phaseRef.current === "shell_install") {
        // Starting a backend with kill-on-close disabled would orphan it.
        if (!(await crashCleanupReady())) {
          retainFailure(msg, phaseRef.current ?? "shell_install");
          return;
        }
        try {
          await restartBackend();
          retainFailure(msg, "recovered_after_shell_failure");
          toast.error("App update failed", {
            description:
              "Backend was updated. Copy diagnostics from the update banner if you need support.",
          });
          setError(null);
          updateStatus("idle");
          setDismissed(false);
          setUpdatePhase("recovered_after_shell_failure");
        } catch {
          retainFailure(msg, phaseRef.current ?? "shell_install");
          setError(msg);
          updateStatus("error");
        }
      } else {
        retainFailure(msg, phaseRef.current ?? "backend");
        setError(msg);
        updateStatus("error");
      }
    } finally {
      if (attached) settleAttachedServer(attached.port, attached.gone);
      updatingRef.current = false;
      cleanup(cleanups);
    }
  }

  function installUpdate() {
    return runInstall(false);
  }

  async function retryUpdate() {
    updatingRef.current = false;
    await runInstall(true);
  }

  /** Every path that starts a child has to clear this first. */
  async function crashCleanupReady(): Promise<boolean> {
    if (!cleanupCheckedRef.current) {
      cleanupCheckedRef.current = true;
      try {
        const { invoke } = await import("@tauri-apps/api/core");
        cleanupRearmedRef.current = await invoke<boolean>("desktop_update_cleanup_armed");
      } catch {
        // Fail closed on desktop and let the gate re-arm.
        cleanupRearmedRef.current = !isTauri;
      }
    }
    if (cleanupRearmedRef.current) return true;
    if (await resumeCleanup()) return true;
    setError(
      "Crash cleanup could not be re-armed. Restart Unsloth before continuing.",
    );
    updateStatus("error");
    return false;
  }

  async function skipAndRestart() {
    const skippedError = error;
    if (!(await crashCleanupReady())) return;
    try {
      await restartBackend();
      if (skippedError) {
        retainFailure(skippedError, phaseRef.current ?? "recovered_after_shell_failure");
        setDismissed(false);
      } else {
        setDismissed(true);
      }
      updateStatus("idle");
      setError(null);
      replaceLogs([]);
    } catch (e) {
      const msg = String(e);
      retainFailure(msg, phaseRef.current ?? "backend");
      setError(msg);
      updateStatus("error");
    }
  }

  function dismiss() {
    setDismissed(true);
  }

  function copyDiagnostics(): Promise<CopySupportDiagnosticsResult> {
    const failure = lastFailure;
    return copySupportDiagnostics({
      status: failure ? "error" : status,
      error: failure?.error ?? error,
      lastUiLogLines: failure?.logs ?? logs,
      flow: "update",
      updatePhase: failure?.phase ?? phase,
      updateProgress: failure?.progress ?? progress,
    });
  }

  const manualReleaseUrl =
    updatePolicy.mode === "manual_linux_package" && info
      ? manualReleasePageUrl(updatePolicy, info.version)
      : null;
  const releasePageUrl = info ? manualReleasePageUrl(updatePolicy, info.version) : null;

  return {
    status,
    info,
    hasChecked,
    checkError,
    progress,
    logs,
    dismissed,
    withEngines,
    error,
    phase,
    lastFailure,
    isExternalServer,
    externalServerPort,
    updatePolicyMode: updatePolicy.mode,
    manualReleaseUrl,
    releasePageUrl,
    checkForUpdate,
    installUpdate,
    retryUpdate,
    skipAndRestart,
    dismiss,
    copyDiagnostics,
  };
}

export type TauriUpdateController = ReturnType<typeof useTauriUpdate>;

function cleanup(fns: (() => void)[]) {
  for (const fn of fns) {
    try {
      fn();
    } catch {
      // ignore
    }
  }
}
