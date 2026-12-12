// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: hydrate remote profiles before startup and isolate local backend lifecycle.
// Modified 2026-11-27: close switch races, synchronize selected origins, and accept settings profile selection.
// Modified 2026-11-27: verify stored hubs natively, retry mirror sync, and settle managed starts across switches.

import {
  useEffect,
  useState,
  useCallback,
  useRef,
  useSyncExternalStore,
} from "react";
import {
  getApiTarget,
  isTauri,
  setApiBase,
} from "@/lib/api-base";
import { setRemoteApiBase } from "@/lib/api-target";
import { toast } from "@/lib/toast";
import { invalidateHardwareInfo } from "@/hooks/use-hardware-info";
import {
  MANAGED_ENVIRONMENT_BUSY,
  MANAGED_ENVIRONMENT_UPDATING,
  preflightStaleMessage,
  runtimeRepairFailureMessage,
  runtimeRepairRecurrenceMessage,
  isLlamaRuntimeReason,
} from "@/hooks/backend-preflight-message";
import {
  recordRuntimeRepair,
  wasRuntimeRepairedRecently,
} from "@/hooks/runtime-repair-history";
import {
  copySupportDiagnostics,
  type CopySupportDiagnosticsResult,
} from "@/lib/tauri-diagnostics";
import {
  clearProfileSession,
  clearTauriAuthFailure,
  CONNECTION_PROFILE_SELECTED_EVENT,
  getTauriAuthFailure,
  loadConnectionProfiles,
  readProfileSession,
  saveConnectionProfiles,
  selectConnectionProfile,
  sessionAccount,
  verifyStudioHub,
  type ConnectionProfile,
} from "@/features/auth";
import { switchBrowserAccountProfile } from "@/lib/account-transition";
import {
  APP_CLOSING_CANCELLED_EVENT,
  APP_CLOSING_EVENT,
  clearAppClosing,
  isAppClosing,
  markAppClosing,
  subscribeAppClosing,
} from "@/components/tauri/closing-signal";
import {
  INITIAL_STARTUP_MESSAGE,
  SERVER_STARTUP_MESSAGE,
  UPDATE_STARTUP_MESSAGE,
  startupMessageFromLog,
  type StartupMessage,
} from "@/components/tauri/startup-messages";
import {
  clearServerStopIntent,
  hasServerStopIntent,
  markServerStopIntent,
} from "./server-stop-intent";
import {
  createPortWakeSignal,
  waitForManagedServerPort,
} from "./managed-server-port";

export type BackendStatus =
  | "checking"
  | "not-installed"
  | "installing"
  | "install-error"
  | "needs-elevation"
  | "repairing"
  | "repair-error"
  | "starting"
  | "running"
  | "stopped"
  | "error";

function syncTrayStatus(status: BackendStatus) {
  if (!isTauri) return;
  import("@tauri-apps/api/core")
    .then(({ invoke }) => invoke("set_tray_server_status", { status }))
    .catch(() => {});
}

type DesktopPreflightDisposition =
  | "not_installed"
  | "managed_ready"
  | "managed_stale"
  | "owned_ready"
  | "owned_stale"
  | "attached_ready"
  | "external_conflict";

interface DesktopPreflightResult {
  disposition: DesktopPreflightDisposition;
  reason: string | null;
  port: number | null;
  can_auto_repair: boolean;
  managed_bin: string | null;
}

const MANAGED_ENVIRONMENT_POLL_MS = 5_000;
// Low frequency on purpose: a hub that goes down mid-session only needs to surface
// within a minute, and the tick reuses the same verification as the initial connect.
const REMOTE_HUB_HEALTH_POLL_MS = 60_000;
// Five minutes; bounds only a gate held outside this app, e.g. a terminal update at a prompt.
const MANAGED_ENVIRONMENT_WAIT_POLLS = 60;

/** Settings announces a verified profile; this hook owns the live target switch. */
const OWNER_LOCAL_USERNAME = "unsloth";

type StartupProfile =
  | { kind: "local" }
  | { kind: "remote"; profile: ConnectionProfile };

type RemoteProfileSync = {
  reloadRequired: boolean;
};

/** Native health check: works before a newly added origin is in the webview's CSP. */
async function verifyRemoteHubNatively(
  hubUrl: string,
): Promise<{ studioRootId: string }> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<{ studioRootId: string }>("verify_remote_hub", { baseUrl: hubUrl });
}

function hubIdentityError(profile: ConnectionProfile): Error {
  const error = new Error(
    `The Studio hub at ${profile.hubUrl} is not the install this profile was paired with (its identity changed). Remove the profile and add the hub again to trust the new install.`,
  ) as Error & { code?: string };
  error.code = "hub-identity-changed";
  return error;
}

function isHubIdentityError(cause: unknown): boolean {
  return (
    typeof cause === "object" &&
    cause !== null &&
    (cause as { code?: unknown }).code === "hub-identity-changed"
  );
}

function isHubIdentityRefusal(cause: unknown): boolean {
  if (isHubIdentityError(cause)) return true;
  return (
    typeof cause === "object" &&
    cause !== null &&
    (cause as { code?: unknown }).code === "hub-identity-missing"
  );
}

/**
 * The profile's saved session belongs to the install that was paired, not to
 * whatever now answers at the URL: a reinstalled hub or a repointed tunnel
 * must never silently inherit it. Profiles stored before pinning existed pin
 * on their first verified connect instead.
 */
function assertProfileHubIdentity(
  profile: ConnectionProfile,
  studioRootId: string,
): void {
  if (profile.hubId && studioRootId !== profile.hubId) {
    throw hubIdentityError(profile);
  }
}

function pinProfileHubIdentity(
  profile: ConnectionProfile,
  studioRootId: string,
): void {
  if (profile.hubId || !studioRootId) return;
  try {
    const stored = loadConnectionProfiles();
    if (!stored.profiles.some((candidate) => candidate.id === profile.id)) return;
    saveConnectionProfiles(
      stored.profiles.map((candidate) =>
        candidate.id === profile.id ? { ...candidate, hubId: studioRootId } : candidate,
      ),
    );
  } catch {
    // Pinning is best effort: an unpinned profile verifies again next connect.
  }
}

async function verifiedStoredHubUrls(
  profiles: readonly ConnectionProfile[],
): Promise<string[]> {
  const results = await Promise.all(
    profiles.map(async (profile) => {
      try {
        const verified = await verifyRemoteHubNatively(profile.hubUrl);
        // An install whose identity no longer matches the pin is not verified.
        if (profile.hubId && verified?.studioRootId !== profile.hubId) {
          return null;
        }
        return profile.hubUrl;
      } catch {
        return null;
      }
    }),
  );
  return results.filter((hubUrl): hubUrl is string => hubUrl !== null);
}

/** Mirrors only origins whose hubs answered health in this process; unverified URLs are excluded. */
async function synchronizeVerifiedProfiles(
  profiles: readonly ConnectionProfile[],
): Promise<RemoteProfileSync> {
  const verified = await verifiedStoredHubUrls(profiles);
  if (verified.length === 0) return { reloadRequired: false };
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<RemoteProfileSync>("sync_remote_profiles", {
    hubUrls: verified,
  });
}

/**
 * Empty the native mirror when no profiles remain. Removal syncs best-effort,
 * so a failed removal sync must not leave the last hub's origin mirrored
 * forever: with no stored profiles there is nothing legitimate to mirror.
 */
async function clearRemoteProfileMirror(): Promise<void> {
  const { invoke } = await import("@tauri-apps/api/core");
  await invoke("sync_remote_profiles", { hubUrls: [] });
}

function externalConflictMessage(preflight: DesktopPreflightResult) {
  if (preflight.reason === "desktop_owned_backend_active") {
    return preflight.port
      ? `A desktop-owned Unsloth server for this install is already running on port ${preflight.port}. Quit the other desktop app instance, then try again.`
      : "A desktop-owned Unsloth server for this install is already running. Quit the other desktop app instance, then try again.";
  }

  if (preflight.reason === "desktop_owned_backend_starting") {
    return "The desktop-owned Unsloth backend is still starting. Wait a moment, then try again.";
  }

  // Unattributable backends are stepped over at launch; only a mutation refuses, with
  // external_conflict_message from commands.rs.

  if (preflight.reason?.startsWith("desktop_owned_backend_unmanageable:")) {
    return preflight.port
      ? `A desktop-owned Unsloth backend on port ${preflight.port} cannot be safely controlled by this desktop app. Stop that backend, then reopen Unsloth.`
      : "A desktop-owned Unsloth backend cannot be safely controlled by this desktop app. Stop that backend, then reopen Unsloth.";
  }

  return preflight.port
    ? `An Unsloth server for this install is already running from a terminal on port ${preflight.port}. Stop that server, or run \`unsloth studio update\` from that terminal before using the desktop app.`
    : "An Unsloth server for this install is already running from a terminal. Stop that server, or run `unsloth studio update` from that terminal before using the desktop app.";
}

export function useTauriBackend() {
  const [status, setStatus] = useState<BackendStatus>("checking");
  const statusRef = useRef<BackendStatus>(status);
  const [logs, setLogs] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [installDiskFull, setInstallDiskFull] = useState(false);
  // Guard against double startServer calls
  const startingRef = useRef(false);
  const stoppingRef = useRef(false);
  const updateAfterTakeoverRef = useRef(false);
  const takeoverRef = useRef(false);
  const mountedRef = useRef(false);
  const portRef = useRef<number | null>(null);
  const portWakeRef = useRef(createPortWakeSignal());
  // commands.rs's watchdog kills a timed-out backend ~30 s later with a payload-free server-crashed;
  // this keeps the timeout's log tail on screen.
  const startTimedOutRef = useRef(false);
  const [currentStepIndex, setCurrentStepIndex] = useState(-1);
  const [elevationPackages, setElevationPackages] = useState<string[]>([]);
  const [progressDetail, setProgressDetail] = useState<string | null>(null);
  const [startupMessage, setStartupMessage] = useState<StartupMessage>(
    INITIAL_STARTUP_MESSAGE,
  );
  // Dedupe step names (Strict Mode, event replay).
  const seenStepsRef = useRef(new Set<string>());
  // Port of the attached server we did not spawn.
  const [externalServerPort, setExternalServerPort] = useState<number | null>(null);
  const isExternalServer = externalServerPort !== null;
  const externalPollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const externalPollAbortedRef = useRef(false);
  // Low-frequency health poll for the active remote hub; local mode never starts one.
  const remoteHubHealthPollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  // Whether the latest poll tick failed, so only a recovery tick restores running status.
  const remoteHubHealthFailedRef = useRef(false);
  const environmentWaitRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const environmentWaitPollsRef = useRef(0);
  const authFailureRef = useRef<string | null>(getTauriAuthFailure());
  const elevationResumeRef = useRef<"install" | "repair" | null>(null);
  const chatOnlyRef = useRef(false);
  // Whether the repair in flight was asked to skip straight to the installer. Read back by
  // approveElevation, which restarts the repair after the system packages land.
  const forcedRepairRef = useRef(false);
  const repairReasonRef = useRef<string | null>(null);
  // Retry may repair a recently repaired runtime; only the automatic launch-time repair is held.
  const allowHeldRuntimeRepairRef = useRef(false);
  // One preflight and one repair at a time; rapid Retry clicks raced the installer.
  const preflightInFlightRef = useRef(false);
  const repairInFlightRef = useRef(false);
  const [tauriEventsReady, setTauriEventsReady] = useState(!isTauri);
  // Null is deliberately unhydrated: no native lifecycle may run until the persisted choice is read.
  const [startupProfile, setStartupProfile] = useState<StartupProfile | null>(null);
  const startupProfileRef = useRef<StartupProfile | null>(null);
  const [profileHydrationError, setProfileHydrationError] = useState<string | null>(null);
  const remoteGenerationRef = useRef(0);
  // One relaunch attempt per mount: React StrictMode double-invokes the hydration effect,
  // and the second invocation must join the first attempt instead of marking and
  // relaunching again. The attempt stays cached after failure so a duplicate hydration
  // cannot retry on its own; an explicit user retry clears it first, because that is a
  // new attempt.
  const relaunchAttemptRef = useRef<Promise<void> | null>(null);
  // Bumped only when a remote profile becomes the active target, never by a benign local port refresh.
  const remoteActivationRef = useRef(0);
  // Read through: the listener lives in an effect that cannot reach this render's setState.
  const closing = useSyncExternalStore(subscribeAppClosing, isAppClosing);

  function setBackendStatus(nextStatus: BackendStatus) {
    if (authFailureRef.current) return;
    // A native install or repair outlives a reload; do not let the next poll overwrite its state.
    stopManagedEnvironmentWait();
    statusRef.current = nextStatus;
    setStatus(nextStatus);
    setInstallDiskFull(false);
    syncTrayStatus(nextStatus);
  }

  function setBackendError(
    nextError: string,
    nextStatus: BackendStatus = "error",
    diskFull = false,
  ) {
    if (authFailureRef.current) return;
    stopManagedEnvironmentWait();
    statusRef.current = nextStatus;
    setStatus(nextStatus);
    setError(nextError);
    setInstallDiskFull(diskFull);
    syncTrayStatus(nextStatus);
  }

  function clearBackendError() {
    if (authFailureRef.current) return;
    setError(null);
  }

  function setRunningStatus() {
    setBackendStatus("running");
  }

  function setAuthFailure(detail: string) {
    authFailureRef.current = detail;
    statusRef.current = "error";
    setStatus("error");
    setError(detail);
    syncTrayStatus("error");
  }

  function clearAuthFailure() {
    authFailureRef.current = null;
    clearTauriAuthFailure();
  }

  function isRemoteProfileActive(): boolean {
    return startupProfileRef.current?.kind === "remote";
  }

  function activateStartupProfile(profile: StartupProfile) {
    startupProfileRef.current = profile;
    setStartupProfile(profile);
  }

  /** The destination hub's own signed-in name, so its keyed browser data survives the switch. */
  function accountUsernameForProfile(
    profileId: string | null,
    hubUrl?: string | null,
  ): string {
    if (profileId === null) return OWNER_LOCAL_USERNAME;
    try {
      return (
        sessionAccount(
          readProfileSession(profileId, undefined, hubUrl ?? undefined)
            .accessToken,
          profileId,
        )?.username ?? OWNER_LOCAL_USERNAME
      );
    } catch {
      return OWNER_LOCAL_USERNAME;
    }
  }

  async function connectRemote(profile: ConnectionProfile) {
    // Retry and the startup effect can both request the same reconnect; the first one
    // owns it. The coalescing check must run before the generation bump below: a call
    // that deferred to the in-flight attempt and still bumped the generation would
    // invalidate that attempt's result, stranding the status at "checking" with no
    // owner left to settle it.
    const currentTarget = getApiTarget();
    if (
      statusRef.current === "running" &&
      currentTarget.kind === "remote" &&
      currentTarget.profileId === profile.id
    ) {
      // Already connected (e.g. a StrictMode remount re-ran the startup effect):
      // make sure the health poll survived the remount instead of verifying again.
      startRemoteHubHealthPoll(profile);
      return;
    }
    if (
      statusRef.current === "checking" &&
      currentTarget.kind === "remote" &&
      currentTarget.profileId === profile.id
    ) {
      // A connect for this profile is already verifying; it starts the poll on success.
      return;
    }
    const generation = ++remoteGenerationRef.current;
    // Effects schedule async connection work; a profile switch before that work runs wins.
    await Promise.resolve();
    if (
      generation !== remoteGenerationRef.current ||
      startupProfileRef.current?.kind !== "remote" ||
      startupProfileRef.current.profile.id !== profile.id
    ) {
      return;
    }
    stopExternalServerPoll();
    stopRemoteHubHealthPoll();
    stopManagedEnvironmentWait();
    setError(null);
    clearAuthFailure();
    // Keep the failed target remote as well: an unhealthy hub must never fall back to loopback.
    ++remoteActivationRef.current;
    setRemoteApiBase(profile.id, profile.hubUrl);
    setBackendStatus("checking");
    try {
      const verified = await verifyStudioHub(profile.hubUrl);
      assertProfileHubIdentity(profile, verified.studioRootId);
      pinProfileHubIdentity(profile, verified.studioRootId);
      if (
        generation !== remoteGenerationRef.current ||
        startupProfileRef.current?.kind !== "remote" ||
        startupProfileRef.current.profile.id !== profile.id
      ) {
        return;
      }
      setRunningStatus();
      startRemoteHubHealthPoll(profile);
    } catch (cause) {
      if (generation !== remoteGenerationRef.current) return;
      if (isHubIdentityRefusal(cause)) {
        // The paired install is gone: retire its stored session so no later
        // request can present the old install's tokens to the new one. The
        // target stays remote — an identity change never falls back either.
        clearProfileSession(profile.id);
      }
      // A hub that was never healthy gets no poll; the next tick would only re-report it.
      stopRemoteHubHealthPoll();
      setBackendError(String(cause));
    }
  }

  async function signInRemote(profile: ConnectionProfile) {
    const generation = ++remoteGenerationRef.current;
    if (profile.hubId) {
      // Recovery sign-in must not bypass an identity refusal: a pinned
      // profile signs in only to the install it was paired with. Other
      // verification failures (a hub that is simply down) keep the existing
      // flow — the sign-in attempt itself surfaces them.
      try {
        const verified = await verifyStudioHub(profile.hubUrl);
        assertProfileHubIdentity(profile, verified.studioRootId);
      } catch (cause) {
        if (isHubIdentityRefusal(cause)) {
          if (generation === remoteGenerationRef.current) {
            clearProfileSession(profile.id);
            setBackendError(String(cause));
          }
          return;
        }
      }
      // A profile switch during verification supersedes this sign-in; the
      // newer activation owns the target and status now.
      if (generation !== remoteGenerationRef.current) return;
    }
    ++remoteActivationRef.current;
    setRemoteApiBase(profile.id, profile.hubUrl);
    setError(null);
    clearAuthFailure();
    // The remote-aware auth bootstrap routes to this profile's login, never desktop_auth.
    setRunningStatus();
  }

  async function switchToLocal() {
    if (!isRemoteProfileActive()) return;
    // Fence the old target before the browser-account reset can await native page closing.
    ++remoteGenerationRef.current;
    // Persist first: the reset reloads before this function can continue.
    selectConnectionProfile(null);
    stopExternalServerPoll();
    stopRemoteHubHealthPoll();
    stopManagedEnvironmentWait();
    try {
      if (
        await switchBrowserAccountProfile(
          null,
          OWNER_LOCAL_USERNAME,
          "/login",
        )
      ) {
        // The reset navigates into local sign-in with the already-saved selection.
        return;
      }
    } catch (cause) {
      // Do not show the previous hub's account data under local credentials.
      setBackendError(String(cause));
      return;
    }
    setApiBase(0);
    setError(null);
    setProfileHydrationError(null);
    clearAuthFailure();
    clearServerStopIntent();
    mountedRef.current = false;
    setBackendStatus("checking");
    activateStartupProfile({ kind: "local" });
    // The marker was already local (a hub that never signed in), so no account reset
    // reload occurred. Reload into local startup so the old hub's login UI is retired.
    if (typeof window !== "undefined" && typeof window.location?.assign === "function") {
      window.location.assign("/login");
    }
  }

  /** Another hub needs the old account-scoped state gone before its first request:
   * activating the startup profile hands that to the startup effect, which reconciles
   * the browser account in connectRemoteAtStartup before connecting. */
  function activateRemoteProfile(profile: ConnectionProfile) {
    stopRemoteHubHealthPoll();
    mountedRef.current = false;
    setProfileHydrationError(null);
    setError(null);
    activateStartupProfile({ kind: "remote", profile });
  }

  /**
   * Every remote activation routes through here: retire the previous account's
   * browser state before connecting. This must live at activation, not only in the
   * selection announcement — a relaunch after selecting a saved hub never announces
   * the switch, so without this the new process would auto-auth into the hub while
   * the browser-account marker still names the old account, leaving its drafts and
   * account-keyed state active under the new hub's session. When the marker already
   * names this hub's account the check is a no-op and the connect proceeds.
   */
  async function connectRemoteAtStartup(profile: ConnectionProfile) {
    try {
      if (
        await switchBrowserAccountProfile(
          profile.id,
          accountUsernameForProfile(profile.id, profile.hubUrl),
          "/login",
        )
      ) {
        // The reset navigates; the next startup hydration connects with the marker set.
        return;
      }
    } catch (cause) {
      // Do not connect under the previous account's browser state.
      setBackendError(String(cause));
      return;
    }
    await connectRemote(profile);
  }

  function stopRemoteHubHealthPoll() {
    if (remoteHubHealthPollRef.current) {
      clearInterval(remoteHubHealthPollRef.current);
      remoteHubHealthPollRef.current = null;
    }
  }

  /**
   * Low-frequency health check for the active remote hub. A tick failure surfaces
   * through the existing error path (so the tray follows) without falling back to
   * loopback and without clearing the profile's session tokens: a transport
   * failure is not an auth rejection. The next tick is the retry; a tick that
   * succeeds after a failure restores running status without a manual retry.
   * Stale ticks for a superseded generation do nothing.
   */
  function startRemoteHubHealthPoll(profile: ConnectionProfile) {
    if (!isRemoteProfileActive()) return;
    stopRemoteHubHealthPoll();
    const generation = remoteGenerationRef.current;
    remoteHubHealthFailedRef.current = false;
    const pollIsCurrent = () =>
      generation === remoteGenerationRef.current &&
      startupProfileRef.current?.kind === "remote" &&
      startupProfileRef.current.profile.id === profile.id;
    remoteHubHealthPollRef.current = setInterval(async () => {
      if (!pollIsCurrent()) return;
      try {
        const verified = await verifyStudioHub(profile.hubUrl);
        if (!pollIsCurrent()) return;
        if (profile.hubId && verified.studioRootId !== profile.hubId) {
          // Identity changes do not heal by retrying: stop trusting this hub,
          // and retire the paired install's session so its tokens cannot be
          // presented to the install that replaced it.
          remoteHubHealthFailedRef.current = true;
          stopRemoteHubHealthPoll();
          clearProfileSession(profile.id);
          setBackendError(String(hubIdentityError(profile)));
          return;
        }
        pinProfileHubIdentity(profile, verified.studioRootId);
      } catch (cause) {
        if (!pollIsCurrent()) return;
        if (isHubIdentityRefusal(cause)) {
          // A healthy Studio backend reporting no identity is an identity
          // refusal, not a transport failure: stop trusting it and retire
          // the paired session, exactly like a changed identity.
          remoteHubHealthFailedRef.current = true;
          stopRemoteHubHealthPoll();
          clearProfileSession(profile.id);
          setBackendError(String(cause));
          return;
        }
        // Keep the failed target remote: never fall back to loopback, and never
        // clear the session tokens for a transport failure.
        remoteHubHealthFailedRef.current = true;
        setBackendError(
          `The Studio hub at ${profile.hubUrl} stopped responding: ${String(cause)}`,
        );
        return;
      }
      if (!pollIsCurrent()) return;
      if (remoteHubHealthFailedRef.current) {
        remoteHubHealthFailedRef.current = false;
        clearBackendError();
        setRunningStatus();
      }
    }, REMOTE_HUB_HEALTH_POLL_MS);
  }

  function stopExternalServerPoll() {
    externalPollAbortedRef.current = true;
    if (externalPollRef.current) {
      clearInterval(externalPollRef.current);
      externalPollRef.current = null;
    }
  }

  function startExternalServerPoll(port: number) {
    if (isRemoteProfileActive()) return;
    stopExternalServerPoll();
    externalPollAbortedRef.current = false;
    let failures = 0;
    externalPollRef.current = setInterval(async () => {
      if (externalPollAbortedRef.current) return;
      try {
        const { invoke } = await import("@tauri-apps/api/core");
        const healthy = await invoke<boolean>("check_health", { port });
        if (externalPollAbortedRef.current) return;
        if (healthy) {
          failures = 0;
        } else {
          failures++;
        }
      } catch {
        if (externalPollAbortedRef.current) return;
        failures++;
      }
      if (failures >= 3) {
        stopExternalServerPoll();
        setExternalServerPort(null);
        setBackendError("External server is no longer responding");
      }
    }, 15_000);
  }

  useEffect(() => {
    statusRef.current = status;
  }, [status]);

  function stopManagedEnvironmentWait() {
    if (environmentWaitRef.current) {
      clearTimeout(environmentWaitRef.current);
      environmentWaitRef.current = null;
    }
    environmentWaitPollsRef.current = 0;
  }

  function waitForManagedEnvironment(bounded: boolean) {
    // setBackendStatus is a no-op here, so the poll would run on behind the error.
    if (authFailureRef.current) return;
    if (bounded && environmentWaitPollsRef.current >= MANAGED_ENVIRONMENT_WAIT_POLLS) {
      setBackendError(
        "Another Unsloth install or update, such as `unsloth studio update` in a terminal, is still running. Retry once it finishes.",
      );
      return;
    }
    // Read before setBackendStatus, which resets the count.
    const polls = bounded ? environmentWaitPollsRef.current + 1 : 0;
    setStartupMessage(UPDATE_STARTUP_MESSAGE);
    setBackendStatus("starting");
    environmentWaitPollsRef.current = polls;
    environmentWaitRef.current = setTimeout(() => {
      environmentWaitRef.current = null;
      void checkInstallAndStart();
    }, MANAGED_ENVIRONMENT_POLL_MS);
  }

  async function checkInstallAndStart() {
    // Honor a persisted stop before preflight; the native command can adopt a reaping backend.
    if (hasServerStopIntent()) {
      setBackendStatus("stopped");
      return;
    }
    if (preflightInFlightRef.current) return;
    if (getApiTarget().kind !== "local") return;
    preflightInFlightRef.current = true;
    // Remote activation, not an ordinary local target mutation, invalidates a local probe.
    const remoteActivation = remoteActivationRef.current;
    let probeDiscarded = false;
    const localProbeIsCurrent = () =>
      !isRemoteProfileActive() && getApiTarget().kind === "local";
    const allowHeldRuntimeRepair = allowHeldRuntimeRepairRef.current;
    allowHeldRuntimeRepairRef.current = false;
    // A later call may hold the flag by the finally; clearing it unowned lets a third preflight in.
    let ownsPreflight = true;
    const releasePreflight = () => {
      if (!ownsPreflight) return;
      ownsPreflight = false;
      preflightInFlightRef.current = false;
    };
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      if (!localProbeIsCurrent()) {
        return;
      }

      const preflight = await invoke<DesktopPreflightResult>("desktop_preflight");
      // The target can change while the native probe is in flight; a stale answer must not adopt,
      // publish loopback, or replace a remote status. A benign local port refresh keeps the probe:
      // only remote activation or a non-local target discards it.
      if (!localProbeIsCurrent() || remoteActivationRef.current !== remoteActivation) {
        probeDiscarded = true;
        return;
      }
      // Held longer, it swallows the Retry server-start-timeout offers.
      releasePreflight();
      switch (preflight.disposition) {
        case "attached_ready": {
          if (!preflight.port) {
            setBackendError("Desktop preflight found a backend without a port.");
            return;
          }
          setApiBase(preflight.port);
          portRef.current = preflight.port;
          setExternalServerPort(preflight.port);
          setStartupMessage(SERVER_STARTUP_MESSAGE);
          setRunningStatus();
          startExternalServerPoll(preflight.port);
          return;
        }
        case "owned_ready":
          if (!preflight.port) {
            setBackendError("Desktop preflight found an owned backend without a port.");
            return;
          }
          setApiBase(preflight.port);
          portRef.current = preflight.port;
          setExternalServerPort(null);
          stopExternalServerPoll();
          setStartupMessage(SERVER_STARTUP_MESSAGE);
          setRunningStatus();
          return;
        case "managed_ready":
          setExternalServerPort(null);
          stopExternalServerPoll();
          setBackendStatus("starting");
          await startManagedServer();
          return;
        case "owned_stale":
        case "managed_stale":
          setExternalServerPort(null);
          stopExternalServerPoll();
          if (
            preflight.reason === MANAGED_ENVIRONMENT_BUSY ||
            preflight.reason === MANAGED_ENVIRONMENT_UPDATING
          ) {
            allowHeldRuntimeRepairRef.current = allowHeldRuntimeRepair;
            waitForManagedEnvironment(preflight.reason === MANAGED_ENVIRONMENT_BUSY);
            return;
          }
          if (preflight.can_auto_repair) {
            if (!allowHeldRuntimeRepair && wasRuntimeRepairedRecently(preflight.reason)) {
              setBackendError(runtimeRepairRecurrenceMessage());
            } else {
              await startRepair({ preflightReason: preflight.reason });
            }
          } else {
            setBackendError(
              preflightStaleMessage(preflight.disposition, preflight.reason),
            );
          }
          return;
        case "external_conflict":
          setExternalServerPort(null);
          stopExternalServerPoll();
          setBackendError(externalConflictMessage(preflight));
          return;
        case "not_installed":
          setBackendStatus("not-installed");
          return;
      }
    } catch (e) {
      if (!localProbeIsCurrent() || remoteActivationRef.current !== remoteActivation) {
        probeDiscarded = true;
      } else {
        setBackendError(String(e));
      }
    } finally {
      releasePreflight();
      // A probe suppressed while a remote target held the app must not strand a later local
      // selection at "checking": run the local preflight again once local owns the target.
      if (probeDiscarded && !isRemoteProfileActive() && getApiTarget().kind === "local") {
        void checkInstallAndStart();
      }
    }
  }

  async function startManagedServer() {
    if (isRemoteProfileActive()) return;
    // Before the re-entry guard: a requested start retires the earlier stop.
    clearServerStopIntent();
    if (startingRef.current) {
      return;
    }
    startingRef.current = true;
    const remoteActivation = remoteActivationRef.current;
    const localStartIsCurrent = () =>
      !isRemoteProfileActive() &&
      getApiTarget().kind === "local" &&
      remoteActivationRef.current === remoteActivation;
    const discardLocalStart = () => {
      startingRef.current = false;
      // A start superseded by a remote round trip must be retried once local owns the target,
      // or switchToLocal would wait forever behind the abandoned start.
      if (!isRemoteProfileActive() && getApiTarget().kind === "local") {
        void checkInstallAndStart();
      }
    };
    setStartupMessage(INITIAL_STARTUP_MESSAGE);
    portRef.current = null;
    startTimedOutRef.current = false;

    try {
      const { invoke } = await import("@tauri-apps/api/core");
      // backend/run.py keeps the 8888-8908 fallback via server-port/TAURI_PORT.
      await invoke("start_managed_server", { port: 8888 });
      // A start already in flight must not publish over a newer remote target.
      if (!localStartIsCurrent()) {
        discardLocalStart();
        return;
      }

      // Rust emits server-port only after validating the process; no second health poll needed.
      const startupResult = await waitForManagedServerPort(
        () => portRef.current,
        () => startingRef.current,
        portWakeRef.current.wait,
      );

      if (!localStartIsCurrent()) {
        discardLocalStart();
        return;
      }

      if (startupResult.status === "ready") {
        setApiBase(startupResult.port);
        setRunningStatus();
        startingRef.current = false;
        return;
      }

      if (startupResult.status === "aborted") {
        return;
      }

    } catch (e) {
      if (!localStartIsCurrent()) {
        discardLocalStart();
        return;
      }
      const msg = String(e);
      if (msg.includes("already running")) {
        startingRef.current = false;
        setBackendError(
          "Managed server is already running but did not report a port. Restart Unsloth and try again.",
        );
        return;
      }
      setBackendError(msg);
    }
    startingRef.current = false;
  }

  // `forceInstaller` skips `studio update`, which would keep a CPU-only PyTorch; only manual repair
  // sets it.
  async function startRepair(options?: { forceInstaller?: boolean; preflightReason?: string | null }) {
    if (isRemoteProfileActive()) return;
    if (repairInFlightRef.current) return;
    repairInFlightRef.current = true;
    let ownsRepair = true;
    const releaseRepair = () => {
      if (!ownsRepair) return;
      ownsRepair = false;
      repairInFlightRef.current = false;
    };
    try {
      await runRepair(options, releaseRepair);
    } finally {
      releaseRepair();
    }
  }

  async function runRepair(
    options?: { forceInstaller?: boolean; preflightReason?: string | null },
    releaseRepair: () => void = () => {},
  ) {
    const forceInstaller = options?.forceInstaller ?? false;
    // Survives the elevation round trip.
    forcedRepairRef.current = forceInstaller;
    repairReasonRef.current = options?.preflightReason ?? null;
    elevationResumeRef.current = null;
    setCurrentStepIndex(-1);
    setProgressDetail(null);
    seenStepsRef.current.clear();
    startingRef.current = false;
    portRef.current = null;
    setExternalServerPort(null);
    stopExternalServerPoll();
    setLogs([]);
    clearBackendError();
    setBackendStatus("repairing");

    const { invoke } = await import("@tauri-apps/api/core");
    try {
      await invoke("start_managed_repair", { forceInstaller });
      recordRuntimeRepair(repairReasonRef.current);
      // The old backend's export verdict would otherwise outlive the repair: the shell remounts
      // from the module cache, so Export stays disabled after Repair added PyTorch.
      invalidateHardwareInfo();
      // The repair ends here; what follows is an ordinary start, and holding the flag across it
      // swallows the Retry that server-start-timeout offers.
      releaseRepair();
    } catch (e) {
      const msg = String(e);
      if (msg.includes("NEEDS_ELEVATION")) return;
      setBackendError(
        isLlamaRuntimeReason(repairReasonRef.current) ? runtimeRepairFailureMessage(msg) : msg,
        "repair-error",
      );
      return;
    }
    setBackendStatus("starting");
    elevationResumeRef.current = null;
    await startManagedServer();
  }

  async function startServer() {
    if (isRemoteProfileActive()) return;
    setBackendStatus("starting");
    await startManagedServer();
  }

  // Stop the attached server, start ours, and leave a one-shot intent for the remounted update layer.
  async function stopAttachedServerAndUpdate() {
    const port = externalServerPort;
    // Claimed before the first await, so a second click cannot run beside this one.
    if (takeoverRef.current || stoppingRef.current || port === null) {
      return;
    }
    takeoverRef.current = true;
    try {
      if (!(await attachedUpdateAllowed(port))) {
        return;
      }
      updateAfterTakeoverRef.current = true;
      try {
        await stopServer();
      } catch (e) {
        updateAfterTakeoverRef.current = false;
        toast.error("Could not stop the server", { description: String(e) });
        return;
      }
      // Only our own stop counts: stopServer returns at once if another (the tray's) is in flight.
      const stopped = statusRef.current === "stopped";
      if (stopped) {
        await startServer();
      }
      updateAfterTakeoverRef.current = stopped && statusRef.current === "running";
    } finally {
      takeoverRef.current = false;
    }
  }

  // The blocker re-checks the port's identity last: the stop sends it the desktop secret.
  async function attachedUpdateAllowed(port: number) {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      if (!(await invoke<boolean>("confirm_backend_update"))) {
        return false;
      }
      const blocker = await invoke<string | null>("attached_update_blocker", { port });
      if (!blocker) {
        return true;
      }
      toast.error("Could not update", { description: blocker });
    } catch (e) {
      toast.error("Could not update", { description: String(e) });
    }
    return false;
  }

  function takeUpdateIntent() {
    const pending = updateAfterTakeoverRef.current;
    updateAfterTakeoverRef.current = false;
    return pending;
  }

  // statusRef stays "running" until the invoke resolves, so a second tray Stop would double-shutdown.
  async function stopServer() {
    if (isRemoteProfileActive()) return;
    if (stoppingRef.current) return;
    stoppingRef.current = true;
    try {
      await runStopServer();
    } finally {
      stoppingRef.current = false;
    }
  }

  async function runStopServer() {
    const { invoke } = await import("@tauri-apps/api/core");
    // Record intent before the await (reaping can block ~15s); roll back if the stop fails.
    markServerStopIntent();
    try {
      await invoke("stop_server", { port: portRef.current });
    } catch (e) {
      clearServerStopIntent();
      throw e;
    }
    startingRef.current = false;
    setExternalServerPort(null);
    stopExternalServerPoll();
    setBackendStatus("stopped");
  }

  // Strict check: onClick passes a click event here.
  async function startInstall(options?: { skipLongPaths?: boolean; chatOnly?: boolean }) {
    const skipLongPaths = options?.skipLongPaths === true;
    // Kept for the Linux elevation resume, which restarts the install without options.
    if (options) {
      chatOnlyRef.current = options.chatOnly === true;
    }
    const chatOnly = chatOnlyRef.current;
    elevationResumeRef.current = null;
    setCurrentStepIndex(-1);
    setProgressDetail(null);
    seenStepsRef.current.clear();
    setBackendStatus("installing");
    setLogs([]);
    clearBackendError();
    const { invoke } = await import("@tauri-apps/api/core");
    try {
      await invoke("start_install", { skipLongPaths, chatOnly });
      // Install done: start the managed backend we just installed. Don't run the general preflight
      // here, it can attach to an unrelated running CLI/backend before launching ours. The
      // install-complete listener does NOT call startServer() to avoid a double-start race.
      setBackendStatus("starting");
      elevationResumeRef.current = null;
      await startServer();
    } catch (e) {
      const msg = String(e);
      // Rust also emits install-needs-elevation; do not race it with install-error.
      if (msg.includes("NEEDS_ELEVATION")) return;
      // install-failed is emitted before the command returns and already set this error
      // with its disk-full flag; setting it again here would clear that flag.
      if (statusRef.current === "install-error") return;
      setBackendError(msg, "install-error");
    }
  }

  const retry = useCallback(() => {
    // Retry on a FORCED repair re-runs it: the transactional installer restores the old environment, so
    // a preflight would restart the same CPU-only backend.
    const resumeForcedRepair =
      statusRef.current === "repair-error" && forcedRepairRef.current;
    forcedRepairRef.current = false;
    clearAuthFailure();
    clearServerStopIntent();
    setError(null);
    setLogs([]);
    startingRef.current = false;
    portRef.current = null;
    startTimedOutRef.current = false;
    setCurrentStepIndex(-1);
    setProgressDetail(null);
    setElevationPackages([]);
    elevationResumeRef.current = null;
    setExternalServerPort(null);
    stopExternalServerPoll();
    stopRemoteHubHealthPoll();
    stopManagedEnvironmentWait();
    seenStepsRef.current.clear();
    if (resumeForcedRepair) {
      void startRepair({ forceInstaller: true });
      return;
    }
    allowHeldRuntimeRepairRef.current = true;
    checkInstallAndStart();
  }, []);

  const retryInstall = useCallback(async () => {
    if (isRemoteProfileActive()) return;
    const resume = elevationResumeRef.current;
    if (resume) {
      try {
        const { invoke } = await import("@tauri-apps/api/core");
        await invoke("cancel_pending_elevation");
      } catch (error) {
        console.warn("Failed to record elevation cancellation", error);
      }
    }
    elevationResumeRef.current = null;
    clearBackendError();
    setLogs([]);
    setElevationPackages([]);
    if (resume === "repair") {
      setBackendError("Repair canceled before system packages were installed.", "repair-error");
      return;
    }
    setBackendStatus("not-installed");
  }, []);

  const approveElevation = useCallback(async () => {
    if (isRemoteProfileActive()) return;
    const resume = elevationResumeRef.current ?? "install";
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      await invoke("install_system_packages", { packages: elevationPackages });
      setCurrentStepIndex(-1);
      setProgressDetail(null);
      elevationResumeRef.current = null;
      if (resume === "repair") {
        await startRepair({
          forceInstaller: forcedRepairRef.current,
          preflightReason: repairReasonRef.current,
        });
      } else {
        await startInstall();
      }
    } catch (e) {
      setBackendError(String(e), resume === "repair" ? "repair-error" : "install-error");
    }
  }, [elevationPackages]);

  /**
   * Mark an in-app relaunch and restart the native process, at most once per mount.
   * Concurrent callers (the StrictMode twin of the hydration effect) await the same
   * attempt: on success the process is restarting, on failure the error reaches every
   * waiter so each can surface recovery instead of reconnecting against a stale CSP.
   */
  async function relaunchAfterMarking(): Promise<void> {
    let attempt = relaunchAttemptRef.current;
    if (attempt === null) {
      attempt = (async () => {
        try {
          const { invoke } = await import("@tauri-apps/api/core");
          await invoke("mark_in_app_relaunch");
          const { relaunch } = await import("@tauri-apps/plugin-process");
          await relaunch();
        } catch (cause) {
          // The marker must not survive a relaunch that never happened: the next start
          // would otherwise consume it as an unrelated relaunch.
          try {
            const { invoke } = await import("@tauri-apps/api/core");
            await invoke("clear_in_app_relaunch");
          } catch {
            // Best effort; never mask the relaunch failure.
          }
          throw cause;
        }
      })();
      relaunchAttemptRef.current = attempt;
    }
    return attempt;
  }

  async function retryActiveProfile() {
    const active = startupProfileRef.current;
    if (active?.kind === "remote") {
      setProfileHydrationError(null);
      setError(null);
      try {
        if (isTauri) {
          const stored = loadConnectionProfiles();
          if (stored.profiles.length > 0) {
            const sync = await synchronizeVerifiedProfiles(stored.profiles);
            if (sync.reloadRequired) {
              // An explicit retry is a new attempt, not the StrictMode twin of the
              // hydration relaunch, so it may try again after a failure.
              relaunchAttemptRef.current = null;
              await relaunchAfterMarking();
              return;
            }
          }
        }
      } catch (cause) {
        // A still-failing mirror must surface as recovery, not reconnect against a stale CSP.
        // Keep the hydration error set: the startup effect would otherwise reconnect
        // once this retry clears it, against the mirror that just failed.
        if (startupProfileRef.current?.kind === "remote") {
          setProfileHydrationError(String(cause));
          setBackendError(String(cause));
        }
        return;
      }
      // Re-activating the profile lets the startup effect own exactly one reconnect.
      activateStartupProfile({ kind: "remote", profile: active.profile });
      return;
    }
    retry();
  }

  async function startInstallActiveProfile(options?: {
    skipLongPaths?: boolean;
    chatOnly?: boolean;
  }) {
    if (isRemoteProfileActive()) return;
    await startInstall(options);
  }

  const copyDiagnostics = useCallback((): Promise<CopySupportDiagnosticsResult> => {
    const currentStatus = statusRef.current;
    const flow =
      currentStatus === "repairing" ||
      currentStatus === "repair-error" ||
      (currentStatus === "needs-elevation" && elevationResumeRef.current === "repair")
        ? "repair"
        : currentStatus === "installing" ||
            currentStatus === "install-error" ||
            currentStatus === "not-installed" ||
            currentStatus === "needs-elevation"
          ? "install"
          : "backend";

    return copySupportDiagnostics({
      status: currentStatus,
      error,
      currentStepIndex,
      progressDetail,
      elevationPackages,
      lastUiLogLines: logs,
      flow,
    });
  }, [currentStepIndex, elevationPackages, error, logs, progressDetail]);

  // Hydration includes the native public-origin mirror. A new origin takes effect only in the
  // relaunched native process; setting a JS environment lookalike cannot change this webview's CSP.
  useEffect(() => {
    let disposed = false;

    async function hydrate() {
      const stored = loadConnectionProfiles();
      const selected = stored.profiles.find(
        (profile) => profile.id === stored.selectedProfileId,
      );
      const profile: StartupProfile = selected
        ? { kind: "remote", profile: selected }
        : { kind: "local" };
      try {
        // Verify every stored hub natively (native HTTP is not bound by this webview's CSP),
        // then mirror only the origins that answered; every verified hub stays selectable.
        if (isTauri && stored.profiles.length > 0) {
          const sync = await synchronizeVerifiedProfiles(stored.profiles);
          if (sync.reloadRequired) {
            // The StrictMode twin of this effect awaits the same attempt; on failure
            // its error surfaces recovery below instead of a second relaunch.
            await relaunchAfterMarking();
            return;
          }
        } else if (isTauri) {
          // No profiles remain: clear any origin a failed removal sync left
          // in the mirror, so a removed hub's origin cannot outlive it.
          await clearRemoteProfileMirror();
        }
      } catch (cause) {
        // Local startup retains its existing behavior. Remote startup fails closed with recovery.
        if (profile.kind === "remote") {
          setProfileHydrationError(String(cause));
        }
      }
      if (disposed) return;
      activateStartupProfile(profile);
    }

    void hydrate();
    return () => {
      disposed = true;
      remoteGenerationRef.current += 1;
      stopRemoteHubHealthPoll();
    };
  }, []);

  // After the Tauri listeners are registered and the persisted profile choice has hydrated.
  useEffect(() => {
    if (!tauriEventsReady || !startupProfile) return;

    if (startupProfile.kind === "remote") {
      mountedRef.current = false;
      if (profileHydrationError) {
        setBackendError(profileHydrationError);
        return;
      }
      void connectRemoteAtStartup(startupProfile.profile);
      return;
    }

    if (mountedRef.current) return;
    mountedRef.current = true;
    if (!isTauri) {
      setRunningStatus();
      return;
    }
    checkInstallAndStart();
  }, [tauriEventsReady, startupProfile, profileHydrationError]);

  // The selection listener is registered in every client, not only in Tauri: in the
  // browser client it is the only live-target switch there is, and without it a
  // verified hub selection changed the saved label but not the target until a reload.
  useEffect(() => {
    // Settings already verified the hub and synchronized its public origin. This moves
    // the live target only after account-scoped browser state is retired for the new
    // profile.
    function onConnectionProfileSelected(event: Event) {
      const detail = (event as CustomEvent<{ profileId?: unknown }>).detail;
      const profileId =
        typeof detail?.profileId === "string" ? detail.profileId : null;
      // Fence any in-flight hub connection or local publication before awaiting the
      // reset.
      ++remoteGenerationRef.current;
      stopExternalServerPoll();
      stopRemoteHubHealthPoll();
      stopManagedEnvironmentWait();
      if (profileId === null) {
        void switchToLocal();
        return;
      }
      const stored = loadConnectionProfiles();
      const profile = stored.profiles.find(
        (candidate) => candidate.id === profileId,
      );
      if (!profile) return;
      void activateRemoteProfile(profile);
    }
    window.addEventListener(
      CONNECTION_PROFILE_SELECTED_EVENT,
      onConnectionProfileSelected,
    );
    return () => {
      if (typeof window !== "undefined") {
        window.removeEventListener(
          CONNECTION_PROFILE_SELECTED_EVENT,
          onConnectionProfileSelected,
        );
      }
    };
  }, []);

  useEffect(() => {
    if (!isTauri) return;
    const cleanup: (() => void)[] = [];
    let disposed = false;

    import("@tauri-apps/api/event").then(({ listen }) => {
      const registrations: Promise<void>[] = [];
      function register<T>(
        event: string,
        handler: Parameters<typeof listen<T>>[1],
      ) {
        registrations.push(
          listen<T>(event, handler).then((unlisten) => {
            if (disposed) {
              unlisten();
            } else {
              cleanup.push(unlisten);
            }
          }),
        );
      }

      register<string>("install-progress", (e) => {
        setLogs((prev) => [...prev.slice(-499), e.payload]);
      });

      // Informational only; start_install's success path starts the server, to avoid races.
      register<void>("install-complete", () => {
        setCurrentStepIndex(999);
      });

      register<string>("install-step", (e) => {
        const stepName = e.payload;
        if (seenStepsRef.current.has(stepName)) return;
        seenStepsRef.current.add(stepName);
        setCurrentStepIndex((prev) => prev + 1);
        setProgressDetail(null);
      });

      register<string[]>("install-needs-elevation", (e) => {
        if (isRemoteProfileActive()) return;
        elevationResumeRef.current = "install";
        setElevationPackages(e.payload);
        setBackendStatus("needs-elevation");
      });

      register<string>("install-progress-detail", (e) => {
        setProgressDetail(e.payload);
      });

      register<{ message: string; diskFull: boolean }>("install-failed", (e) => {
        // A local install outliving a remote switch must not replace the hub status.
        if (isRemoteProfileActive()) return;
        setBackendError(e.payload.message, "install-error", e.payload.diskFull);
      });

      register<string>("repair-progress", (e) => {
        setLogs((prev) => [...prev.slice(-499), e.payload]);
      });

      register<string[]>("repair-needs-elevation", (e) => {
        if (isRemoteProfileActive()) return;
        elevationResumeRef.current = "repair";
        setElevationPackages(e.payload);
        setBackendStatus("needs-elevation");
      });

      register<void>("repair-complete", () => {
        if (statusRef.current !== "repairing") return;
        setProgressDetail("Repair complete");
      });

      register<string>("repair-failed", (e) => {
        if (isRemoteProfileActive()) return;
        if (statusRef.current !== "repairing") return;
        setBackendError(
          isLlamaRuntimeReason(repairReasonRef.current)
            ? runtimeRepairFailureMessage(e.payload)
            : e.payload,
          "repair-error",
        );
      });

      register<number>("server-port", (e) => {
        // Record and wake waiters even for a remote target: a start that was already running
        // must settle instead of stranding `startingRef` across a switch back to local.
        portRef.current = e.payload;
        // A validated port means startup finished, so later crashes get the generic message.
        startTimedOutRef.current = false;
        portWakeRef.current.notify();
        if (isRemoteProfileActive()) return;
        setApiBase(e.payload);
      });

      register<void>("server-crashed", () => {
        startingRef.current = false;
        if (isRemoteProfileActive()) return;
        // The timeout message with the backend's output is more actionable than this one.
        if (startTimedOutRef.current) return;
        setBackendError("Server stopped unexpectedly");
      });

      // A hung backend never closes stdout, so server-crashed never fires; payload carries its tail.
      register<string>("server-start-timeout", (e) => {
        // Release the start before the remote guard; otherwise a discarded start stays "starting".
        startingRef.current = false;
        if (isRemoteProfileActive()) return;
        startTimedOutRef.current = true;
        setBackendError(e.payload || "The Unsloth backend did not start in time");
      });

      register<string>("server-log", (e) => {
        setLogs((prev) => [...prev.slice(-499), e.payload]);
        setStartupMessage((current) => startupMessageFromLog(current, e.payload));
      });

      // Reaping blocks Rust's quit thread up to ~15s; cover it or it looks frozen.
      register<void>(APP_CLOSING_EVENT, () => {
        markAppClosing();
      });

      register<void>(APP_CLOSING_CANCELLED_EVENT, () => {
        clearAppClosing();
      });

      register<void>("tray-toggle-server", () => {
        if (isRemoteProfileActive()) {
          // A healthy remote session must keep its mounted tree; only a visible failure retries.
          if (statusRef.current === "error") retryActiveProfile();
          return;
        }
        if (statusRef.current === "running") {
          stopServer().catch((e) => {
            toast.error("Could not stop the server", { description: String(e) });
          });
        } else if (
          statusRef.current === "stopped" ||
          statusRef.current === "error"
        ) {
          retry();
        }
      });

      Promise.all(registrations)
        .then(() => {
          if (!disposed) setTauriEventsReady(true);
        })
        .catch((error) => {
          if (!disposed) setBackendError(String(error));
        });
    }).catch((error) => {
      if (!disposed) setBackendError(String(error));
    });

    const onAuthFailed = (event: Event) => {
      const detail =
        event instanceof CustomEvent && typeof event.detail === "string"
          ? event.detail
          : "Desktop authentication failed. Update or repair the managed Unsloth install, then restart Unsloth.";
      setAuthFailure(detail);
    };
    window.addEventListener("tauri-auth-failed", onAuthFailed);
    const authFailure = getTauriAuthFailure();
    if (authFailure) {
      queueMicrotask(() => {
        if (!disposed) setAuthFailure(authFailure);
      });
    }
    cleanup.push(() => {
      if (typeof window !== "undefined") {
        window.removeEventListener("tauri-auth-failed", onAuthFailed);
      }
    });

    return () => {
      disposed = true;
      cleanup.forEach((fn) => fn());
      stopExternalServerPoll();
      stopRemoteHubHealthPoll();
      stopManagedEnvironmentWait();
    };
  }, []);

  const remoteRecovery =
    startupProfile?.kind === "remote" && status === "error"
      ? {
          retry: retryActiveProfile,
          signIn: () => signInRemote(startupProfile.profile),
          useLocal: switchToLocal,
          profileName: startupProfile.profile.name,
          hubUrl: startupProfile.profile.hubUrl,
        }
      : null;

  return {
    status, logs, error, installDiskFull, isExternalServer, closing,
    externalServerPort,
    currentStepIndex, progressDetail, startupMessage, elevationPackages,
    startServer, stopServer, startInstall: startInstallActiveProfile,
    stopAttachedServerAndUpdate, takeUpdateIntent,
    retry: retryActiveProfile, retryInstall, approveElevation, copyDiagnostics,
    // Same function as startup, so manual repair shows the same screen and restarts the backend.
    startRepair,
    remoteRecovery,
  };
}
