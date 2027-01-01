// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { apiUrl, getApiPort, isTauri } from "@/lib/api-base";
import { DEFAULT_HF_ENDPOINT, setHfEndpoints, setHubPageLinks } from "@/lib/hf-endpoint";
import {
  isDetectionDeferred,
  isProvisionalVerdict,
  resolveVerdict,
  trainsOnCpu,
} from "@/config/hardware-verdict";
import { create } from "zustand";

const MODELSCOPE_HUB_PATH = "/api/hub/modelscope";

function backendUrl(path: string): string {
  return new URL(apiUrl(path), window.location.href).href;
}

export const env = {
  MODE: import.meta.env.MODE,
  DEV: import.meta.env.DEV,
  PROD: import.meta.env.PROD,
  BASE_URL: import.meta.env.BASE_URL,
} as const;

export type DeviceType = "mac" | "windows" | "linux" | string;

export type FileManager = "finder" | "explorer" | "files" | null;

interface PlatformState {
  deviceType: DeviceType;
  // Unified memory: over-committing crashes; false on Intel Macs.
  appleSilicon: boolean;
  fileManager: FileManager | undefined;
  chatOnly: boolean;
  chatOnlyReason: string | null;
  chatOnlyDetail: string | null;
  chatOnlyHint: string | null;
  videoCpuOptIn: boolean;
  cpuTraining: boolean;
  mlxInference: boolean | null;
  cloudflareUrl: string | null;
  serverUrl: string | null;
  secure: boolean;
  toolCallsPaused: boolean;
  wavDictation: boolean;
  lanUrls: string[];
  fetched: boolean;
  verdictStale: boolean;
  detectionDeferred: boolean;
  /** Installed without PyTorch; null until a server says so, and on older ones. */
  lightInstall: boolean | null;
  deviceTypeReported: boolean;
  isChatOnly: () => boolean;
  isTrainUnavailable: () => boolean;
  isCpuTrainingHost: () => boolean;
  capabilitiesUnknown: () => boolean;
}

function detectLocalPlatform(): DeviceType {
  if (typeof navigator === "undefined") return "linux";
  const platform = navigator.platform.toLowerCase();
  const ua = navigator.userAgent.toLowerCase();
  if (platform.includes("mac") || ua.includes("mac")) return "mac";
  if (platform.includes("win") || ua.includes("win")) return "windows";
  return "linux";
}

const localDeviceType = detectLocalPlatform();

export const usePlatformStore = create<PlatformState>()((_, get) => ({
  deviceType: localDeviceType,
  appleSilicon: false,
  fileManager: undefined,
  chatOnly: localDeviceType === "mac",
  chatOnlyReason: null,
  chatOnlyDetail: null,
  chatOnlyHint: null,
  videoCpuOptIn: false,
  cpuTraining: false,
  mlxInference: null,
  cloudflareUrl: null,
  serverUrl: null,
  secure: false,
  toolCallsPaused: false,
  wavDictation: false,
  lanUrls: [],
  fetched: false,
  verdictStale: false,
  detectionDeferred: false,
  lightInstall: null,
  deviceTypeReported: false,
  isChatOnly: () => get().chatOnly,
  isTrainUnavailable: () => get().chatOnly && !get().isCpuTrainingHost(),
  isCpuTrainingHost: () => {
    const state = get();
    return state.chatOnly && trainsOnCpu(state.chatOnlyReason, state.cpuTraining);
  },
  capabilitiesUnknown: () => {
    const state = get();
    return !state.fetched || state.verdictStale || state.detectionDeferred;
  },
}));

// A late unauthed reply must not replace an authoritative platform.
function shouldKeepAuthoritativePlatform(force?: boolean): boolean {
  return !force && usePlatformStore.getState().fetched;
}

const HARDWARE_DETECT_WAIT_MS = 5000;
const HARDWARE_DETECT_POLL_MS = 200;
const TORCH_CONFIRM_POLL_MS = 1000;
// Set by a confirming read, cleared by the one that has PyTorch's own answer.
let torchUnconfirmed = false;
let torchConfirmPending = false;
let lastReadSent = 0;
let lastVerdictWritten = 0;
let hardwareWaitSpent = false;

export function forgetMeasuredVerdict(): void {
  hardwareWaitSpent = false;
  torchUnconfirmed = false;
  backendGeneration += 1;
  // A stale deferred flag would mask a failed read's staleness.
  usePlatformStore.setState({ verdictStale: true, detectionDeferred: false });
}

function localPlatformFallback(force?: boolean): DeviceType {
  if (shouldKeepAuthoritativePlatform(force)) {
    return usePlatformStore.getState().deviceType;
  }
  const deviceType = detectLocalPlatform();
  const chatOnly = deviceType === "mac";
  usePlatformStore.setState({ deviceType, chatOnly, fetched: false, deviceTypeReported: false });
  return deviceType;
}

let backendGeneration = 0;
let requestedHardwareGeneration: number | null = null;

/** Whether the running server took a request to check the hardware. A failed or outdated read leaves this false. */
export const hardwareCheckStarted = (): boolean => requestedHardwareGeneration === backendGeneration;

let systemVerdictRead: { generation: number; promise: Promise<DeviceType> } | null = null;

export function refreshDeviceTypeAfterSystemInfo(
  { detectHardware = false }: { detectHardware?: boolean } = {},
): void {
  if (!usePlatformStore.getState().capabilitiesUnknown()) return;
  if (systemVerdictRead?.generation === backendGeneration) return;
  const entry = {
    generation: backendGeneration,
    promise: fetchDeviceType({ force: true, detectHardware }),
  };
  systemVerdictRead = entry;
  const release = () => {
    if (systemVerdictRead === entry) systemVerdictRead = null;
  };
  void entry.promise.then(release, release);
}

let sharedHealthRead: {
  token: string | null;
  url: string;
  generation: number;
  promise: Promise<DeviceType>;
} | null = null;

function readAuthToken(): string | null {
  // device_type is authed-only; importing features/auth would cycle.
  return typeof window === "undefined"
    ? null
    : localStorage.getItem("unsloth_auth_token");
}

export async function fetchDeviceType(options?: HealthReadOptions): Promise<DeviceType> {
  const { fetched } = usePlatformStore.getState();
  if (fetched && !options?.force && !options?.detectHardware)
    return usePlatformStore.getState().deviceType;
  if (isTauri && getApiPort() === null) {
    return localPlatformFallback(options?.force);
  }
  if (options?.detectHardware) return readHealth({ ...options, force: true });
  if (options?.force) return readHealth(options);

  let token: string | null;
  try {
    token = readAuthToken();
  } catch {
    return readHealth(options);
  }
  const url = apiUrl("/api/health");
  const shared = sharedHealthRead;
  if (
    shared !== null &&
    shared.token === token &&
    shared.url === url &&
    shared.generation === backendGeneration
  ) {
    return shared.promise;
  }
  const entry = {
    token,
    url,
    generation: backendGeneration,
    promise: readHealth(options, token),
  };
  sharedHealthRead = entry;
  const release = () => {
    if (sharedHealthRead === entry) sharedHealthRead = null;
  };
  entry.promise.then(release, release);
  return entry.promise;
}

export async function refreshToolCallsPaused(): Promise<void> {
  if (isTauri && getApiPort() === null) return;
  try {
    const token = readAuthToken();
    if (!token) return;
    const res = await fetch(apiUrl("/api/health"), {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!res.ok) return;
    const data = (await res.json()) as { version?: string; tool_calls_paused?: boolean };
    if (data.version === undefined) return;
    usePlatformStore.setState({ toolCallsPaused: data.tool_calls_paused === true });
  } catch {
    return;
  }
}

// The import still running can turn the verdict around, e.g. when Windows blocks PyTorch.
function confirmTorchLater(): void {
  if (!torchUnconfirmed || torchConfirmPending) return;
  torchConfirmPending = true;
  setTimeout(() => {
    const read = torchUnconfirmed
      ? fetchDeviceType({ detectHardware: true, confirmTorch: true })
      : Promise.resolve();
    const next = () => {
      torchConfirmPending = false;
      confirmTorchLater();
    };
    void read.then(next, next);
  }, TORCH_CONFIRM_POLL_MS);
}

type HealthReadOptions = {
  force?: boolean;
  detectHardware?: boolean;
  confirmTorch?: boolean;
  loadTorch?: boolean;
};

async function readHealth(
  options: HealthReadOptions | undefined,
  knownToken?: string | null,
): Promise<DeviceType> {
  try {
    return await readHealthOnce(options, knownToken);
  } finally {
    confirmTorchLater();
  }
}

async function readHealthOnce(
  options: HealthReadOptions | undefined,
  knownToken?: string | null,
): Promise<DeviceType> {
  const generation = backendGeneration;
  try {
    const token = knownToken === undefined ? readAuthToken() : knownToken;
    const headers = token ? { Authorization: `Bearer ${token}` } : undefined;
    // Wait once, only when authed, else beforeLoad stalls /login.
    const spendWait = Boolean(token) && !hardwareWaitSpent;
    const deadline = spendWait ? Date.now() + HARDWARE_DETECT_WAIT_MS : 0;
    let tokenRejected = false;
    let detectionDeferred = false;
    // Only an authed, explicit visit may probe cold hardware.
    const healthUrl = apiUrl(
      options?.detectHardware && token
        ? `/api/health?detect_hardware=true${options.confirmTorch ? "&confirm_torch=true" : ""}${options.loadTorch ? "&load_torch=true" : ""}`
        : "/api/health",
    );
    let sent = ++lastReadSent;
    let res = await fetch(healthUrl, { headers });
    while (res.ok && Date.now() < deadline) {
      const peek = (await res.clone().json()) as {
        hardware_detecting?: boolean;
        hardware_detection_deferred?: boolean;
        version?: string;
      };
      detectionDeferred = isDetectionDeferred(peek);
      if (!isProvisionalVerdict(peek) || detectionDeferred) break;
      // A rejected token gets no `version`, so stop waiting.
      if (peek.version === undefined) {
        tokenRejected = true;
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, HARDWARE_DETECT_POLL_MS));
      sent = ++lastReadSent;
      res = await fetch(healthUrl, { headers });
    }
    if (generation !== backendGeneration) return usePlatformStore.getState().deviceType;
    if (spendWait && !tokenRejected && !detectionDeferred) hardwareWaitSpent = true;
    if (res.ok) {
      const data = (await res.json()) as {
        device_type?: string;
        version?: string;
        apple_silicon?: boolean;
        file_manager?: FileManager;
        chat_only?: boolean;
        chat_only_reason?: string | null;
        video_cpu_opt_in?: boolean;
        cpu_training?: boolean;
        mlx_inference?: boolean;
        hardware_detecting?: boolean;
        torch_unconfirmed?: boolean;
        cloudflare_url?: string | null;
        server_url?: string | null;
        secure?: boolean;
        tool_calls_paused?: boolean;
        wav_dictation?: boolean;
        light_install?: boolean;
        hf_endpoint?: string;
        hf_datasets_server?: string;
        hub_source?: string;
        hub_proxy?: string | null;
        datasets_server_proxy?: string | null;
        modelscope_pages?: unknown;
      };
      if (generation !== backendGeneration) return usePlatformStore.getState().deviceType;
      const confirming = options?.detectHardware === true && options.confirmTorch === true;
      // Answered after a newer read: its verdict may predate PyTorch's own.
      if (sent < lastVerdictWritten) {
        if (confirming) torchUnconfirmed = true;
        return usePlatformStore.getState().deviceType;
      }
      const settled =
        data.version !== undefined && !isProvisionalVerdict(data) && !isDetectionDeferred(data);
      if (settled) lastVerdictWritten = sent;
      if (confirming) {
        if (data.torch_unconfirmed) torchUnconfirmed = true;
        // Without `version` the token was refused: nothing to ask until the next visit.
        else if (settled || data.version === undefined) torchUnconfirmed = false;
      }
      if (
        data.version !== undefined &&
        !isDetectionDeferred(data) &&
        (options?.detectHardware || !isProvisionalVerdict(data))
      ) {
        requestedHardwareGeneration = generation;
      }
      if (
        !options?.detectHardware &&
        isDetectionDeferred(data) &&
        requestedHardwareGeneration === backendGeneration
      ) {
        return usePlatformStore.getState().deviceType;
      }
      // Precede the platform guard, or a mirror may never route Hub calls.
      const hubProxy = typeof data.hub_proxy === "string" ? data.hub_proxy : null;
      const datasetsProxy =
        typeof data.datasets_server_proxy === "string" ? data.datasets_server_proxy : null;
      setHfEndpoints(
        data.hub_source === "modelscope"
          ? backendUrl(MODELSCOPE_HUB_PATH)
          : hubProxy
            ? backendUrl(hubProxy)
            : data.hf_endpoint,
        datasetsProxy ? backendUrl(datasetsProxy) : data.hf_datasets_server,
        data.hub_source,
        { endpoint: hubProxy !== null, datasetsServer: datasetsProxy !== null },
      );
      setHubPageLinks(
        hubProxy && data.hf_endpoint !== DEFAULT_HF_ENDPOINT ? data.hf_endpoint : null,
        data.modelscope_pages,
      );
      if (shouldKeepAuthoritativePlatform(options?.force)) {
        return usePlatformStore.getState().deviceType;
      }
      const previous = usePlatformStore.getState();
      // A provisional reply omits device_type; don't relabel a remote host.
      const keepPlatform = data.device_type === undefined && previous.fetched;
      const deviceType =
        data.device_type ?? (keepPlatform ? previous.deviceType : detectLocalPlatform());
      const appleSilicon =
        data.apple_silicon ?? (keepPlatform ? previous.appleSilicon : false);
      const fileManager =
        data.device_type !== undefined
          ? data.file_manager
          : keepPlatform
            ? previous.fileManager
            : undefined;
      const { chatOnly, chatOnlyReason, chatOnlyDetail, chatOnlyHint } = resolveVerdict(
        data,
        previous.verdictStale && isDetectionDeferred(data)
          ? { chatOnly: previous.chatOnly, chatOnlyReason: null, chatOnlyDetail: null, chatOnlyHint: null }
          : previous,
      );
      usePlatformStore.setState({
        deviceType,
        appleSilicon,
        fileManager,
        chatOnly,
        chatOnlyReason,
        chatOnlyDetail,
        chatOnlyHint,
        videoCpuOptIn:
          data.video_cpu_opt_in === undefined
            ? previous.videoCpuOptIn
            : data.video_cpu_opt_in === true,
        cpuTraining:
          data.cpu_training === undefined ? previous.cpuTraining : data.cpu_training === true,
        mlxInference:
          isProvisionalVerdict(data) || isDetectionDeferred(data)
            ? previous.mlxInference
            : typeof data.mlx_inference === "boolean"
              ? data.mlx_inference
              : null,
        cloudflareUrl: data.cloudflare_url ?? null,
        serverUrl: data.server_url ?? null,
        secure: data.secure ?? false,
        toolCallsPaused: data.tool_calls_paused === true,
        wavDictation: data.wav_dictation === true,
        // A deferred reply stays unfetched so later reads can settle it.
        fetched: (data.device_type !== undefined && !isDetectionDeferred(data)) || keepPlatform,
        verdictStale: previous.verdictStale && isProvisionalVerdict(data) && !isDetectionDeferred(data),
        detectionDeferred: isDetectionDeferred(data),
        lightInstall: data.light_install ?? (data.version === undefined ? previous.lightInstall : null),
        deviceTypeReported: data.device_type !== undefined || keepPlatform,
      });
      return deviceType;
    }
  } catch {
    if (generation !== backendGeneration) return usePlatformStore.getState().deviceType;
    return localPlatformFallback(options?.force);
  }

  return usePlatformStore.getState().deviceType;
}
