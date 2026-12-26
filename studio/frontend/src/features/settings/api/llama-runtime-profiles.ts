// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import {
  parseRuntimeCatalog,
  parseRuntimeJob,
  parseRuntimeOptions,
  parseRuntimeDeviceInventory,
  type RuntimeDeviceInventory,
  parseRuntimeProfiles,
  isRuntimeId,
} from "./llama-runtime-payload";
import { SettingsRouteAbsentError } from "./settings-route-absent";

export * from "./llama-runtime-payload";
import { RUNTIME_PROFILES_CHANGED } from "./llama-runtime-events";
export { RUNTIME_PROFILES_CHANGED } from "./llama-runtime-events";
export function notifyRuntimeProfilesChanged(): void {
  window.dispatchEvent(new Event(RUNTIME_PROFILES_CHANGED));
}
async function request(
  route: string,
  method = "GET",
  body?: unknown,
): Promise<unknown> {
  const epoch = getAuthSessionEpoch();
  const path = `/api/settings/${route}`;
  const res = await authFetch(path, {
    method,
    ...(body === undefined
      ? {}
      : {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
  if (getAuthSessionEpoch() !== epoch) {
    throw new Error("Runtime settings session changed");
  }
  if (res.status === 404) {
    throw new SettingsRouteAbsentError(path);
  }
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Runtime settings request failed"),
    );
  }
  const payload: unknown = await res.json();
  if (getAuthSessionEpoch() !== epoch) {
    throw new Error("Runtime settings session changed");
  }
  return payload;
}
function pathId(id: string): string {
  if (!isRuntimeId(id) || id === "default") {
    throw new Error("Invalid runtime identifier");
  }
  return encodeURIComponent(id);
}
export async function loadRuntimeOptions() {
  return parseRuntimeOptions(await request("llama-runtime-options"));
}
export async function loadRuntimeProfiles() {
  return parseRuntimeProfiles(await request("llama-runtime-profiles"));
}
export async function loadRuntimeCatalog() {
  return parseRuntimeCatalog(await request("llama-runtime-catalog"));
}
export interface LocalRuntimePreview {
  reference: string;
  path: string;
  relative_executable: string;
  label: string;
  profile_id: string | null;
  expected_revision: number;
}
export async function previewLocalRuntime(
  path: string,
  label: string,
  revision: number,
  profileId?: string,
): Promise<LocalRuntimePreview> {
  const p = (await request("llama-runtime-profiles/preview", "POST", {
    path,
    label,
    expected_revision: revision,
    ...(profileId ? { profile_id: profileId } : {}),
  })) as LocalRuntimePreview;
  if (
    !p ||
    typeof p.reference !== "string" ||
    !p.reference ||
    typeof p.path !== "string" ||
    typeof p.relative_executable !== "string" ||
    typeof p.label !== "string" ||
    p.expected_revision !== revision ||
    (p.profile_id ?? null) !== (profileId ?? null)
  ) {
    throw new Error("Invalid runtime approval preview");
  }
  return p;
}
export async function confirmLocalRuntime(preview: LocalRuntimePreview) {
  await request(
    preview.profile_id
      ? `llama-runtime-profiles/${pathId(preview.profile_id)}/revalidate`
      : "llama-runtime-profiles",
    "POST",
    { reference: preview.reference },
  );
  notifyRuntimeProfilesChanged();
}
export async function renameRuntime(
  id: string,
  label: string,
  revision: number,
) {
  await request(`llama-runtime-profiles/${pathId(id)}`, "PUT", {
    label,
    expected_revision: revision,
  });
  notifyRuntimeProfilesChanged();
}
export async function unregisterRuntime(id: string, revision: number) {
  await request(`llama-runtime-profiles/${pathId(id)}`, "DELETE", {
    expected_revision: revision,
  });
  notifyRuntimeProfilesChanged();
}
export interface ManagedRuntimeCommand {
  action: "add" | "update" | "repair" | "rollback";
  distribution_id: string;
  release_key?: string;
  target_id?: string;
  expected_revision: number;
  expected_generation?: number;
  label?: string;
  retained_id?: string;
}
export interface ManagedRuntimePreview {
  reference: string;
  action: string;
  distribution_id: string;
  release_key: string;
  tag: string;
  source_revision: string;
  publisher: string;
  license: string;
  platform: string;
  architecture: string;
  accelerator: string;
  executable: string;
  download_bytes: number;
  expanded_bytes: number;
  assets: {
    filename: string;
    repository: string;
    size_bytes: number;
    sha256: string;
  }[];
  shared_model_impact: string;
}
export async function previewManagedRuntime(
  command: ManagedRuntimeCommand,
): Promise<ManagedRuntimePreview> {
  const p = (await request(
    "llama-runtime-installs/preview",
    "POST",
    command,
  )) as ManagedRuntimePreview;
  if (
    !p ||
    typeof p.reference !== "string" ||
    !p.reference ||
    p.action !== command.action ||
    p.distribution_id !== command.distribution_id ||
    (command.release_key && p.release_key !== command.release_key) ||
    !Array.isArray(p.assets) ||
    p.assets.some(
      (asset) =>
        typeof asset.filename !== "string" ||
        !/^[a-f0-9]{64}$/.test(asset.sha256),
    )
  ) {
    throw new Error("Invalid managed runtime preview");
  }
  return p;
}
export async function startManagedRuntime(reference: string) {
  return parseRuntimeJob(
    await request("llama-runtime-installs", "POST", { reference }),
  );
}
export async function loadRuntimeJob(id: string) {
  return parseRuntimeJob(await request(`llama-runtime-installs/${pathId(id)}`));
}
export async function approveRuntimeJob(id: string, reference: string) {
  return parseRuntimeJob(
    await request(`llama-runtime-installs/${pathId(id)}/approve`, "POST", {
      reference,
    }),
  );
}
export async function cancelRuntimeJob(id: string) {
  return parseRuntimeJob(
    await request(`llama-runtime-installs/${pathId(id)}/cancel`, "POST"),
  );
}

/** Resolve the current approved build without probing native code or exposing paths. */
export interface RuntimeInfo {
  id: string;
  revision: string;
  availability: "default" | "missing" | "registered";
  build: number | null;
  deviceCount: number | null;
}
export async function loadRuntimeInfo(id: string): Promise<RuntimeInfo> {
  if (!isRuntimeId(id)) { throw new Error("Invalid runtime identifier"); }
  const epoch = getAuthSessionEpoch();
  const response = await authFetch(`/api/inference/llama-runtime-info?${new URLSearchParams({llama_runtime_id:id})}`);
  if (!response.ok) { throw new Error(await readFastApiError(response,"Runtime is unavailable")); }
  const p = await response.json();
  if (getAuthSessionEpoch() !== epoch || !p || p.llama_runtime_id !== id || typeof p.llama_runtime_revision !== "string" || !/^[0-9a-f]{64}$/.test(p.llama_runtime_revision) || !["default","missing","registered"].includes(p.availability) || (id !== "default" && p.availability !== "registered")) {
    throw new Error("Selected runtime changed or is unavailable");
  }
  return {id,revision:p.llama_runtime_revision,availability:p.availability,build:Number.isSafeInteger(p.build)&&p.build>0?p.build:null,deviceCount:Number.isSafeInteger(p.device_count)&&p.device_count>=0&&p.device_count<=256?p.device_count:null};
}

/** Explicit capability check, not a background inventory poll. */
export async function loadRuntimeDevices(id: string): Promise<RuntimeDeviceInventory> {
  if (!isRuntimeId(id) || id === "default") throw new Error("Invalid named runtime");
  const epoch = getAuthSessionEpoch();
  const info = await loadRuntimeInfo(id);
  if (getAuthSessionEpoch() !== epoch || info.availability !== "registered") {
    throw new Error("Selected runtime changed or is unavailable");
  }
  const query = new URLSearchParams({llama_runtime_id: id, expected_llama_runtime_revision: info.revision});
  const response = await authFetch(`/api/inference/llama-runtime-devices?${query}`);
  if (!response.ok) throw new Error(await readFastApiError(response, "Selected runtime device inventory unavailable"));
  const body: unknown = await response.json();
  if (getAuthSessionEpoch() !== epoch) throw new Error("Runtime settings session changed");
  return parseRuntimeDeviceInventory(body, id, info.revision);
}
