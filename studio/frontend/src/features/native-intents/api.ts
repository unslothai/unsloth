import { getApiPort, isTauri } from "@/lib/api-base";
import type {
  NativeIntent,
  NativePathLeaseResponse,
  NativePathOperation,
} from "./types";

async function invokeNative<T>(
  command: string,
  args?: Record<string, unknown>,
): Promise<T> {
  if (!isTauri) {
    throw new Error(
      "Native desktop features are only available in the Tauri app.",
    );
  }
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(command, args);
}

export interface NativeDocumentFolderSelection {
  /** Opaque directory lease, not a path. */
  token: string;
  displayName: string;
  expiresAtMs?: number;
}

export async function pickNativeDocumentFolder(): Promise<NativeDocumentFolderSelection | null> {
  if (!isTauri) {
    throw new Error(
      "Persistent local folder sync is only available in the desktop app.",
    );
  }
  return invokeNative<NativeDocumentFolderSelection | null>(
    "pick_native_document_folder",
    { port: getApiPort() },
  );
}

export async function pickHuggingFaceCacheDir(): Promise<string | null> {
  if (!isTauri) return null;
  return invokeNative<string | null>("pick_hugging_face_cache_dir");
}

/** `undefined`: use the in-app browser. */
export async function pickNativeModelFolder(
  isOwner: boolean,
): Promise<string | null | undefined> {
  if (!isTauri || !isOwner) return undefined;
  try {
    return await invokeNative<string | null>("pick_native_model_folder");
  } catch {
    return undefined;
  }
}

export async function pickNativeWorkingFolder(): Promise<string | null> {
  return invokeNative<string | null>("pick_native_working_folder");
}

export interface NativeDatasetPick {
  name: string;
  /** Null for a PDF or text file, which has to be made into a dataset first. */
  intent: NativeIntent | null;
}

export async function pickNativeDataset(
  folder: boolean,
): Promise<NativeDatasetPick | null> {
  return invokeNative<NativeDatasetPick | null>("pick_native_dataset", {
    folder,
  });
}

export async function registerNativeModelPath(
  path: string,
): Promise<NativeIntent> {
  return invokeNative<NativeIntent>("register_native_model_path", { path });
}

export async function registerNativeAttachmentPath(
  path: string,
): Promise<NativeIntent> {
  return invokeNative<NativeIntent>("register_native_attachment_path", {
    path,
  });
}

export async function registerNativeDatasetPath(
  path: string,
): Promise<NativeIntent> {
  return invokeNative<NativeIntent>("register_native_dataset_path", { path });
}

export async function readNativeAttachmentFile(
  token: string,
): Promise<{ name: string; mimeType: string; base64: string }> {
  return invokeNative<{ name: string; mimeType: string; base64: string }>(
    "read_native_attachment_file",
    { token },
  );
}

export async function consumeNativePathToken(
  token: string,
  operation: NativePathOperation,
): Promise<NativePathLeaseResponse> {
  return invokeNative<NativePathLeaseResponse>("consume_native_path_token", {
    token,
    operation,
    port: getApiPort(),
  });
}

export async function revealPathToken(token: string): Promise<void> {
  return invokeNative<void>("reveal_path_token", { token });
}

// Tauri validates that the path is a real directory.
export async function openModelsDir(path: string): Promise<void> {
  return invokeNative<void>("open_models_dir", { path });
}
