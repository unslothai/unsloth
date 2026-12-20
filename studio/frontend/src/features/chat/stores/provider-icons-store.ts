// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";

export const PROVIDER_ICONS_STORAGE_KEY = "unsloth_provider_custom_icons";
export const PROVIDER_ICON_PX = 64;
export const PROVIDER_ICON_MAX_UPLOAD_BYTES = 5 * 1024 * 1024;

/** "none" = uncropped. */
export type ProviderIconShape = "circle" | "rounded" | "none";
type StoredShape = Exclude<ProviderIconShape, "circle">;

export const CUSTOM_ICON_SHAPE_CLASS: Record<ProviderIconShape, string> = {
  circle: "rounded-full object-cover",
  rounded: "rounded-[22%] object-cover",
  none: "object-contain",
};

/** Connected apps share the store with model connections under their own prefix. */
export function appIconKey(serverId: string): string {
  return `mcp:${serverId}`;
}

interface ProviderIconsState {
  /** Connection id -> PNG data URL. */
  icons: Record<string, string>;
  shapes: Record<string, StoredShape>;
  setIcon: (providerId: string, dataUrl: string | null) => void;
  setShape: (providerId: string, shape: ProviderIconShape) => void;
  forget: (providerId: string) => void;
}

export function isStoredIcon(value: unknown): value is string {
  return (
    typeof value === "string" && value.startsWith("data:image/png;base64,")
  );
}

export const useProviderIconsStore = create<ProviderIconsState>()(
  persist(
    (set) => ({
      icons: {},
      shapes: {},
      setIcon: (providerId, dataUrl) =>
        set((state) => {
          const icons = { ...state.icons };
          if (dataUrl && isStoredIcon(dataUrl)) {
            icons[providerId] = dataUrl;
          } else {
            delete icons[providerId];
          }
          return { icons };
        }),
      setShape: (providerId, shape) =>
        set((state) => {
          const shapes = { ...state.shapes };
          if (shape !== "circle") {
            shapes[providerId] = shape;
          } else {
            delete shapes[providerId];
          }
          return { shapes };
        }),
      forget: (providerId) =>
        set((state) => {
          const icons = { ...state.icons };
          const shapes = { ...state.shapes };
          delete icons[providerId];
          delete shapes[providerId];
          return { icons, shapes };
        }),
    }),
    {
      name: PROVIDER_ICONS_STORAGE_KEY,
      merge: (persisted, current) => {
        const saved = persisted as
          | { icons?: unknown; shapes?: unknown }
          | undefined;
        const icons: Record<string, string> = {};
        if (saved?.icons && typeof saved.icons === "object") {
          for (const [id, value] of Object.entries(saved.icons)) {
            if (isStoredIcon(value)) icons[id] = value;
          }
        }
        const shapes: Record<string, StoredShape> = {};
        if (saved?.shapes && typeof saved.shapes === "object") {
          for (const [id, value] of Object.entries(saved.shapes)) {
            if (value === "rounded" || value === "none") shapes[id] = value;
          }
        }
        return { ...current, icons, shapes };
      },
    },
  ),
);

syncAcrossWindows(useProviderIconsStore);

export function useProviderIconShape(
  providerId: string | null | undefined,
): ProviderIconShape {
  return useProviderIconsStore(
    (s) => (providerId && s.shapes[providerId]) || "circle",
  );
}

export function useProviderIcon(
  providerId: string | null | undefined,
): string | undefined {
  return useProviderIconsStore((s) =>
    providerId ? s.icons[providerId] : undefined,
  );
}

/** Any decodable image, centred in a transparent square PNG. */
export async function providerIconFromFile(file: File): Promise<string> {
  if (!file.type.startsWith("image/")) {
    throw new Error("Choose an image file.");
  }
  if (file.size > PROVIDER_ICON_MAX_UPLOAD_BYTES) {
    throw new Error("Choose an image under 5 MB.");
  }
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const w = image.naturalWidth || PROVIDER_ICON_PX;
    const h = image.naturalHeight || PROVIDER_ICON_PX;
    const scale = PROVIDER_ICON_PX / Math.max(w, h);
    const canvas = document.createElement("canvas");
    canvas.width = PROVIDER_ICON_PX;
    canvas.height = PROVIDER_ICON_PX;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error();
    const dw = w * scale;
    const dh = h * scale;
    ctx.drawImage(
      image,
      (PROVIDER_ICON_PX - dw) / 2,
      (PROVIDER_ICON_PX - dh) / 2,
      dw,
      dh,
    );
    return canvas.toDataURL("image/png");
  } catch {
    throw new Error("That image could not be read.");
  } finally {
    URL.revokeObjectURL(url);
  }
}
