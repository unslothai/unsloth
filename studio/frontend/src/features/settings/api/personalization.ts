// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { ColorThemeId } from "../lib/color-themes";
import type { AppearanceCustomization } from "../stores/appearance-custom-store";

export type PersonalizationProfile = {
  displayName: string;
  nickname: string;
  avatarDataUrl: string | null;
  avatarShape: "circle" | "rounded" | "none";
  showGreetingSloth: boolean;
  greetingStyle: "text" | "image";
  greetingIcon: "sloth" | "custom" | "none";
  greetingIconDataUrl: string | null;
  greetingText: string;
  greetingImageDataUrl: string | null;
};

export type PersonalizationAppearance = {
  theme: "light" | "dark" | "system";
  palette: ColorThemeId;
  restorePalette?: ColorThemeId | null;
  language: string | null;
  customization: AppearanceCustomization;
};

export type Personalization = {
  version: number;
  profile: PersonalizationProfile;
  appearance: PersonalizationAppearance;
  saved: boolean;
  // False for legacy records: the client keeps local values over server-filled defaults.
  customizationSaved: boolean;
  chatWidthSaved?: boolean;
  sentAttachmentsSaved?: boolean;
  paletteSaved: boolean;
  greetingSlothSaved: boolean;
  greetingCustomSaved?: boolean;
};

export async function loadPersonalization(): Promise<Personalization> {
  const res = await authFetch("/api/settings/personalization");
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Failed to load personalization"),
    );
  }
  return (await res.json()) as Personalization;
}

type DeepPartial<T> = T extends readonly unknown[]
  ? T
  : T extends object
    ? { [K in keyof T]?: DeepPartial<T[K]> }
    : T;

export type PersonalizationUpdate = Pick<Personalization, "version"> &
  DeepPartial<Pick<Personalization, "profile" | "appearance">>;

/** The server will never accept this data, so sending it again cannot help. */
export class PersonalizationRejectedError extends Error {}

const REJECTED_STATUSES = [400, 413, 422];
// Browsers refuse a keepalive body over 64 KiB.
const KEEPALIVE_MAX_CHARS = 60_000;

export async function savePersonalization(
  data: PersonalizationUpdate,
  { keepalive = false }: { keepalive?: boolean } = {},
): Promise<void> {
  const body = JSON.stringify(data);
  const res = await authFetch("/api/settings/personalization", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body,
    keepalive: keepalive && body.length <= KEEPALIVE_MAX_CHARS,
  });
  if (!res.ok) {
    const message = await readFastApiError(
      res,
      "Failed to save personalization",
    );
    throw REJECTED_STATUSES.includes(res.status)
      ? new PersonalizationRejectedError(message)
      : new Error(message);
  }
}
