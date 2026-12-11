// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ApiProviderLogo } from "@/features/chat/api-provider-logo";
import { cn } from "@/lib/utils";

const LOGO_IDS = new Set([
  "linear",
  "notion",
  "github",
  "atlassian",
  "huggingface",
  "sentry",
  "gmail",
  "google-drive",
  "google-calendar",
  "google-sheets",
  "google-docs",
  "google-slides",
  "microsoft-learn",
  "jam",
  "vercel",
  "cloudflare",
  "supabase",
  "neon",
  "prisma",
  "posthog",
  "netlify",
  "airtable",
  "clickup",
  "intercom",
  "webflow",
]);

const PNG_LOGO_IDS = new Set([
  "canva",
  "context7",
  "granola",
  "monday",
  "gmail",
  "google-drive",
  "google-calendar",
  "google-sheets",
  "google-docs",
  "google-slides",
]);

const DARK_INVERT = new Set([
  "notion",
  "github",
  "vercel",
  "posthog",
  "netlify",
  "prisma",
]);

const DARK_LIGHTEN = new Set(["sentry"]);

function connectorLogoSrc(connectorId: string | null | undefined): string | undefined {
  if (!connectorId) return undefined;
  if (connectorId === "unsloth-docs") return `${import.meta.env.BASE_URL}rounded-512.png`;
  if (connectorId === "google-workspace") return `${import.meta.env.BASE_URL}provider-logos/google-g.svg`;
  if (PNG_LOGO_IDS.has(connectorId)) return `${import.meta.env.BASE_URL}connector-logos/${connectorId}.png`;
  return LOGO_IDS.has(connectorId)
    ? `${import.meta.env.BASE_URL}connector-logos/${connectorId}.svg`
    : undefined;
}

export function ConnectorLogo({
  connectorId,
  name,
  className,
}: {
  connectorId?: string | null;
  name: string;
  className?: string;
}) {
  const src = connectorLogoSrc(connectorId);
  if (!src) {
    return (
      <ApiProviderLogo
        providerType={`connector:${connectorId ?? name}`}
        name={name}
        title={name}
        className={cn("size-5", className)}
      />
    );
  }
  return (
    <img
      src={src}
      alt=""
      title={name}
      draggable={false}
      className={cn(
        "size-5 shrink-0 object-contain",
        connectorId && DARK_INVERT.has(connectorId) && "dark:invert",
        connectorId && DARK_LIGHTEN.has(connectorId) && "dark:invert dark:hue-rotate-180",
        connectorId === "unsloth-docs" && "rounded-full",
        className,
      )}
    />
  );
}
