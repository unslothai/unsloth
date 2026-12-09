// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getAuthToken, refreshSession } from "@/features/auth";
import { useT } from "@/i18n";
import { apiUrl } from "@/lib/api-base";
import type { ReactNode } from "react";
import { useEffect, useState } from "react";
import {
  type DesktopAppVersion,
  formatDesktopAppVersion,
} from "../desktop-app-version";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

type ApiObject = Record<string, unknown>;
export type StudioVersions = {
  packageVersion: string | null;
  studioVersion: string | null;
};

const EMPTY_VERSIONS: StudioVersions = {
  packageVersion: null,
  studioVersion: null,
};

function parseStudioVersions(data: ApiObject): StudioVersions {
  const packageVersion = data["version"];
  const studioVersion = data["studio_version"];
  return {
    packageVersion:
      typeof packageVersion === "string" ? packageVersion : null,
    studioVersion: typeof studioVersion === "string" ? studioVersion : null,
  };
}

function hasAllVersions(versions: StudioVersions): boolean {
  return Boolean(versions.packageVersion && versions.studioVersion);
}

async function requestStudioVersions(
  token: string | null,
): Promise<StudioVersions> {
  const headers = new Headers();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const res = await fetch(apiUrl("/api/health"), { headers });
  if (!res.ok) {
    return EMPTY_VERSIONS;
  }
  const data = (await res.json()) as ApiObject;
  return parseStudioVersions(data);
}

// eslint-disable-next-line react-refresh/only-export-components
export async function fetchStudioVersions(): Promise<StudioVersions> {
  try {
    const token = getAuthToken();
    const versions = await requestStudioVersions(token);
    if (!token || hasAllVersions(versions)) {
      return versions;
    }

    if (await refreshSession()) {
      return requestStudioVersions(getAuthToken());
    }
    return versions;
  } catch {
    return EMPTY_VERSIONS;
  }
}

// Shared "Unsloth" version block (General and About); engine builds live in EngineVersionsSection.
export function StudioVersionSection({
  desktopAppVersion,
  showBackendVersion = false,
  versions,
  children,
}: {
  desktopAppVersion: DesktopAppVersion | undefined;
  showBackendVersion?: boolean;
  // Passed by a parent that already fetched them, so the section skips its own request.
  versions?: StudioVersions;
  children?: ReactNode;
}) {
  const t = useT();
  const [fetched, setFetched] = useState<StudioVersions>(EMPTY_VERSIONS);
  const shown = versions ?? fetched;
  const packageVersion = shown.packageVersion ?? "dev";
  const studioVersion = shown.studioVersion ?? "dev";
  const unslothVersion =
    desktopAppVersion === undefined
      ? studioVersion
      : formatDesktopAppVersion(desktopAppVersion, {
          loading: t("common.loading"),
          unavailable: t("settings.about.desktopAppVersionUnavailable"),
        });
  const owned = versions === undefined;

  useEffect(() => {
    if (!owned) return;
    let canceled = false;
    fetchStudioVersions().then((next) => {
      if (!canceled) setFetched(next);
    });
    return () => {
      canceled = true;
    };
  }, [owned]);

  return (
    <SettingsSection title="Unsloth" hideHeading={true}>
      <SettingsRow label={t("settings.about.studioVersion")}>
        <code className="font-mono text-xs text-muted-foreground">
          {unslothVersion}
        </code>
      </SettingsRow>
      <SettingsRow label={t("settings.about.packageVersion")}>
        <code className="font-mono text-xs text-muted-foreground">
          {packageVersion}
        </code>
      </SettingsRow>
      {showBackendVersion && desktopAppVersion !== undefined ? (
        <SettingsRow label={t("settings.about.backendVersion")}>
          <code className="font-mono text-xs text-muted-foreground">
            {studioVersion}
          </code>
        </SettingsRow>
      ) : null}
      {children}
    </SettingsSection>
  );
}
