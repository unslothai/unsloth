// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SETTINGS_PAGE_HEADER } from "@/features/settings/components/settings-page-header";
import { ShutdownDialog } from "@/components/shutdown-dialog";
import { Button } from "@/components/ui/button";
import { usePlatformStore } from "@/config/env";
import { getAuthToken } from "@/features/auth";
import { useNpuStatus } from "@/features/npu";
import { openOnboarding } from "@/features/onboarding/store";
import { removeTrainingUnloadGuard } from "@/features/training";
import { extraVramCards } from "@/components/monitor-cards";
import { hardwareGpuMemoryGb } from "@/hooks/gpu-vram";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { type HardwareInfo, useHardwareInfo } from "@/hooks/use-hardware-info";
import type { LlamaUpdateStatus } from "@/hooks/use-llama-update-check";
import { useSystemInfo } from "@/hooks/use-system";
import { type TranslationKey, useT } from "@/i18n";
import { apiUrl, isPortableDesktop, isTauri } from "@/lib/api-base";
import { Copy01Icon } from "@/lib/copy-icon";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import {
  ArrowUpRight01Icon,
  Book03Icon,
  Cancel01Icon,
  Compass01Icon,
  MessageNotification01Icon,
  NewReleasesIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { InferenceEnginesSection } from "@/features/model-picker/components/inference-engines";
import { EngineVersionsSection } from "../components/engine-versions-section";
import { StandaloneEnvironmentSection } from "./resources-tab";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";
import {
  fetchStudioVersions,
  type StudioVersions,
  StudioVersionSection,
} from "../components/studio-version-section";
import { formatAboutDiagnostics } from "../lib/about-diagnostics";
import {
  type DockerInstall,
  type UpdateInstallSource,
  UpdateStudioInstructions,
} from "../components/update-studio-instructions";
import { useDesktopAppVersion } from "../use-desktop-app-version";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";

type ApiObject = Record<string, unknown>;

const INSTALL_SOURCE_KEY = "install_source";
const DOCKER_IMAGE_KEY = "docker_image";
const DOCKER_UPDATER_KEY = "docker_updater";
const DOCKER_EPHEMERAL_HOME_KEY = "docker_ephemeral_home";
const DOCKER_EPHEMERAL_PROJECTS_KEY = "docker_ephemeral_projects";
const DOCKER_EPHEMERAL_SKILLS_KEY = "docker_ephemeral_skills";
const DOCKER_MODEL_VOLUMES_KEY = "docker_model_volumes";

const UPDATE_INSTALL_SOURCES = new Set<UpdateInstallSource>([
  "pypi",
  "editable",
  "local_path",
  "vcs",
  "local_repo",
  "docker",
  "portable",
  "unknown",
]);

function isUpdateInstallSource(value: unknown): value is UpdateInstallSource {
  return (
    typeof value === "string" &&
    UPDATE_INSTALL_SOURCES.has(value as UpdateInstallSource)
  );
}

type InstallSourceInfo = {
  installSource: UpdateInstallSource;
  docker: DockerInstall | null;
};

const UNKNOWN_INSTALL: InstallSourceInfo = {
  installSource: "unknown",
  docker: null,
};

async function fetchInstallSource(): Promise<InstallSourceInfo> {
  if (isTauri && !isPortableDesktop) {
    return UNKNOWN_INSTALL;
  }

  const token = getAuthToken();
  if (!token) {
    return UNKNOWN_INSTALL;
  }

  try {
    const headers = new Headers();
    headers.set("Authorization", `Bearer ${token}`);
    const res = await fetch(apiUrl("/api/studio/install-source"), { headers });
    if (!res.ok) {
      return UNKNOWN_INSTALL;
    }
    const data = (await res.json()) as ApiObject;
    const installSource = data[INSTALL_SOURCE_KEY];
    const dockerImage = data[DOCKER_IMAGE_KEY];
    const folder = (key: string) => {
      const path = data[key];
      return typeof path === "string" ? path : undefined;
    };
    const strings = (key: string) => {
      const values = data[key];
      return Array.isArray(values) ? values : undefined;
    };
    return {
      installSource: isUpdateInstallSource(installSource)
        ? installSource
        : "unknown",
      docker:
        typeof dockerImage === "string"
          ? {
              image: dockerImage,
              updater: data[DOCKER_UPDATER_KEY] === true,
              ephemeralHome: folder(DOCKER_EPHEMERAL_HOME_KEY),
              ephemeralProjects: strings(DOCKER_EPHEMERAL_PROJECTS_KEY),
              ephemeralSkills: folder(DOCKER_EPHEMERAL_SKILLS_KEY),
              modelVolumes: strings(DOCKER_MODEL_VOLUMES_KEY),
            }
          : null,
    };
  } catch {
    return UNKNOWN_INSTALL;
  }
}

// Every reported runtime: a dual CUDA+XPU build reports both.
type RuntimeRow = { labelKey: TranslationKey; version: string };

function acceleratorRuntimes(hw: HardwareInfo): RuntimeRow[] {
  const rows: RuntimeRow[] = [];
  if (hw.cuda) {
    rows.push({ labelKey: "settings.about.cuda", version: hw.cuda });
  }
  if (hw.rocm) {
    rows.push({ labelKey: "settings.about.rocm", version: hw.rocm });
  }
  if (hw.xpu) {
    rows.push({ labelKey: "settings.about.xpu", version: hw.xpu });
  }
  return rows;
}

function aboutGpuMemoryText(
  gpu: HardwareInfo["gpus"][number],
  t: ReturnType<typeof useT>,
): string {
  const memory = hardwareGpuMemoryGb(gpu);
  if (!memory) return "";
  const gpuMemoryGb =
    memory.gb < 1 ? memory.gb.toFixed(1) : Math.round(memory.gb);
  return memory.integrated
    ? ` · ${gpuMemoryGb} GiB (${t("settings.about.gpuIntegrated")})`
    : ` · ${gpuMemoryGb} GiB`;
}

export function AboutTab() {
  const t = useT();
  const deviceType = usePlatformStore((s) => s.deviceType);
  const defaultShell = deviceType === "windows" ? "windows" : "unix";
  const hardware = useHardwareInfo();
  const systemInfo = useSystemInfo();
  // /api/system/hardware lists PyTorch's cards (llama.cpp's only if PyTorch has none).
  const hw = {
    ...hardware,
    gpus: [
      ...hardware.gpus,
      ...extraVramCards(systemInfo).map((card) => ({
        name: card.name ?? null,
        vramTotalGb: card.memory_total_gb ?? null,
      })),
    ],
  };
  const [llamaStatus, setLlamaStatus] = useState<LlamaUpdateStatus | null>(
    null,
  );
  const [npuStatus] = useNpuStatus();
  const runtimes = acceleratorRuntimes(hw);
  const updateSectionRef = useRef<HTMLDivElement | null>(null);
  const scrollTarget = useSettingsDialogStore((s) => s.scrollTarget);
  const consumeScrollTarget = useSettingsDialogStore(
    (s) => s.consumeScrollTarget,
  );
  const [shutdownOpen, setShutdownOpen] = useState(false);
  const [installSource, setInstallSource] = useState<
    UpdateInstallSource | "loading"
  >("loading");
  const [dockerInstall, setDockerInstall] = useState<DockerInstall | null>(
    null,
  );
  const desktopAppVersion = useDesktopAppVersion();
  const [studioVersions, setStudioVersions] = useState<StudioVersions>({
    packageVersion: null,
    studioVersion: null,
  });
  const { copied, copy } = useCopyFeedback(2000);

  useEffect(() => {
    let canceled = false;

    fetchStudioVersions().then((versions) => {
      if (!canceled) {
        setStudioVersions(versions);
      }
    });
    fetchInstallSource().then((next) => {
      if (!canceled) {
        setInstallSource(next.installSource);
        setDockerInstall(next.docker);
      }
    });

    return () => {
      canceled = true;
    };
  }, []);

  useEffect(() => {
    if (scrollTarget !== "about-updates") {
      return;
    }
    const frame = window.requestAnimationFrame(() => {
      updateSectionRef.current?.scrollIntoView({
        block: "start",
        behavior: "smooth",
      });
      consumeScrollTarget("about-updates");
    });
    return () => window.cancelAnimationFrame(frame);
  }, [consumeScrollTarget, scrollTarget]);

  function handleCopyDiagnostics() {
    const text = formatAboutDiagnostics({
      studioVersion: studioVersions.studioVersion ?? "dev",
      packageVersion: studioVersions.packageVersion ?? "dev",
      desktopAppVersion,
      hardware: hw,
      llamaStatus,
      npuStatus,
      system: systemInfo,
    });
    void copy(text).then((ok) => {
      if (!ok) toast.error(t("linkMenu.copyFailed"));
    });
  }

  return (
    <div className="settings-page">
      <header className={SETTINGS_PAGE_HEADER}>
        <div className="flex flex-col gap-1">
          <h1 className="text-xl font-semibold font-heading">
            {t("settings.about.title")}
          </h1>
          <p className="text-xs text-muted-foreground">
            {t("settings.about.description")}
          </p>
        </div>
        <Button
          variant="outline"
          size="sm"
          onClick={handleCopyDiagnostics}
          data-testid="copy-about-diagnostics"
        >
          <HugeiconsIcon
            icon={copied ? Tick02Icon : Copy01Icon}
            className="size-3.5 mr-1.5"
          />
          {copied
            ? t("settings.about.update.copied")
            : t("desktopUpdate.banner.copyDiagnostics")}
        </Button>
      </header>

      <StudioVersionSection
        desktopAppVersion={desktopAppVersion}
        versions={studioVersions}
        showBackendVersion
      />

      <EngineVersionsSection onStatusChange={setLlamaStatus} />
      <InferenceEnginesSection />

      <StandaloneEnvironmentSection />

      <div ref={updateSectionRef} className="scroll-mt-5">
        <SettingsSection title={t("settings.about.updates")}>
          <div className="py-2">
            <UpdateStudioInstructions
              defaultShell={defaultShell}
              installSource={isTauri && !isPortableDesktop ? null : installSource}
              docker={dockerInstall}
              showTitle={false}
            />
          </div>
        </SettingsSection>
      </div>

      {hw.gpus.length > 0 || runtimes.length > 0 ? (
        <SettingsSection title={t("settings.about.hardware")}>
          {hw.gpus.map((gpu, i) => (
            <SettingsRow
              // biome-ignore lint/suspicious/noArrayIndexKey: The hardware API does not expose a stable device id.
              key={i}
              label={
                hw.gpus.length > 1
                  ? `${t("settings.about.gpu")} ${i}`
                  : t("settings.about.gpu")
              }
            >
              <code className="font-mono text-xs text-muted-foreground">
                {gpu.name ?? "—"}
                {aboutGpuMemoryText(gpu, t)}
              </code>
            </SettingsRow>
          ))}
          {runtimes.map((rt) => (
            <SettingsRow key={rt.labelKey} label={t(rt.labelKey)}>
              <code className="font-mono text-xs text-muted-foreground">
                {rt.version}
              </code>
            </SettingsRow>
          ))}
        </SettingsSection>
      ) : null}

      <SettingsSection title={t("settings.about.help")}>
        <SettingsRow
          label={t("onboarding.settingsLabel")}
          description={t("onboarding.settingsDescription")}
        >
          <button
            type="button"
            onClick={() => {
              useSettingsDialogStore.getState().closeDialog();
              openOnboarding();
            }}
            className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground"
          >
            <HugeiconsIcon icon={Compass01Icon} className="size-3.5" />
            {t("onboarding.settingsOpen")}
          </button>
        </SettingsRow>
        <SettingsRow label={t("settings.about.documentation")}>
          <a
            href="https://unsloth.ai/docs"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground"
          >
            <HugeiconsIcon icon={Book03Icon} className="size-3.5" />
            unsloth.ai/docs
            <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
          </a>
        </SettingsRow>
        <SettingsRow label={t("settings.about.releaseNotes")}>
          <a
            href="https://unsloth.ai/docs/new/changelog"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground"
          >
            <HugeiconsIcon icon={NewReleasesIcon} className="size-3.5" />
            {t("settings.about.whatsNew")}
            <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
          </a>
        </SettingsRow>
        <SettingsRow label={t("settings.about.feedback")}>
          <a
            href="https://github.com/unslothai/unsloth/issues"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground"
          >
            <HugeiconsIcon
              icon={MessageNotification01Icon}
              className="size-3.5"
            />
            {t("settings.about.reportIssue")}
            <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
          </a>
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("settings.about.license.sectionTitle")}>
        <SettingsRow
          label={t("settings.about.license.studioLabel")}
          description={t("settings.about.license.studioDescription")}
        >
          <a
            href="https://github.com/unslothai/unsloth/blob/main/studio/LICENSE.AGPL-3.0"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 font-mono text-xs font-medium text-muted-foreground hover:text-foreground"
          >
            {t("settings.about.license.studioLicense")}
            <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
          </a>
        </SettingsRow>
        <SettingsRow
          label={t("settings.about.license.libraryLabel")}
          description={t("settings.about.license.libraryDescription")}
        >
          <a
            href="https://github.com/unslothai/unsloth/blob/main/LICENSE"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 font-mono text-xs font-medium text-muted-foreground hover:text-foreground"
          >
            {t("settings.about.license.libraryLicense")}
            <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
          </a>
        </SettingsRow>
      </SettingsSection>

      {!isTauri && (
        <SettingsSection danger={true} title={t("settings.about.dangerZone")}>
          <SettingsRow
            label={t("settings.about.shutDownStudio")}
            description={t("settings.about.shutDownStudioDescription")}
          >
            <Button
              variant="outline"
              size="sm"
              onClick={() => setShutdownOpen(true)}
              className="text-destructive hover:text-destructive"
            >
              <HugeiconsIcon icon={Cancel01Icon} className="size-3.5 mr-1.5" />
              {t("settings.about.shutDown")}
            </Button>
          </SettingsRow>
        </SettingsSection>
      )}

      {!isTauri && (
        <ShutdownDialog
          open={shutdownOpen}
          onOpenChange={setShutdownOpen}
          onAfterShutdown={removeTrainingUnloadGuard}
        />
      )}
    </div>
  );
}
