// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedPill } from "@/components/segmented-control";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { useT } from "@/i18n";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import {
  ArrowUpRight01Icon,
} from "@hugeicons/core-free-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import type { ReactElement } from "react";
import { useId, useState } from "react";
import { PortableUpdate } from "./portable-update";

const STUDIO_INSTALL_UNIX_CMD =
  "curl -fsSL https://unsloth.ai/install.sh | sh";
const STUDIO_INSTALL_WINDOWS_CMD = "irm https://unsloth.ai/install.ps1 | iex";
const STUDIO_LOCAL_PULL_CMD = "git pull --ff-only";
const STUDIO_LOCAL_INSTALL_UNIX_CMD = "./install.sh --local";
const STUDIO_LOCAL_INSTALL_WINDOWS_CMD = ".\\install.ps1 --local";
const STUDIO_DOCKER_UPDATE_CMD =
  "docker exec <container> unsloth-studio-update";

const STUDIO_DOCKER_VOLUME = "unsloth-studio";
const projectsDockerVolume = (index: number) =>
  `unsloth-projects${index ? `-${index + 1}` : ""}`;

const inContainerShell = (path: string) =>
  /^[\w./-]+$/.test(path) ? path : `'${path}'`;

// exec, not docker cp after a stop: a --rm container is gone once stopped, and cp skips a tmpfs.
function dockerCopyCommand(image: string, read: string, volume: string): string {
  // A used volume is refused, not merged: a -wal file landing beside its databases replaces their rows.
  const write = `if ls -A /data | grep -q .; then echo Nothing copied: volume ${volume} already has data. Use another volume name here and in docker run. >&2; exit 1; fi; tar -x -C /data`;
  return `docker exec <container> sh -c "supervisorctl stop studio >&2; ${read}" | docker run --rm -i -v ${volume}:/data --entrypoint sh ${image} -c "${write}"`;
}

function dockerCopyDataCommands(docker: DockerInstall, home: string): string[] {
  const { image, ephemeralProjects = [], ephemeralSkills: skills } = docker;
  const readHome = `tar -c -C ${inContainerShell(home)} .`;
  const readSkills = skills
    ? ` -C ${inContainerShell(skills.slice(0, skills.lastIndexOf("/")))} skills`
    : "";
  return [
    dockerCopyCommand(image, readHome + readSkills, STUDIO_DOCKER_VOLUME),
    ...ephemeralProjects.map((folder, index) => {
      const readProjects = `tar -c -C ${inContainerShell(folder)} .`;
      return dockerCopyCommand(image, readProjects, projectsDockerVolume(index));
    }),
  ];
}

function dockerVolumeOptions(docker: DockerInstall): string {
  const { ephemeralHome, ephemeralProjects = [], modelVolumes = [] } = docker;
  // Chats know a project by its full path, so it goes back where it was.
  return [
    ...(ephemeralHome ? [`${STUDIO_DOCKER_VOLUME}:${ephemeralHome}`] : []),
    ...ephemeralProjects.map((folder, index) => `${projectsDockerVolume(index)}:${folder}`),
    ...modelVolumes,
  ]
    .map((volume) => (/^[\w.:/-]+$/.test(volume) ? `-v ${volume}` : `-v "${volume}"`))
    .join(" ");
}

const DOCS_INSTALL_URL = "https://unsloth.ai/docs/get-started/install";
const DOCS_UPDATING_URL =
  "https://unsloth.ai/docs/get-started/install/updating";
const DOCS_MAC_URL = "https://unsloth.ai/docs/get-started/install/mac";
const DOCS_WINDOWS_URL =
  "https://unsloth.ai/docs/get-started/install/windows-installation";
const DOCS_LINUX_URL = "https://unsloth.ai/docs/get-started/install/linux";
const DOCS_DOCKER_URL = "https://unsloth.ai/docs/get-started/install/docker";
const DOCS_AMD_URL = "https://unsloth.ai/docs/get-started/install/amd";

export type UpdateShell = "windows" | "unix";
export type UpdateInstallSource =
  | "pypi"
  | "editable"
  | "local_path"
  | "vcs"
  | "local_repo"
  | "docker"
  | "portable"
  | "unknown";
export type DockerInstall = {
  image: string;
  updater: boolean;
  ephemeralHome?: string;
  ephemeralProjects?: string[];
  ephemeralSkills?: string;
  modelVolumes?: string[];
};
type UpdateInstallSourceState = UpdateInstallSource | "loading";

function isLocalInstallSource(
  installSource?: UpdateInstallSourceState | null,
): boolean {
  return Boolean(
    installSource &&
      installSource !== "pypi" &&
      installSource !== "docker" &&
      installSource !== "portable" &&
      installSource !== "unknown" &&
      installSource !== "loading",
  );
}

function isUnknownInstallSource(
  installSource?: UpdateInstallSourceState | null,
): boolean {
  return installSource === "unknown";
}

function CopyableCommand({
  command,
  copyLabel,
}: {
  command: string;
  copyLabel: string;
}): ReactElement {
  const t = useT();
  const { copied, copy } = useCopyFeedback(2000);

  return (
    <div className="flex min-w-0 items-stretch overflow-hidden rounded-full border border-border bg-muted/40">
      <input
        type="text"
        readOnly={true}
        value={command}
        className="min-w-0 flex-1 bg-transparent px-2 py-1.5 font-mono text-ui-11 text-foreground outline-none"
        title={command}
        aria-label={t("settings.about.update.commandText", {
          label: copyLabel,
        })}
      />
      <button
        type="button"
        onClick={() => void copy(command)}
        className="flex shrink-0 items-center justify-center border-l border-border px-2 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        title={
          copied
            ? t("settings.about.update.copied")
            : t("settings.about.update.copyCommand")
        }
        aria-label={
          copied
            ? t("settings.about.update.commandCopied", { label: copyLabel })
            : t("settings.about.update.copyNamedCommand", {
                label: copyLabel,
              })
        }
      >
        {copied ? (
          <HugeiconsIcon
            icon={Tick02Icon}
            className="size-4 text-emerald-600"
          />
        ) : (
          <HugeiconsIcon icon={Copy01Icon} className="size-4" />
        )}
      </button>
    </div>
  );
}

function DocsLink({
  href,
  label,
}: {
  href: string;
  label: string;
}): ReactElement {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="inline-flex items-center gap-0.5 font-medium text-muted-foreground hover:text-foreground"
    >
      {label}
      <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
    </a>
  );
}

function UpdateDocsLinks(): ReactElement {
  const t = useT();
  return (
    <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground leading-relaxed">
      {t("settings.about.update.docs")}
      <DocsLink
        href={DOCS_INSTALL_URL}
        label={t("settings.about.update.docsInstall")}
      />
      <DocsLink
        href={DOCS_UPDATING_URL}
        label={t("settings.about.update.docsUpdating")}
      />
      <DocsLink
        href={DOCS_MAC_URL}
        label={t("settings.about.update.docsMac")}
      />
      <DocsLink
        href={DOCS_WINDOWS_URL}
        label={t("settings.about.update.docsWindows")}
      />
      <DocsLink
        href={DOCS_LINUX_URL}
        label={t("settings.about.update.docsLinux")}
      />
      <DocsLink
        href={DOCS_DOCKER_URL}
        label={t("settings.about.update.docsDocker")}
      />
      <DocsLink
        href={DOCS_AMD_URL}
        label={t("settings.about.update.docsAmd")}
      />
    </p>
  );
}

function ShellToggleButton({
  active,
  label,
  pillGroup,
  onClick,
}: {
  active: boolean;
  label: string;
  pillGroup: string;
  onClick: () => void;
}): ReactElement {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={cn(
        "relative inline-flex h-8 items-center justify-center rounded-full px-3.5 text-ui-12 font-medium transition-colors",
        active
          ? "text-foreground"
          : "cursor-pointer text-muted-foreground hover:text-foreground",
      )}
    >
      {active && <SegmentedPill group={pillGroup} />}
      {label}
    </button>
  );
}

// biome-ignore lint/complexity/noExcessiveCognitiveComplexity: keep source-specific update guidance in one component so the command matrix stays visible.
export function UpdateStudioInstructions({
  className,
  defaultShell,
  installSource,
  docker,
  showTitle = true,
}: {
  className?: string;
  defaultShell: UpdateShell;
  installSource?: UpdateInstallSourceState | null;
  docker?: DockerInstall | null;
  showTitle?: boolean;
}): ReactElement {
  const t = useT();
  const pillId = useId();
  const [shellOverride, setShellOverride] = useState<UpdateShell | null>(null);
  const shell = shellOverride ?? defaultShell;
  const prefersReducedMotion = useReducedMotion();
  const windows = shell === "windows";
  // null means the desktop app, which updates through its built-in updater.
  const desktopManaged = installSource === null;
  const localInstallSource = isLocalInstallSource(installSource);
  const checkoutInstallSource =
    installSource === "editable" || installSource === "local_repo";
  const packagedSourceInstall =
    installSource === "vcs" || installSource === "local_path";
  const loadingInstallSource = installSource === "loading";
  const unknownInstallSource = isUnknownInstallSource(installSource);
  const fadeTransition = prefersReducedMotion
    ? { duration: 0 }
    : { duration: 0.16, ease: [0.165, 0.84, 0.44, 1] as const };
  const fadeInitial = prefersReducedMotion
    ? { opacity: 1 }
    : { opacity: 0, y: 2 };
  const fadeAnimate = { opacity: 1, y: 0 };
  const fadeExit = prefersReducedMotion
    ? { opacity: 1 }
    : { opacity: 0, y: -2 };

  if (installSource === "portable") {
    return (
      <div className={className}>
        <PortableUpdate />
      </div>
    );
  }

  if (installSource === "docker" && docker) {
    const modelsLost = Boolean(docker.modelVolumes?.length);
    return (
      <div className={cn("flex flex-col gap-3", className)}>
        {showTitle ? (
          <p className="shrink-0 whitespace-nowrap text-sm font-semibold font-heading">
            {t("settings.about.update.title")}
          </p>
        ) : null}
        <p className="text-xs text-muted-foreground leading-relaxed">
          {t("settings.about.update.dockerInstallDetected")}
        </p>
        {docker.updater ? (
          <>
            <p className="text-xs text-muted-foreground leading-relaxed">
              {t("settings.about.update.dockerUpdateInPlace")}
            </p>
            <CopyableCommand
              command={STUDIO_DOCKER_UPDATE_CMD}
              copyLabel={t("settings.about.update.dockerUpdateCommand")}
            />
          </>
        ) : null}
        {docker.ephemeralHome ? (
          <>
            <p className="text-xs text-amber-600 dark:text-amber-400 leading-relaxed">
              {t("settings.about.update.dockerDataNotKept")}
            </p>
            <p className="text-xs text-muted-foreground leading-relaxed">
              {t("settings.about.update.dockerCopyData")}
            </p>
            {dockerCopyDataCommands(docker, docker.ephemeralHome).map((command) => (
              <CopyableCommand
                key={command}
                command={command}
                copyLabel={t("settings.about.update.dockerCopyDataCommand")}
              />
            ))}
          </>
        ) : null}
        {modelsLost ? (
          <p className="text-xs text-amber-600 dark:text-amber-400 leading-relaxed">
            {t("settings.about.update.dockerModelsNotKept")}
          </p>
        ) : null}
        <p className="text-xs text-muted-foreground leading-relaxed">
          {t(
            docker.ephemeralHome
              ? "settings.about.update.dockerPullThenAddVolume"
              : modelsLost
                ? "settings.about.update.dockerPullAndAddVolume"
                : "settings.about.update.dockerPullThenRecreate",
          )}
        </p>
        <CopyableCommand
          command={`docker pull ${docker.image}`}
          copyLabel={t("settings.about.update.dockerPullCommand")}
        />
        {docker.ephemeralHome || modelsLost ? (
          <CopyableCommand
            command={dockerVolumeOptions(docker)}
            copyLabel={t("settings.about.update.dockerVolumeOption")}
          />
        ) : null}
        <UpdateDocsLinks />
      </div>
    );
  }

  if (desktopManaged) {
    return (
      <div className={cn("flex flex-col gap-3", className)}>
        {showTitle ? (
          <p className="shrink-0 whitespace-nowrap text-sm font-semibold font-heading">
            {t("settings.about.update.title")}
          </p>
        ) : null}
        {/* Updating lives only in General. */}
        <UpdateDocsLinks />
      </div>
    );
  }

  return (
    <div className={cn("flex flex-col gap-3", className)}>
      <div
        className={cn(
          "flex items-center gap-3",
          showTitle ? "justify-between" : "justify-start",
        )}
      >
        {showTitle ? (
          <p className="shrink-0 whitespace-nowrap text-sm font-semibold font-heading">
            {t("settings.about.update.title")}
          </p>
        ) : null}
        <div className="hub-tab-toggle inline-flex h-8 shrink-0 items-center rounded-full">
          <ShellToggleButton
            active={!windows}
            label="MacOS / Linux"
            pillGroup={`${pillId}-shell`}
            onClick={() => setShellOverride("unix")}
          />
          <ShellToggleButton
            active={windows}
            label="Windows"
            pillGroup={`${pillId}-shell`}
            onClick={() => setShellOverride("windows")}
          />
        </div>
      </div>
      {loadingInstallSource ? (
        <p className="text-xs text-muted-foreground leading-relaxed">
          {t("settings.about.update.checkingInstall")}
        </p>
      ) : (
        <>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {t("settings.about.update.installIntro")}
          </p>
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={`install-${shell}`}
              initial={fadeInitial}
              animate={fadeAnimate}
              exit={fadeExit}
              transition={fadeTransition}
            >
              <CopyableCommand
                command={
                  windows ? STUDIO_INSTALL_WINDOWS_CMD : STUDIO_INSTALL_UNIX_CMD
                }
                copyLabel={
                  windows
                    ? t("settings.about.update.installCommandWindows")
                    : t("settings.about.update.installCommandUnix")
                }
              />
            </motion.div>
          </AnimatePresence>
        </>
      )}
      {loadingInstallSource ? null : localInstallSource ? (
        <>
          <p className="text-xs font-semibold text-foreground">
            {t("settings.about.update.localUpdateHeading")}
          </p>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {t("settings.about.update.localInstallDetected")}
          </p>
          {checkoutInstallSource ? (
            <>
              <p className="text-xs text-muted-foreground leading-relaxed">
                {t("settings.about.update.pullThenUpdate")}
              </p>
              <CopyableCommand
                command={STUDIO_LOCAL_PULL_CMD}
                copyLabel={t("settings.about.update.gitPullCommand")}
              />
              <AnimatePresence mode="wait" initial={false}>
                <motion.div
                  key={`local-installer-${shell}`}
                  initial={fadeInitial}
                  animate={fadeAnimate}
                  exit={fadeExit}
                  transition={fadeTransition}
                >
                  <CopyableCommand
                    command={
                      windows
                        ? STUDIO_LOCAL_INSTALL_WINDOWS_CMD
                        : STUDIO_LOCAL_INSTALL_UNIX_CMD
                    }
                    copyLabel={t("settings.about.update.localInstallerCommand")}
                  />
                </motion.div>
              </AnimatePresence>
            </>
          ) : null}
          {packagedSourceInstall ? (
            <>
              <p className="text-xs text-muted-foreground leading-relaxed">
                {t("settings.about.update.sourceInstallDetected")}
              </p>
              <p className="text-xs text-muted-foreground leading-relaxed">
                {t("settings.about.update.repoCheckoutFallback")}
              </p>
              <AnimatePresence mode="wait" initial={false}>
                <motion.div
                  key={`source-installer-${shell}`}
                  initial={fadeInitial}
                  animate={fadeAnimate}
                  exit={fadeExit}
                  transition={fadeTransition}
                >
                  <CopyableCommand
                    command={
                      windows
                        ? STUDIO_LOCAL_INSTALL_WINDOWS_CMD
                        : STUDIO_LOCAL_INSTALL_UNIX_CMD
                    }
                    copyLabel={t("settings.about.update.localInstallerCommand")}
                  />
                </motion.div>
              </AnimatePresence>
            </>
          ) : null}
          <p className="text-xs text-muted-foreground leading-relaxed">
            {t("settings.about.update.restartAfterUpdate")}
          </p>
          <UpdateDocsLinks />
        </>
      ) : unknownInstallSource ? (
        <>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {t("settings.about.update.unknownInstall")}
          </p>
          <p className="text-xs font-semibold text-foreground">
            {t("settings.about.update.localUpdateHeading")}
          </p>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {t("settings.about.update.localCheckout")}
          </p>
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={`local-installer-${shell}`}
              initial={fadeInitial}
              animate={fadeAnimate}
              exit={fadeExit}
              transition={fadeTransition}
            >
              <CopyableCommand
                command={
                  windows
                    ? STUDIO_LOCAL_INSTALL_WINDOWS_CMD
                    : STUDIO_LOCAL_INSTALL_UNIX_CMD
                }
                copyLabel={t("settings.about.update.localInstallerCommand")}
              />
            </motion.div>
          </AnimatePresence>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {t("settings.about.update.restartAfterUpdate")}
          </p>
          <UpdateDocsLinks />
        </>
      ) : (
        <>
          <p className="text-xs text-muted-foreground leading-relaxed">
            {t("settings.about.update.restartAfterUpdate")}
          </p>
          <UpdateDocsLinks />
        </>
      )}
    </div>
  );
}
