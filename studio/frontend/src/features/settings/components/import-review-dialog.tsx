// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Spinner } from "@/components/ui/spinner";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { MessageCircleIcon } from "@/lib/hugeicons-derived";
import { ProjectIcon } from "@/lib/project-icon";
import {
  Brain03Icon,
  InformationCircleIcon,
  McpServerIcon,
  Settings01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useId, useRef, useState } from "react";
import {
  EXTERNAL_IMPORT_LABELS,
  type ExternalImportChoice,
  type ExternalImportProject,
  type ExternalImportSetup,
  type ExternalImportSource,
  loadExternalImportProjects,
  loadExternalImportSetup,
} from "../api/external-import";

type Checked = boolean | "indeterminate";

export function allOf(values: boolean[]): Checked {
  if (values.length > 0 && values.every(Boolean)) return true;
  return values.some(Boolean) ? "indeterminate" : false;
}

/** One line of the picker: icon, title and detail, then expand, info and the checkbox. */
export function ItemRow({
  icon,
  tile = false,
  title,
  detail,
  info,
  checked,
  onChecked,
  disabled = false,
  expanded,
  onToggleExpanded,
  children,
}: {
  icon: ReactNode;
  tile?: boolean;
  title: string;
  detail?: ReactNode;
  info?: string;
  checked: Checked;
  onChecked: (on: boolean) => void;
  disabled?: boolean;
  expanded?: boolean;
  onToggleExpanded?: () => void;
  children?: ReactNode;
}) {
  const id = useId();
  return (
    <div className={cn(!tile && "border-b border-border/50 last:border-b-0")}>
      <div
        className={cn(
          "flex items-center gap-4 px-5 py-3",
          tile && "py-2 pl-14",
        )}
      >
        <span className="flex size-5 shrink-0 items-center justify-center text-muted-foreground">
          {icon}
        </span>
        <label htmlFor={id} className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="text-sm font-medium text-foreground">{title}</span>
          {detail ? (
            <span className="truncate text-xs text-muted-foreground">
              {detail}
            </span>
          ) : null}
        </label>
        <div className="flex shrink-0 items-center gap-3">
          {onToggleExpanded ? (
            <button
              type="button"
              onClick={onToggleExpanded}
              aria-expanded={expanded}
              aria-label={title}
              className="inline-flex size-6 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            >
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                className={cn(
                  "size-4 transition-transform",
                  expanded && "rotate-180",
                )}
              />
            </button>
          ) : null}
          {info ? (
            <Tooltip>
              <TooltipTrigger asChild={true}>
                <button
                  type="button"
                  aria-label={info}
                  className="inline-flex text-muted-foreground transition-colors hover:text-foreground"
                >
                  <HugeiconsIcon
                    icon={InformationCircleIcon}
                    className="size-4"
                  />
                </button>
              </TooltipTrigger>
              <TooltipContent className="max-w-64">{info}</TooltipContent>
            </Tooltip>
          ) : null}
          <Checkbox
            id={id}
            checked={checked}
            disabled={disabled}
            onCheckedChange={(on) => onChecked(on === true)}
          />
        </div>
      </div>
      {expanded && children ? <div className="pb-1.5">{children}</div> : null}
    </div>
  );
}

/**
 * "Select items to import": tools & setup, projects and chats, each with a checkbox. "customize"
 * shows only the project list and saves it for the next import and sync, one source at a time.
 */
export function ImportReviewDialog({
  mode,
  sources,
  excludedBySource,
  open,
  onOpenChange,
  onConfirm,
}: {
  mode: "import" | "customize";
  sources: ExternalImportSource[];
  excludedBySource: Partial<Record<ExternalImportSource, string[]>>;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onConfirm: (
    source: ExternalImportSource,
    choice: ExternalImportChoice,
  ) => Promise<void>;
}) {
  const t = useT();
  const [source, setSource] = useState<ExternalImportSource | undefined>(
    sources[0],
  );
  const [projects, setProjects] = useState<ExternalImportProject[] | null>(
    null,
  );
  const [setup, setSetup] = useState<ExternalImportSetup | null>(null);
  const [excluded, setExcluded] = useState<Set<string>>(new Set());
  const [chats, setChats] = useState(true);
  const [instructions, setInstructions] = useState(true);
  const [servers, setServers] = useState<Set<string>>(new Set());
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Callers pass fresh arrays each render; keyed on content so the lists load once per open.
  const sourcesKey = sources.join(",");
  const excludedRef = useRef(excludedBySource);
  excludedRef.current = excludedBySource;

  useEffect(() => {
    if (!open) return;
    const listed = sourcesKey
      .split(",")
      .filter(Boolean) as ExternalImportSource[];
    setSource((current) =>
      current && listed.includes(current) ? current : listed[0],
    );
  }, [open, sourcesKey]);

  useEffect(() => {
    if (!(open && source)) return;
    let cancelled = false;
    setProjects(null);
    setSetup(null);
    setError(null);
    setChats(true);
    setExpanded(new Set(mode === "customize" ? ["projects"] : []));
    setExcluded(new Set(excludedRef.current[source] ?? []));
    loadExternalImportProjects(source).then(
      (found) => {
        if (!cancelled) setProjects(found);
      },
      (err: unknown) => {
        if (!cancelled)
          setError(err instanceof Error ? err.message : String(err));
      },
    );
    if (mode === "import") {
      loadExternalImportSetup(source).then(
        (found) => {
          if (cancelled) return;
          setSetup(found);
          setInstructions(
            Boolean(found.instructions && !found.instructions.imported),
          );
          setServers(
            new Set(
              found.mcpServers.filter((s) => !s.added).map((s) => s.name),
            ),
          );
        },
        () => {
          if (!cancelled) setSetup({ instructions: null, mcpServers: [] });
        },
      );
    }
    return () => {
      cancelled = true;
    };
  }, [open, source, mode]);

  const listed = projects ?? [];
  // Chat apps keep no folders: their chats are one Recents entry, picked by the chats row on
  // import; customize has no chats row, so it lists that entry alone.
  const folders = listed.filter((p) => p.key !== "");
  const projectRows = mode === "customize" ? listed : folders;
  const chosen = listed.filter((p) => !excluded.has(p.key));
  const chosenChats = chosen.reduce((sum, p) => sum + p.chats, 0);
  const label = source ? EXTERNAL_IMPORT_LABELS[source] : "";
  const newServers = setup?.mcpServers.filter((s) => !s.added) ?? [];
  const canInstructions = Boolean(
    setup?.instructions && !setup.instructions.imported,
  );
  const hasSetup =
    Boolean(setup?.instructions) || (setup?.mcpServers.length ?? 0) > 0;
  const setupValues = [
    ...(canInstructions ? [instructions] : []),
    ...newServers.map((s) => servers.has(s.name)),
  ];
  const loading = projects === null || (mode === "import" && setup === null);
  const importsChats = chats && chosen.length > 0;
  const importsAnything =
    mode === "customize" ||
    importsChats ||
    (canInstructions && instructions) ||
    servers.size > 0;

  const toggleExpanded = (key: string) =>
    setExpanded((current) => {
      const next = new Set(current);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  const setProject = (key: string, on: boolean) =>
    setExcluded((current) => {
      const next = new Set(current);
      if (on) next.delete(key);
      else next.add(key);
      return next;
    });
  const setServer = (name: string, on: boolean) =>
    setServers((current) => {
      const next = new Set(current);
      if (on) next.add(name);
      else next.delete(name);
      return next;
    });
  const setAllServers = (on: boolean) =>
    setServers(new Set(on ? newServers.map((s) => s.name) : []));

  const confirm = async () => {
    if (!source) return;
    setBusy(true);
    setError(null);
    try {
      await onConfirm(source, {
        excluded: [...excluded],
        chats: mode === "customize" || importsChats,
        instructions: canInstructions && instructions,
        mcpServers: [...servers],
      });
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!busy) onOpenChange(next);
      }}
    >
      <DialogContent
        className="gap-5 p-7 sm:max-w-[calc(620px*var(--ui-space-scale,1))]"
        showCloseButton={!busy}
      >
        <DialogHeader>
          <DialogTitle>
            {mode === "import"
              ? t("settings.importExport.selectTitle")
              : t("settings.importExport.customizeTitle")}
          </DialogTitle>
          <DialogDescription>
            {mode === "import"
              ? t("settings.importExport.selectDescription", { source: label })
              : t("settings.importExport.customizeDescription")}
          </DialogDescription>
        </DialogHeader>
        {sources.length > 1 && (
          <div className="flex flex-wrap gap-1.5">
            {sources.map((key) => (
              <Button
                key={key}
                type="button"
                size="sm"
                variant={key === source ? "default" : "outline"}
                disabled={busy}
                onClick={() => setSource(key)}
              >
                {EXTERNAL_IMPORT_LABELS[key]}
              </Button>
            ))}
          </div>
        )}
        {loading && !error ? (
          <div className="flex items-center justify-center py-10">
            <Spinner className="size-5" />
          </div>
        ) : listed.length === 0 && !hasSetup && !error ? (
          <p className="py-4 text-sm text-muted-foreground">
            {t("settings.importExport.nothingFound", { source: label })}
          </p>
        ) : (
          <fieldset
            disabled={busy}
            className="max-h-[60vh] min-w-0 overflow-y-auto rounded-xl bg-muted/50 py-1"
          >
            {mode === "import" && hasSetup ? (
              <ItemRow
                icon={
                  <HugeiconsIcon
                    icon={Settings01Icon}
                    strokeWidth={1.75}
                    className="size-5"
                  />
                }
                title={t("settings.importExport.toolsSetup")}
                detail={[
                  setup?.instructions &&
                    t("settings.importExport.instructions"),
                  setup?.mcpServers.length &&
                    t("settings.importExport.mcpServersShort"),
                ]
                  .filter(Boolean)
                  .join(", ")}
                checked={allOf(setupValues)}
                disabled={setupValues.length === 0}
                onChecked={(on) => {
                  if (canInstructions) setInstructions(on);
                  setAllServers(on);
                }}
                expanded={expanded.has("setup")}
                onToggleExpanded={() => toggleExpanded("setup")}
              >
                {setup?.instructions ? (
                  <ItemRow
                    tile={true}
                    icon={
                      <HugeiconsIcon
                        icon={Brain03Icon}
                        strokeWidth={1.75}
                        className="size-5"
                      />
                    }
                    title={t("settings.importExport.instructions")}
                    detail={
                      setup.instructions.imported
                        ? t("settings.importExport.instructionsAlready")
                        : t("settings.importExport.instructionsDetail", {
                            path: setup.instructions.path,
                          })
                    }
                    info={t("settings.importExport.instructionsInfo")}
                    checked={setup.instructions.imported || instructions}
                    disabled={setup.instructions.imported}
                    onChecked={setInstructions}
                  />
                ) : null}
                {setup && setup.mcpServers.length > 0 ? (
                  <ItemRow
                    tile={true}
                    icon={
                      <HugeiconsIcon
                        icon={McpServerIcon}
                        strokeWidth={1.75}
                        className="size-5"
                      />
                    }
                    title={t("settings.importExport.mcpServers", {
                      count: setup.mcpServers.length,
                    })}
                    detail={setup.mcpServers.map((s) => s.name).join(", ")}
                    info={t("settings.importExport.mcpServersInfo")}
                    checked={allOf(newServers.map((s) => servers.has(s.name)))}
                    disabled={newServers.length === 0}
                    onChecked={setAllServers}
                    expanded={expanded.has("mcp")}
                    onToggleExpanded={() => toggleExpanded("mcp")}
                  >
                    {setup.mcpServers.map((server) => (
                      <div
                        key={server.name}
                        className="flex items-center gap-3 py-1.5 pr-5 pl-23 text-sm"
                      >
                        <span className="min-w-0 flex-1">
                          <span className="block truncate">{server.name}</span>
                          <span className="block truncate font-mono text-xs text-muted-foreground">
                            {server.added
                              ? t("settings.importExport.mcpAlready")
                              : server.address}
                          </span>
                        </span>
                        <Checkbox
                          aria-label={server.name}
                          checked={server.added || servers.has(server.name)}
                          disabled={server.added}
                          onCheckedChange={(on) =>
                            setServer(server.name, on === true)
                          }
                        />
                      </div>
                    ))}
                  </ItemRow>
                ) : null}
              </ItemRow>
            ) : null}
            {projectRows.length > 0 ? (
              <ItemRow
                icon={
                  <HugeiconsIcon
                    icon={ProjectIcon}
                    strokeWidth={1.75}
                    className="size-5"
                  />
                }
                title={t("settings.importExport.projects", {
                  count: folders.length || projectRows.length,
                })}
                detail={t("settings.importExport.projectsDetail")}
                info={t("settings.importExport.projectsInfo")}
                checked={allOf(listed.map((p) => !excluded.has(p.key)))}
                onChecked={(on) =>
                  setExcluded(
                    on ? new Set() : new Set(listed.map((p) => p.key)),
                  )
                }
                expanded={expanded.has("projects")}
                onToggleExpanded={() => toggleExpanded("projects")}
              >
                {listed.map((project) => (
                  <ItemRow
                    key={project.key}
                    tile={true}
                    icon={
                      <HugeiconsIcon
                        icon={ProjectIcon}
                        strokeWidth={1.75}
                        className="size-5"
                      />
                    }
                    title={
                      project.key
                        ? project.name
                        : t("settings.importExport.recents")
                    }
                    detail={
                      project.chats === 1
                        ? t("settings.importExport.chatCountOne")
                        : t("settings.importExport.chatCount", {
                            count: project.chats,
                          })
                    }
                    checked={!excluded.has(project.key)}
                    onChecked={(on) => setProject(project.key, on)}
                  />
                ))}
              </ItemRow>
            ) : null}
            {mode === "import" && listed.length > 0 ? (
              <ItemRow
                icon={
                  <HugeiconsIcon
                    icon={MessageCircleIcon}
                    strokeWidth={1.75}
                    className="size-5"
                  />
                }
                title={t("settings.importExport.chatSessions", {
                  count: chosenChats,
                })}
                detail={
                  folders.length > 0
                    ? t("settings.importExport.chatSessionsDetail")
                    : t("settings.importExport.chatSessionsRecents")
                }
                info={t("settings.importExport.chatSessionsInfo")}
                checked={chats && chosen.length > 0}
                disabled={chosen.length === 0}
                onChecked={setChats}
              />
            ) : null}
          </fieldset>
        )}
        {error && <p className="text-sm text-destructive">{error}</p>}
        <DialogFooter className="items-center">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={busy}
            onClick={() => onOpenChange(false)}
          >
            {t("common.cancel")}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={busy || loading || !importsAnything}
            onClick={() => void confirm()}
          >
            {busy && <Spinner className="size-3.5 mr-1.5" />}
            {mode === "import"
              ? busy
                ? t("settings.chat.importingAction")
                : t("settings.importExport.importToUnsloth")
              : t("settings.importExport.saveSelection")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
