// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { usePlatformStore } from "@/config/env";
import { useIsAccountOwner } from "@/features/auth";
import {
  BulkExportItems,
  CHAT_IMPORT_ACCEPT,
  type FineTuneFormat,
  type ImportSource,
  bulkExportConversationsByScope,
  countAllChats,
  downloadChatExport,
  exportFineTuneJsonl,
  fileImportSource,
  importConversationsFromSource,
  nativeImportSource,
  notifyChatProjectsUpdated,
} from "@/features/chat";
import { useLocale, useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import {
  type ImportBatchItem,
  fileBatch,
  importChatBatch,
} from "@/features/chat/utils/import-batch";
import {
  isDownloadCancelled,
  openNativeChatImportBatchFile,
  pickNativeChatImportBatch,
  releaseNativeChatImportBatch,
} from "@/lib/native-files";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import {
  DashboardSquare01Icon,
  File01Icon,
  FileImportIcon,
  Folder01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  EXTERNAL_IMPORT_LABELS,
  EXTERNAL_IMPORT_SOURCES,
  type ExternalImportChoice,
  type ExternalImportOverview,
  type ExternalImportResult,
  type ExternalImportSource,
  type ExternalImportStatus,
  OTHER_IMPORT_SOURCES,
  type OtherImportSource,
  PRIMARY_IMPORT_SOURCES,
  importExternalChats,
  loadExternalImportOverview,
  loadExternalImportStatus,
  saveExternalImportSelection,
  saveExternalImportSettings,
} from "../api/external-import";
import { AgentIcon } from "../components/agent-command-block";
import { relative } from "../components/api-key-row";
import { ExportSelectDialog } from "../components/export-select-dialog";
import { ImportReviewDialog } from "../components/import-review-dialog";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";
import { UnslothImportDialog } from "../components/unsloth-import-dialog";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import {
  type FineTuneAction,
  useSettingsPanelPrefsStore,
} from "../stores/settings-panel-prefs-store";

// Display order, and the guard against a persisted action this build dropped.
const FINE_TUNE_ACTIONS: FineTuneAction[] = ["export", "train", "recipes"];

const SOURCE_ICONS: Record<
  ExternalImportSource,
  Parameters<typeof AgentIcon>[0]
> = {
  claude: { logo: "anthropic" },
  codex: { logo: "openai" },
  cursor: { mark: "C", color: "#26251e" },
  opencode: {
    icon: "opencode-light.svg",
    darkIcon: "opencode-dark.svg",
    compact: true,
  },
  dsh: { logo: "deepseek" },
  lmstudio: {
    icon: "lmstudio-light.svg",
    darkIcon: "lmstudio-dark.svg",
    compact: true,
  },
  ollama: { logo: "ollama" },
  jan: { icon: "jan.png" },
  pi: { icon: "pi-light.svg", darkIcon: "pi-dark.svg", compact: true },
  gemini: { logo: "gemini" },
  hermes: { icon: "hermes.png" },
};

function SourceLogo({ source }: { source: ExternalImportSource }) {
  return <AgentIcon {...SOURCE_ICONS[source]} />;
}

function AppTile({ children }: { children: ReactNode }) {
  return (
    <span className="flex size-10 shrink-0 items-center justify-center rounded-xl border border-border/60 bg-muted/60 [&>span]:size-6 [&_img]:size-6">
      {children}
    </span>
  );
}

export function ImportExportTab() {
  const t = useT();
  const locale = useLocale();
  const isOwner = useIsAccountOwner();
  const navigate = useNavigate();
  const [count, setCount] = useState<number | null>(null);
  const [overview, setOverview] = useState<ExternalImportOverview | null>(null);
  const [externalStatus, setExternalStatus] = useState<
    Partial<Record<ExternalImportSource, ExternalImportStatus>>
  >({});
  const [externalImporting, setExternalImporting] =
    useState<ExternalImportSource | null>(null);
  const [otherChoice, setOtherChoice] = useState<OtherImportSource | null>(
    null,
  );
  const [reviewSource, setReviewSource] = useState<ExternalImportSource | null>(
    null,
  );
  const [customizeOpen, setCustomizeOpen] = useState(false);
  const [exportSelectOpen, setExportSelectOpen] = useState(false);
  const [unslothImportOpen, setUnslothImportOpen] = useState(false);
  const [savingSync, setSavingSync] = useState(false);
  const [importing, setImporting] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [fineTuneExporting, setFineTuneExporting] = useState(false);
  const [openingRecipe, setOpeningRecipe] = useState(false);
  const [loadingTraining, setLoadingTraining] = useState(false);
  const importInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  // Hosts that cannot train redirect /studio, so a Train-tab load would strand the user.
  const trainUnavailable = usePlatformStore(
    (s) => s.isTrainUnavailable() && !s.capabilitiesUnknown(),
  );
  const storedFineTuneAction = useSettingsPanelPrefsStore(
    (s) => s.fineTuneAction,
  );
  const setFineTuneAction = useSettingsPanelPrefsStore(
    (s) => s.setFineTuneAction,
  );
  const restoredAction = FINE_TUNE_ACTIONS.includes(storedFineTuneAction)
    ? storedFineTuneAction
    : "export";
  // derived, not corrected: a stored "train" returns when Train becomes available.
  const fineTuneAction =
    trainUnavailable && restoredAction === "train" ? "export" : restoredAction;
  const fineTuneFormat: FineTuneFormat = "openai";

  const refreshCount = useCallback(
    () => countAllChats().then(setCount, () => undefined),
    [],
  );
  const refreshOverview = useCallback(
    () => loadExternalImportOverview().then(setOverview, () => undefined),
    [],
  );
  const refreshExternalStatus = useCallback(
    (source: ExternalImportSource) =>
      loadExternalImportStatus(source)
        .catch(() => null)
        .then((status) =>
          setExternalStatus((prev) => ({
            ...prev,
            [source]: status?.available ? status : undefined,
          })),
        ),
    [],
  );

  useEffect(() => {
    void refreshCount();
    if (!isOwner) return;
    void refreshOverview();
    for (const source of EXTERNAL_IMPORT_SOURCES)
      void refreshExternalStatus(source);
  }, [isOwner, refreshCount, refreshOverview, refreshExternalStatus]);

  const announceImport = async (
    result: ExternalImportResult,
    source: string,
    chats = true,
  ) => {
    notifyChatProjectsUpdated();
    void refreshCount();
    void refreshOverview();
    const vars = { source };
    const setupNote = [
      result.instructionsAdded && t("settings.importExport.addedInstructions"),
      result.mcpServersAdded > 0 &&
        t("settings.importExport.addedMcpServers", {
          count: result.mcpServersAdded,
        }),
    ]
      .filter(Boolean)
      .join(" ");
    if (result.warnings.length > 0) {
      const title = chats
        ? "settings.chat.importedSourcePartial"
        : setupNote
          ? "settings.importExport.setupImported"
          : "settings.chat.importFailed";
      toast.warning(t(title, vars), {
        description: [setupNote, ...result.warnings].filter(Boolean).join("\n"),
      });
    } else if (result.newChats === 0 && result.messages === 0 && setupNote) {
      toast.success(t("settings.importExport.setupImported", vars), {
        description: setupNote,
      });
    } else if (result.newChats === 0) {
      toast.success(
        result.messages > 0
          ? t("settings.chat.sourceUpdated", {
              ...vars,
              count: result.messages,
            })
          : t("settings.chat.sourceUpToDate", vars),
      );
    } else {
      toast.success(
        result.newChats === 1
          ? t("settings.chat.importedSourceOneChat", vars)
          : t("settings.chat.importedSourceChatCount", {
              ...vars,
              count: result.newChats,
            }),
        setupNote ? { description: setupNote } : undefined,
      );
    }
  };

  const handleExternalImport = async (
    source: ExternalImportSource,
    choice: ExternalImportChoice,
  ) => {
    setExternalImporting(source);
    try {
      const result = await importExternalChats(source, choice);
      void refreshExternalStatus(source);
      await announceImport(
        result,
        EXTERNAL_IMPORT_LABELS[source],
        choice.chats,
      );
    } finally {
      setExternalImporting(null);
    }
  };

  const handleAutoSync = async (autoSync: boolean) => {
    setSavingSync(true);
    try {
      setOverview(await saveExternalImportSettings({ autoSync }));
    } catch (error) {
      toast.error(t("settings.importExport.syncSaveFailed"), {
        description: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setSavingSync(false);
    }
  };

  const handleImport = async (source: ImportSource) => {
    setImporting(true);
    const toastId = toast.loading(
      t("settings.chat.importingChats", { count: 0, percent: 0 }),
    );
    try {
      const { imported, failed } = await importConversationsFromSource(
        source,
        // No destination picker here, so a backup keeps its own projects.
        undefined,
        {
          onProgress: ({ imported: done, bytesRead, totalBytes }) => {
            const percent = totalBytes
              ? Math.min(100, Math.round((bytesRead / totalBytes) * 100))
              : 0;
            toast.loading(
              t("settings.chat.importingChats", { count: done, percent }),
              {
                id: toastId,
              },
            );
          },
        },
      );
      if (imported === 0 && failed === 0) {
        toast.info(t("settings.chat.importNoConversations"), { id: toastId });
        return;
      }
      if (imported === 0) {
        toast.error(t("settings.chat.importFailed"), {
          id: toastId,
          description: t("settings.chat.importedChatCountPartial", {
            count: 0,
            failed,
          }),
        });
        return;
      }
      toast.success(
        failed > 0
          ? t("settings.chat.importedChatCountPartial", {
              count: imported,
              failed,
            })
          : imported === 1
            ? t("settings.chat.importedOneChat")
            : t("settings.chat.importedChatCount", { count: imported }),
        { id: toastId },
      );
    } catch (error) {
      toast.error(t("settings.chat.importFailed"), {
        id: toastId,
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setImporting(false);
      // Chats saved before a failed read still changed the count.
      void refreshCount();
    }
  };

  const handleImportBatch = async (
    items: ImportBatchItem[],
    release?: () => Promise<void>,
  ) => {
    if (items.length === 0) {
      toast.info(t("settings.importExport.batchNothing"));
      return;
    }
    if (items.length === 1) {
      try {
        await handleImport(await items[0].open());
      } finally {
        await release?.().catch(() => undefined);
      }
      return;
    }
    setImporting(true);
    const toastId = toast.loading(
      t("settings.importExport.batchProgress", {
        file: 1,
        files: items.length,
        count: 0,
      }),
    );
    try {
      const result = await importChatBatch(
        items,
        undefined,
        ({ file, files, imported }) =>
          toast.loading(
            t("settings.importExport.batchProgress", {
              file,
              files,
              count: imported,
            }),
            { id: toastId },
          ),
      );
      const skipped = result.empty + result.unreadable.length;
      const details = [
        result.failed > 0 &&
          t(
            result.failed === 1
              ? "settings.importExport.batchFailedChatsOne"
              : "settings.importExport.batchFailedChats",
            {
              count: result.failed,
            },
          ),
        result.empty > 0 &&
          t(
            result.empty === 1
              ? "settings.importExport.batchEmptyFilesOne"
              : "settings.importExport.batchEmptyFiles",
            { count: result.empty },
          ),
        result.unreadable.length > 0 &&
          t(
            result.unreadable.length === 1
              ? "settings.importExport.batchUnreadableOne"
              : "settings.importExport.batchUnreadable",
            {
              count: result.unreadable.length,
              names: result.unreadable.slice(0, 3).join(", "),
            },
          ),
        result.partial.length > 0 &&
          t(
            result.partial.length === 1
              ? "settings.importExport.batchPartialOne"
              : "settings.importExport.batchPartial",
            {
              count: result.partial.length,
              names: result.partial.slice(0, 3).join(", "),
            },
          ),
      ]
        .filter(Boolean)
        .join(" ");
      if (result.imported === 0) {
        (skipped === result.files && result.unreadable.length === 0
          ? toast.info
          : toast.error)(t("settings.importExport.batchNone"), {
          id: toastId,
          description: details || undefined,
        });
        return;
      }
      toast.success(
        t("settings.importExport.batchDone", {
          count: result.imported,
          files: result.files - skipped,
        }),
        { id: toastId, description: details || undefined },
      );
    } finally {
      setImporting(false);
      await release?.().catch(() => undefined);
      void refreshCount();
    }
  };

  const handlePickBatch = async (folder: boolean) => {
    if (!isTauri) {
      (folder ? folderInputRef : importInputRef).current?.click();
      return;
    }
    try {
      const batch = await pickNativeChatImportBatch(folder);
      if (!batch) return;
      await handleImportBatch(
        batch.files.map((file, index) => ({
          name: file.name,
          open: async () =>
            nativeImportSource(
              await openNativeChatImportBatchFile(batch.token, index),
            ),
        })),
        () => releaseNativeChatImportBatch(batch.token),
      );
    } catch (error) {
      toast.error(t("settings.chat.importFailed"), {
        description: error instanceof Error ? error.message : String(error),
      });
    }
  };

  const handleExport = async () => {
    setExporting(true);
    try {
      await downloadChatExport();
    } catch (error) {
      if (!isDownloadCancelled(error)) {
        toast.error(t("settings.data.exportFailed"), {
          description: error instanceof Error ? error.message : String(error),
        });
      }
    } finally {
      setExporting(false);
    }
  };

  const handleFineTuneExport = async () => {
    setFineTuneExporting(true);
    try {
      await exportFineTuneJsonl(fineTuneFormat);
    } catch (error) {
      if (!isDownloadCancelled(error)) {
        toast.error(t("settings.data.fineTuneExportFailed"), {
          description: error instanceof Error ? error.message : undefined,
        });
      }
    } finally {
      setFineTuneExporting(false);
    }
  };

  const handleOpenInRecipes = async () => {
    setOpeningRecipe(true);
    try {
      const { createFineTuneRecipeFromChats } = await import(
        "../components/finetune-recipe"
      );
      const recipeId = await createFineTuneRecipeFromChats(fineTuneFormat);
      if (!recipeId) return;
      useSettingsDialogStore.getState().closeDialog();
      void navigate({ to: "/data-recipes/$recipeId", params: { recipeId } });
    } catch (error) {
      toast.error(t("settings.data.fineTuneRecipeFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setOpeningRecipe(false);
    }
  };

  const handleUseInTraining = async () => {
    setLoadingTraining(true);
    try {
      // Deferred so Recipe Studio stays out of the startup bundle; the training store is eager anyway.
      const { loadFineTuneDatasetInTrainTab } = await import(
        "../components/finetune-recipe"
      );
      const loaded = await loadFineTuneDatasetInTrainTab(fineTuneFormat);
      if (!loaded) return;
      useSettingsDialogStore.getState().closeDialog();
      void navigate({ to: "/studio" });
    } catch (error) {
      toast.error(t("settings.data.fineTuneTrainFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setLoadingTraining(false);
    }
  };

  const fineTuneActionLabels = {
    train: t("settings.data.fineTuneTrainAction"),
    recipes: t("settings.data.fineTuneOpenRecipesAction"),
    export: t("settings.data.fineTuneExportAction"),
  } as const;
  const fineTuneBusy = loadingTraining || openingRecipe || fineTuneExporting;
  const runFineTuneAction = () => {
    if (fineTuneAction === "train") {
      if (trainUnavailable) return;
      void handleUseInTraining();
    } else if (fineTuneAction === "recipes") void handleOpenInRecipes();
    else void handleFineTuneExport();
  };

  const states = overview?.sources ?? {};
  const importedSources = EXTERNAL_IMPORT_SOURCES.filter(
    (s) => states[s]?.lastImportedAt,
  );
  const excludedBySource = Object.fromEntries(
    EXTERNAL_IMPORT_SOURCES.map((s) => [s, states[s]?.excluded ?? []]),
  );
  const detected = PRIMARY_IMPORT_SOURCES.filter((s) => externalStatus[s]);
  const otherSource: OtherImportSource =
    otherChoice ?? OTHER_IMPORT_SOURCES[0];
  const otherDetected = Boolean(externalStatus[otherSource]);
  const lastImported = (ms: number | null | undefined) =>
    ms ? relative(new Date(ms).toISOString(), t, locale) : null;
  const sourceSummary = (source: ExternalImportSource) => {
    const when = lastImported(states[source]?.lastImportedAt);
    return when
      ? t("settings.importExport.lastImported", { when })
      : t("settings.importExport.reviewFirst");
  };
  const unslothState = states.unsloth;

  return (
    <div className="settings-page">
      <header className="flex flex-col gap-1">
        <h1 className="text-xl font-semibold font-heading">
          {t("settings.importExport.title")}
        </h1>
        <p className="text-xs text-muted-foreground">
          {t("settings.importExport.description")}
        </p>
      </header>

      {isOwner ? (
        <SettingsSection title={t("settings.importExport.syncSection")}>
          <SettingsRow
            label={t("settings.importExport.keepInSync")}
            description={
              overview?.autoSync
                ? t("settings.importExport.syncOn", {
                    minutes: overview.intervalMinutes,
                  })
                : t("settings.importExport.syncPaused")
            }
          >
            <Switch
              aria-label={t("settings.importExport.keepInSync")}
              checked={overview?.autoSync ?? false}
              disabled={overview === null || savingSync}
              onCheckedChange={(on) => void handleAutoSync(on)}
            />
          </SettingsRow>
          <SettingsRow
            label={t("settings.importExport.contentToSync")}
            description={
              importedSources.length > 0
                ? importedSources
                    .map((s) => EXTERNAL_IMPORT_LABELS[s])
                    .join(", ")
                : t("settings.importExport.contentAfterFirstImport")
            }
          >
            <Button
              variant="outline"
              size="sm"
              disabled={importedSources.length === 0}
              onClick={() => setCustomizeOpen(true)}
            >
              {t("settings.importExport.customize")}
            </Button>
          </SettingsRow>
        </SettingsSection>
      ) : null}

      {isOwner ? (
        <SettingsSection
          title={t("settings.importExport.fromAppsSection")}
          description={t("settings.importExport.fromAppsDescription")}
        >
          {detected.map((source) => (
            <SettingsRow
              key={source}
              label={EXTERNAL_IMPORT_LABELS[source]}
              description={sourceSummary(source)}
              icon={
                <AppTile>
                  <SourceLogo source={source} />
                </AppTile>
              }
            >
              <Button
                variant="outline"
                size="sm"
                onClick={() => setReviewSource(source)}
                disabled={externalImporting !== null}
              >
                {externalImporting === source && (
                  <Spinner className="mr-1.5 size-3.5" />
                )}
                {externalImporting === source
                  ? t("settings.chat.importingAction")
                  : t("settings.chat.importChatsAction")}
              </Button>
            </SettingsRow>
          ))}
          <SettingsRow
            label={t("settings.importExport.otherApps")}
            description={
              otherDetected
                ? sourceSummary(otherSource)
                : t("settings.importExport.notFound", {
                    source: EXTERNAL_IMPORT_LABELS[otherSource],
                  })
            }
            icon={
              <AppTile>
                <HugeiconsIcon
                  icon={DashboardSquare01Icon}
                  className="size-5"
                />
              </AppTile>
            }
          >
            <div className="flex items-center gap-2">
              <Select
                value={otherSource}
                onValueChange={(value) =>
                  setOtherChoice(value as OtherImportSource)
                }
              >
                <SelectTrigger
                  size="sm"
                  className="w-48"
                  aria-label={t("settings.importExport.otherApps")}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent align="end">
                  {OTHER_IMPORT_SOURCES.map((source) => (
                    <SelectItem key={source} value={source}>
                      <span className="flex min-w-0 items-center gap-2">
                        <SourceLogo source={source} />
                        <span className="truncate">
                          {EXTERNAL_IMPORT_LABELS[source]}
                        </span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <Button
                variant="outline"
                size="sm"
                onClick={() => setReviewSource(otherSource)}
                disabled={!otherDetected || externalImporting !== null}
              >
                {externalImporting === otherSource && (
                  <Spinner className="mr-1.5 size-3.5" />
                )}
                {externalImporting === otherSource
                  ? t("settings.chat.importingAction")
                  : t("settings.chat.importChatsAction")}
              </Button>
            </div>
          </SettingsRow>
          <SettingsRow
            label={t("settings.importExport.unslothRow")}
            description={
              unslothState?.lastImportedAt
                ? `${unslothState.path ?? ""} · ${t(
                    "settings.importExport.lastImported",
                    {
                      when: lastImported(unslothState.lastImportedAt) ?? "",
                    },
                  )}`
                : t("settings.chat.importFromUnslothDescription")
            }
            icon={
              <AppTile>
                <img
                  src={`${import.meta.env.BASE_URL}circle-logo-small.png`}
                  alt=""
                  aria-hidden={true}
                />
              </AppTile>
            }
          >
            <Button
              variant="outline"
              size="sm"
              onClick={() => setUnslothImportOpen(true)}
              disabled={externalImporting !== null}
            >
              {t("settings.chat.importChatsAction")}
            </Button>
          </SettingsRow>
        </SettingsSection>
      ) : null}

      <SettingsSection title={t("settings.importExport.fromFileSection")}>
        <SettingsRow
          label={t("settings.chat.importChats")}
          description={t("settings.chat.importChatsDescription")}
          icon={
            <AppTile>
              <HugeiconsIcon icon={FileImportIcon} className="size-5" />
            </AppTile>
          }
        >
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <Button
                variant="outline"
                size="sm"
                // A second import would interleave streams and, on desktop, retire the running handle.
                disabled={importing}
              >
                {importing && <Spinner className="size-3.5 mr-1.5" />}
                {t("settings.chat.importChatsAction")}
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-48">
              <DropdownMenuItem onSelect={() => void handlePickBatch(false)}>
                <HugeiconsIcon icon={File01Icon} className="size-4" />
                {t("settings.importExport.importFiles")}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => void handlePickBatch(true)}>
                <HugeiconsIcon icon={Folder01Icon} className="size-4" />
                {t("settings.importExport.importFolder")}
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
          <input
            ref={importInputRef}
            type="file"
            multiple={true}
            accept={CHAT_IMPORT_ACCEPT}
            className="hidden"
            onChange={(e) => {
              const files = [...(e.target.files ?? [])];
              e.target.value = "";
              if (files.length === 1)
                void handleImport(fileImportSource(files[0]));
              else if (files.length > 1)
                void handleImportBatch(fileBatch(files));
            }}
          />
          <input
            ref={(node) => {
              folderInputRef.current = node;
              // Not in React's input typings; the picker then returns every file under the folder.
              node?.setAttribute("webkitdirectory", "");
            }}
            type="file"
            className="hidden"
            onChange={(e) => {
              const files = [...(e.target.files ?? [])];
              e.target.value = "";
              if (files.length > 0) void handleImportBatch(fileBatch(files));
            }}
          />
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("settings.importExport.exportSection")}>
        <SettingsRow
          label={t("settings.chat.exportHistory")}
          description={t("settings.chat.exportHistoryDescription")}
        >
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <Button
                variant="outline"
                size="sm"
                disabled={exporting || count === 0}
              >
                {exporting
                  ? t("settings.chat.exportingAction")
                  : t("settings.chat.exportAction")}
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-56">
              <BulkExportItems
                combinedLead={
                  <DropdownMenuItem onSelect={() => void handleExport()}>
                    JSON
                  </DropdownMenuItem>
                }
                onExport={(fmt, merged) =>
                  void bulkExportConversationsByScope("history", fmt, merged)
                }
              />
            </DropdownMenuContent>
          </DropdownMenu>
        </SettingsRow>
        <SettingsRow
          label={t("settings.importExport.exportChoose")}
          description={t("settings.importExport.exportChooseDescription")}
        >
          <Button
            variant="outline"
            size="sm"
            disabled={count === 0}
            onClick={() => setExportSelectOpen(true)}
          >
            {t("settings.chat.exportConversationsAction")}
          </Button>
          <ExportSelectDialog
            open={exportSelectOpen}
            onOpenChange={setExportSelectOpen}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.data.fineTuneExport")}
          description={t("settings.data.trainingSummary")}
          hint={t("settings.data.fineTuneExportDescription")}
        >
          <div className="flex items-center gap-2">
            <DropdownMenu>
              <DropdownMenuTrigger asChild={true}>
                <Button
                  variant="picker"
                  size="sm"
                  disabled={count === 0}
                  className="w-44 justify-between"
                >
                  <span className="truncate">
                    {fineTuneActionLabels[fineTuneAction]}
                  </span>
                  <HugeiconsIcon
                    icon={ChevronDownStandardIcon}
                    className="size-3.5 shrink-0"
                  />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-56">
                {FINE_TUNE_ACTIONS.map((action) => (
                  <DropdownMenuItem
                    key={action}
                    disabled={action === "train" && trainUnavailable}
                    onSelect={() => setFineTuneAction(action)}
                  >
                    <span className="flex-1">
                      {fineTuneActionLabels[action]}
                    </span>
                    {fineTuneAction === action ? (
                      <HugeiconsIcon icon={Tick02Icon} className="size-4" />
                    ) : null}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
            <Button
              size="icon-sm"
              onClick={runFineTuneAction}
              disabled={fineTuneBusy || count === 0}
              aria-label={t("settings.data.fineTuneRunAction")}
              title={`${t("settings.data.fineTuneRunAction")}: ${fineTuneActionLabels[fineTuneAction]}`}
              className="shrink-0 rounded-full"
            >
              {fineTuneBusy ? (
                <Spinner className="size-4" />
              ) : (
                <HugeiconsIcon
                  icon={ChevronRightStandardIcon}
                  strokeWidth={2.5}
                  className="size-4"
                />
              )}
            </Button>
          </div>
        </SettingsRow>
      </SettingsSection>

      <ImportReviewDialog
        mode="import"
        sources={reviewSource ? [reviewSource] : []}
        excludedBySource={excludedBySource}
        open={reviewSource !== null}
        onOpenChange={(open) => {
          if (!open) setReviewSource(null);
        }}
        onConfirm={handleExternalImport}
      />
      <ImportReviewDialog
        mode="customize"
        sources={importedSources}
        excludedBySource={excludedBySource}
        open={customizeOpen}
        onOpenChange={setCustomizeOpen}
        onConfirm={async (source, { excluded }) => {
          await saveExternalImportSelection(source, excluded);
          await refreshOverview();
          toast.success(
            t("settings.importExport.selectionSaved", {
              source: EXTERNAL_IMPORT_LABELS[source],
            }),
          );
        }}
      />
      <UnslothImportDialog
        open={unslothImportOpen}
        onOpenChange={setUnslothImportOpen}
        onImported={(result) => void announceImport(result, "Unsloth")}
      />
    </div>
  );
}
