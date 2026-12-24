// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Badge } from "@/components/ui/badge";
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
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { GRPO_REASONING_SYSTEM_PROMPT } from "@/config/training";
import {
  MAX_GRPO_REWARDS,
  type RewardPreviewScore,
  type RewardRecord,
  type RuleType,
  canEditReward,
  configuredSystemPrompt,
  deleteReward,
  exportReward,
  formatScore,
  importReward,
  importRewardZip,
  parseRewardWeight,
  previewCell,
  readRewardHead,
  rowWithReference,
  tryItReferenceColumn,
  withAddedRewards,
  withSavedReward,
  withoutDeletedReward,
  summarizeRule,
  useRewardPreview,
  useRlWorkspaceStore,
  useTrainingConfigStore,
} from "@/features/training";
import { type TranslationKey, useT } from "@/i18n";
import { copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { cn } from "@/lib/utils";
import type { GrpoPythonRewardIsolation } from "@/types/training";
import {
  Add01Icon,
  Calculator01Icon,
  Cancel01Icon,
  CodeIcon,
  Copy01Icon,
  Delete02Icon,
  Download01Icon,
  Edit02Icon,
  EqualSignIcon,
  FileImportIcon,
  MoreVerticalIcon,
  PythonIcon,
  RegexIcon,
  RulerIcon,
  Shield01Icon,
  SourceCodeIcon,
  TestTube01Icon,
  TextIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type ReactElement,
  Suspense,
  lazy,
  useEffect,
  useRef,
  useState,
} from "react";
import { useShallow } from "zustand/react/shallow";
import { RL_LIST_CLASS, RL_PANEL_CLASS } from "./rl-panel";

// Same footprint as NewBadge, without the uppercase.
const REWARD_TAG_CLASS = "h-4 px-1.5 text-ui-10 font-medium";
import { RewardExplanationHint } from "./reward-explanation";

// The editor (and js-yaml with it) loads on first open, not with the Train page.
const RewardEditorDialog = lazy(() =>
  import("./reward-editor-dialog").then((m) => ({
    default: m.RewardEditorDialog,
  })),
);

const SAMPLE_COMPLETION =
  "<reasoning>\n48 + 24 = 72\n</reasoning>\n<answer>\n72\n</answer>";
// The template already opens <start_working_out>, so the reply starts inside it.
const REASONING_SAMPLE_COMPLETION =
  "48 + 24 = 72<end_working_out><SOLUTION>72</SOLUTION>";

const SANDBOX_NAME: Record<string, string> = {
  "mxc-processcontainer": "Windows MXC",
  bubblewrap: "bubblewrap",
  "macos-seatbelt": "macOS Seatbelt",
};

const RULE_ICON: Record<RuleType, IconSvgElement> = {
  regex: RegexIcon,
  exact_match: EqualSignIcon,
  numeric: Calculator01Icon,
  json_schema: CodeIcon,
  length: RulerIcon,
};

function RewardSummaryLine({
  record,
  loaded,
}: {
  record: RewardRecord | undefined;
  loaded: boolean;
}): ReactElement | null {
  const t = useT();
  if (!record) {
    return loaded ? (
      <span className="text-destructive">{t("rl.rewards.invalid")}</span>
    ) : null;
  }
  if (record.kind === "python") {
    return (
      <span title={record.description}>
        <span className="font-mono">
          {t("rl.rewards.summary.python", { entry: record.entry ?? "reward" })}
        </span>
        {record.description && (
          <span className="text-muted-foreground/70">
            {" · "}
            {record.description}
          </span>
        )}
      </span>
    );
  }
  const summary = summarizeRule(record.rule);
  if (!summary.type) {
    return <span>{record.description}</span>;
  }
  return (
    <span title={record.description}>
      {t(`rl.rewards.summary.${summary.key}` as TranslationKey, summary.params)}
      <span className="text-muted-foreground/60"> → </span>
      <span className="font-medium text-foreground/80">{summary.score}</span>
      {summary.otherwise && (
        <span>
          {" · "}
          {t("rl.rewards.summary.otherwise", { score: summary.otherwise })}
        </span>
      )}
    </span>
  );
}

const SCORE_CHIP_CLASS =
  "inline-flex h-5 w-14 items-center justify-center rounded-md px-1.5 text-ui-11";

function ScoreChip({
  value,
  error,
}: {
  value: number | null | undefined;
  error?: string | null;
}): ReactElement {
  const t = useT();
  if (error) {
    return (
      <span
        title={error}
        className={cn(
          SCORE_CHIP_CLASS,
          "bg-rose-100 text-rose-700 dark:bg-rose-950/50 dark:text-rose-300",
        )}
      >
        {t("rl.rewards.scoreError")}
      </span>
    );
  }
  if (value === undefined) {
    return <span className="w-14" />;
  }
  if (value === null) {
    return (
      <span className={cn(SCORE_CHIP_CLASS, "bg-muted text-muted-foreground")}>
        {t("rl.rewards.scoreNone")}
      </span>
    );
  }
  return (
    <span
      dir="ltr"
      className={cn(
        SCORE_CHIP_CLASS,
        "font-mono",
        value > 0
          ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300"
          : value < 0
            ? "bg-rose-100 text-rose-700 dark:bg-rose-950/50 dark:text-rose-300"
            : "bg-muted text-muted-foreground",
      )}
    >
      {value > 0 ? "+" : ""}
      {value.toFixed(2)}
    </span>
  );
}

function ImportRewardDialog({
  open,
  onOpenChange,
  onImported,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onImported: (records: RewardRecord[]) => void;
}): ReactElement {
  const t = useT();
  const [markdown, setMarkdown] = useState("");
  const [zip, setZip] = useState<File | null>(null);
  const [overwrite, setOverwrite] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const head = zip ? null : readRewardHead(markdown);
  const isPython = head?.kind === "python";

  const submit = async () => {
    if (!zip && !markdown.trim()) {
      setError(t("rl.rewards.importEmpty"));
      return;
    }
    try {
      onImported(
        zip
          ? await importRewardZip(zip, overwrite)
          : [await importReward(markdown, overwrite)],
      );
      setMarkdown("");
      setZip(null);
      setOverwrite(false);
      setError(null);
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{t("rl.rewards.importTitle")}</DialogTitle>
          <DialogDescription>
            {t("rl.rewards.importDescription")}
          </DialogDescription>
        </DialogHeader>
        <div className="flex items-center gap-2">
          <Button
            type="button"
            size="sm"
            variant="outline"
            onClick={() => fileInput.current?.click()}
          >
            <HugeiconsIcon icon={FileImportIcon} className="size-3.5" />
            {t("rl.rewards.importFile")}
          </Button>
          <span className="text-ui-11p5 text-muted-foreground">
            {t("rl.rewards.importOrPaste")}
          </span>
          <input
            ref={fileInput}
            type="file"
            accept=".md,.zip,text/markdown,text/plain,application/zip"
            className="hidden"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (file) {
                const isZip = file.name.toLowerCase().endsWith(".zip");
                setZip(isZip ? file : null);
                setMarkdown(isZip ? "" : await file.text());
                setError(null);
              }
              e.target.value = "";
            }}
          />
        </div>
        <Textarea
          rows={9}
          className="max-h-[40vh] font-mono text-xs"
          value={zip ? zip.name : markdown}
          readOnly={zip !== null}
          placeholder={
            "---\nname: my-reward\nkind: rule\ndescription: ...\n---\ntype: regex\n..."
          }
          onChange={(e) => {
            setMarkdown(e.target.value);
            setError(null);
          }}
        />
        {head?.name && (
          <div className="flex items-start gap-2 rounded-lg border border-border/70 px-3 py-2 text-xs">
            <HugeiconsIcon
              icon={isPython ? PythonIcon : TextIcon}
              className="mt-0.5 size-3.5 shrink-0 text-muted-foreground"
            />
            <div className="min-w-0">
              <p className="font-medium text-foreground">
                {head.name}
                <Badge
                  variant="secondary"
                  className={cn("ml-2", REWARD_TAG_CLASS)}
                >
                  {head.kind === "python"
                    ? t("rl.rewards.kindPython")
                    : t("rl.rewards.kindRule")}
                </Badge>
              </p>
              {head.description && (
                <p className="text-ui-11p5 text-muted-foreground">
                  {head.description}
                </p>
              )}
            </div>
          </div>
        )}
        {isPython && (
          <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-700 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-300">
            <HugeiconsIcon
              icon={Shield01Icon}
              className="mt-0.5 size-3.5 shrink-0"
            />
            <p>{t("rl.rewards.importPython")}</p>
          </div>
        )}
        <div className="flex items-center gap-2">
          <Checkbox
            id="reward-import-overwrite"
            checked={overwrite}
            onCheckedChange={(v) => setOverwrite(v === true)}
          />
          <Label
            htmlFor="reward-import-overwrite"
            className="text-xs font-normal text-muted-foreground"
          >
            {t("rl.rewards.overwrite")}
          </Label>
        </div>
        {error && <p className="text-ui-11p5 text-destructive">{error}</p>}
        <DialogFooter>
          <Button type="button" onClick={submit}>
            {t("rl.rewards.importAction")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function CodeDialog({
  record,
  onOpenChange,
}: {
  record: RewardRecord | null;
  onOpenChange: (open: boolean) => void;
}): ReactElement {
  const t = useT();
  return (
    <Dialog open={record !== null} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>
            {t("rl.rewards.codeTitle", { name: record?.name ?? "" })}
          </DialogTitle>
          <DialogDescription>
            {t("rl.rewards.codeDescription")}
          </DialogDescription>
        </DialogHeader>
        <pre className="max-h-[60vh] overflow-auto rounded-xl border border-border/70 bg-muted/20 p-4 font-mono text-ui-11p5 leading-ui-17">
          {record?.code}
        </pre>
      </DialogContent>
    </Dialog>
  );
}

export function RewardsSection(): ReactElement {
  const t = useT();
  const {
    rewards,
    setRewards,
    mapping,
    reasoning,
    grpoSystemPrompt,
    isolationMode,
    setIsolationMode,
  } = useTrainingConfigStore(
    useShallow((s) => ({
      reasoning: s.grpoReasoningFormat,
      rewards: s.grpoRewards,
      setRewards: s.setGrpoRewards,
      mapping: s.rlRoleMapping,
      grpoSystemPrompt: s.grpoSystemPrompt,
      isolationMode: s.grpoPythonRewardIsolation,
      setIsolationMode: s.setGrpoPythonRewardIsolation,
    })),
  );
  const { library, libraryLoaded, libraryError, refreshLibrary, previewRow } =
    useRlWorkspaceStore(
      useShallow((s) => ({
        library: s.library,
        libraryLoaded: s.libraryLoaded,
        libraryError: s.libraryError,
        refreshLibrary: s.refreshLibrary,
        previewRow: s.previewRow,
      })),
    );
  const [actionError, setActionError] = useState<string | null>(null);
  const [importOpen, setImportOpen] = useState(false);
  // null: closed; undefined record: a new reward.
  const [editor, setEditor] = useState<{ record?: RewardRecord } | null>(null);
  const [copied, setCopied] = useState<string | null>(null);
  const [completion, setCompletion] = useState(
    reasoning ? REASONING_SAMPLE_COMPLETION : SAMPLE_COMPLETION,
  );
  useEffect(() => {
    // Follow the format switch unless the sample was edited.
    setCompletion((prev) =>
      prev === SAMPLE_COMPLETION || prev === REASONING_SAMPLE_COMPLETION
        ? reasoning
          ? REASONING_SAMPLE_COMPLETION
          : SAMPLE_COMPLETION
        : prev,
    );
  }, [reasoning]);
  const [referenceEdit, setReferenceEdit] = useState<string | null>(null);
  const [codeFor, setCodeFor] = useState<RewardRecord | null>(null);

  useEffect(() => {
    refreshLibrary();
  }, [refreshLibrary]);

  const active = library.filter((r) => !r.shadowed);
  const byName = new Map(active.map((r) => [r.name, r]));

  const answerColumn = Object.entries(mapping).find(
    ([, role]) => role === "answer",
  )?.[0];
  // The column the first selected reward compares against, as the backend scores the raw row.
  const referenceColumn = tryItReferenceColumn(
    rewards.map((r) => byName.get(r.name)?.rule?.compare_to),
    answerColumn,
    previewRow,
  );
  const rowReference = referenceColumn
    ? previewCell(previewRow?.[referenceColumn])
    : "";
  const reference =
    referenceEdit ?? (referenceColumn && previewRow ? rowReference : "72");
  const selectedNames = new Set(rewards.map((r) => r.name));
  const addable = active.filter((r) => r.valid && !selectedNames.has(r.name));

  const atLimit = rewards.length >= MAX_GRPO_REWARDS;
  const setWeight = (name: string, weight: number) =>
    setRewards(rewards.map((r) => (r.name === name ? { ...r, weight } : r)));

  // Each reward compares against its own compare_to column, as in training; an edit replaces them all.
  const referenceFor = (column: string) => {
    // With no row, or an edit, that reference stands in for every column, as the backend scores it.
    if (referenceEdit !== null || !previewRow) return reference;
    const source = column === "answer" ? answerColumn : column;
    return source ? previewCell(previewRow[source]) : "";
  };
  // The raw row, the run's role mapping and system prompt: the backend builds each reward's
  // inputs with training's own row conversion. An edited reference replaces the answer cell
  // and every compare_to column the selected rewards read; with no row it stands in for all
  // of them. An edit or overwrite keeps the selection but changes the rule or code, so the
  // scores rerun.
  const preview = useRewardPreview(
    {
      rewards,
      reference: previewRow ? referenceEdit : reference || null,
      row:
        previewRow &&
        rowWithReference(
          previewRow,
          referenceEdit,
          rewards.map((r) => byName.get(r.name)?.rule?.compare_to),
        ),
      mapping,
      // An empty prompt can survive turning the reasoning format on; training adds its prompt.
      systemPrompt: configuredSystemPrompt(
        grpoSystemPrompt,
        reasoning,
        GRPO_REASONING_SYSTEM_PROMPT,
      ),
      pythonRewardIsolation: isolationMode,
    },
    completion,
    JSON.stringify(
      rewards.map((r) => {
        const entry = byName.get(r.name);
        return entry
          ? [entry.rule ?? null, entry.entry ?? null, entry.code ?? null]
          : null;
      }),
    ),
  );
  const scoreOf = new Map<string, RewardPreviewScore>(
    preview.result?.scores.map((score) => [score.name, score]),
  );

  const addToRun = (names: string[]) => {
    // Read now, not when the request started: edits made meanwhile must survive.
    const current = useTrainingConfigStore.getState().grpoRewards;
    setRewards(withAddedRewards(current, names, MAX_GRPO_REWARDS));
  };

  const exportSelected = async () => {
    try {
      const files = await Promise.all(
        rewards.map(async (r) => [r.name, await exportReward(r.name)] as const),
      );
      if (files.length === 1) {
        await downloadFile(files[0][1], "REWARD.md", "text/markdown");
        return;
      }
      const { strToU8, zipSync } = await import("fflate");
      const zip = zipSync(
        Object.fromEntries(
          files.map(([name, md]) => [`${name}/REWARD.md`, strToU8(md)]),
        ),
      );
      await downloadFile(zip, "rewards.zip", "application/zip");
    } catch (err) {
      if (!isDownloadCancelled(err)) {
        setActionError(err instanceof Error ? err.message : String(err));
      }
    }
  };

  const copyReward = async (name: string) => {
    let exportError: string | undefined;
    const written = await copyToClipboardFrom(() =>
      exportReward(name).catch((err: unknown) => {
        exportError = err instanceof Error ? err.message : String(err);
        throw err;
      }),
    );
    if (!written) {
      setActionError(exportError ?? t("linkMenu.copyFailed"));
      return;
    }
    setCopied(name);
    window.setTimeout(() => setCopied(null), 1500);
  };

  const removeFromLibrary = async (name: string) => {
    try {
      // Read before deleting: a user reward hides a bundled one of the same name.
      const before = useRlWorkspaceStore.getState().library;
      await deleteReward(name);
      // The selection may have changed while the request ran: filter the latest one.
      setRewards(
        withoutDeletedReward(
          useTrainingConfigStore.getState().grpoRewards,
          name,
          before,
        ),
      );
      await refreshLibrary();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    }
  };

  const loadError = actionError ?? libraryError;
  const usesPython = rewards.some((r) => byName.get(r.name)?.kind === "python");
  // The sandbox refusal is the same for every Python reward: say it once.
  const isolation = preview.result?.isolation ?? null;
  // A Python reward that could not score; the others keep theirs.
  const previewErrors: Record<string, string> = Object.fromEntries(
    (preview.result?.scores ?? []).flatMap((s) =>
      s.error ? [[s.name, s.error]] : [],
    ),
  );
  const errorTexts = Object.entries(previewErrors).reduce<string[]>(
    (out, [name, text]) => {
      const shared = Object.values(previewErrors).filter((e) => e === text);
      const line = shared.length > 1 ? text : `${name}: ${text}`;
      return out.includes(line) ? out : [...out, line];
    },
    [],
  );

  return (
    <div className="flex flex-col gap-4">
      {loadError && (
        <p className="text-ui-11p5 text-destructive">
          {t("rl.rewards.loadError", { error: loadError })}
        </p>
      )}

      {rewards.length === 0 && (
        <p className="text-ui-11p5 text-amber-700 dark:text-amber-300">
          {t("rl.rewards.empty")}
        </p>
      )}
      <div className={cn(RL_LIST_CLASS, rewards.length === 0 && "hidden")}>
        {rewards.map((selection) => {
          const record = byName.get(selection.name);
          const type = summarizeRule(record?.rule).type;
          const scored = scoreOf.get(selection.name);
          const isPython = record?.kind === "python";
          return (
            <div
              key={selection.name}
              className="grid grid-cols-[auto_minmax(0,1fr)_auto_auto_auto] items-center gap-3 px-4 py-3"
            >
              <span className="flex size-8 items-center justify-center rounded-lg bg-muted/70 text-muted-foreground">
                <HugeiconsIcon
                  icon={
                    isPython ? PythonIcon : type ? RULE_ICON[type] : TextIcon
                  }
                  className="size-4"
                />
              </span>
              <div className="min-w-0">
                <p className="flex items-center gap-2 text-xs font-medium text-foreground">
                  <span className="truncate">{selection.name}</span>
                  <Badge
                    variant={record?.source === "user" ? "accent" : "secondary"}
                    className={REWARD_TAG_CLASS}
                  >
                    {record?.source === "user"
                      ? t("rl.rewards.user")
                      : t("rl.rewards.bundled")}
                  </Badge>
                  {isPython && (
                    <Badge variant="outline" className={REWARD_TAG_CLASS}>
                      {t("rl.rewards.python")}
                    </Badge>
                  )}
                </p>
                <p className="truncate text-ui-11p5 text-muted-foreground/85">
                  <RewardSummaryLine record={record} loaded={libraryLoaded} />
                </p>
              </div>
              <div className="flex items-center gap-1 text-ui-11 text-muted-foreground">
                ×
                <Input
                  type="number"
                  step={0.5}
                  min={-10}
                  max={10}
                  aria-label={t("rl.rewards.weight")}
                  className="h-8 w-16 px-2 text-center font-mono text-xs"
                  value={selection.weight}
                  onChange={(e) => {
                    // A cleared field keeps the weight: Number("") would switch the reward off.
                    const n = parseRewardWeight(e.target.value);
                    if (n !== null) {
                      setWeight(selection.name, n);
                    }
                  }}
                />
              </div>
              <span className="flex items-center gap-1">
                <ScoreChip value={scored?.weighted} error={scored?.error} />
                {scored?.explanation ? (
                  <RewardExplanationHint explanation={scored.explanation} />
                ) : (
                  <span className="w-3.5" />
                )}
              </span>
              <DropdownMenu>
                <DropdownMenuTrigger asChild={true}>
                  <Button
                    type="button"
                    size="icon-xs"
                    variant="ghost"
                    aria-label={t("rl.rewards.more", { name: selection.name })}
                  >
                    <HugeiconsIcon
                      icon={MoreVerticalIcon}
                      className="size-3.5"
                    />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                  {canEditReward(record) && (
                    <DropdownMenuItem onSelect={() => setEditor({ record })}>
                      <HugeiconsIcon icon={Edit02Icon} className="size-3.5" />
                      {record?.source === "user"
                        ? t("rl.rewards.edit")
                        : t("rl.rewardEditor.copyTitle")}
                    </DropdownMenuItem>
                  )}
                  {isPython && record && (
                    <DropdownMenuItem onSelect={() => setCodeFor(record)}>
                      <HugeiconsIcon
                        icon={SourceCodeIcon}
                        className="size-3.5"
                      />
                      {t("rl.rewards.viewCode")}
                    </DropdownMenuItem>
                  )}
                  <DropdownMenuItem onSelect={() => copyReward(selection.name)}>
                    <HugeiconsIcon icon={Copy01Icon} className="size-3.5" />
                    {copied === selection.name
                      ? t("rl.rewards.copied")
                      : t("rl.rewards.export")}
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    onSelect={() =>
                      setRewards(
                        rewards.filter((r) => r.name !== selection.name),
                      )
                    }
                  >
                    <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
                    {t("rl.rewards.removeFromRun")}
                  </DropdownMenuItem>
                  {record?.source === "user" && (
                    <>
                      <DropdownMenuSeparator />
                      <DropdownMenuItem
                        variant="destructive"
                        onSelect={() => removeFromLibrary(selection.name)}
                      >
                        <HugeiconsIcon
                          icon={Delete02Icon}
                          className="size-3.5"
                        />
                        {t("rl.rewards.delete")}
                      </DropdownMenuItem>
                    </>
                  )}
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <Select
          value=""
          onValueChange={(name) =>
            setRewards(withAddedRewards(rewards, [name], MAX_GRPO_REWARDS))
          }
          disabled={addable.length === 0 || atLimit}
        >
          <SelectTrigger
            size="sm"
            className="w-[calc(220px*var(--ui-space-scale,1))]"
          >
            <SelectValue placeholder={t("rl.rewards.add")} />
          </SelectTrigger>
          <SelectContent>
            {addable.map((r) => (
              <SelectItem key={r.name} value={r.name}>
                <span className="flex flex-col">
                  <span>{r.name}</span>
                  <span className="text-ui-11 text-muted-foreground">
                    {r.description}
                  </span>
                </span>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button
          type="button"
          size="sm"
          variant="outline"
          onClick={() => setEditor({})}
        >
          <HugeiconsIcon icon={Add01Icon} className="size-3.5" />
          {t("rl.rewardEditor.newTitle")}
        </Button>
        <Button
          type="button"
          size="sm"
          variant="outline"
          onClick={() => setImportOpen(true)}
        >
          <HugeiconsIcon icon={Upload01Icon} className="size-3.5" />
          {t("rl.rewards.import")}
        </Button>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={rewards.length === 0}
          onClick={exportSelected}
        >
          <HugeiconsIcon icon={Download01Icon} className="size-3.5" />
          {t("rl.rewards.exportSelected")}
        </Button>
        {atLimit && (
          <span className="text-ui-11p5 text-muted-foreground/85">
            {t("rl.rewards.atLimit", { max: MAX_GRPO_REWARDS })}
          </span>
        )}
      </div>

      {usesPython && (
        <div className="flex flex-col gap-2">
          <div className="flex min-h-9 flex-wrap items-center justify-between gap-2">
            <Label className="text-xs font-medium text-muted-foreground">
              {t("rl.rewards.isolationLabel")}
            </Label>
            <Select
              value={isolationMode}
              onValueChange={(value) =>
                setIsolationMode(value as GrpoPythonRewardIsolation)
              }
            >
              <SelectTrigger
                aria-label={t("rl.rewards.isolationLabel")}
                className="w-48"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="required">
                  {t("rl.rewards.isolationRequired")}
                </SelectItem>
                <SelectItem value="auto">
                  {t("rl.rewards.isolationAuto")}
                </SelectItem>
              </SelectContent>
            </Select>
          </div>
          <p
            className={cn(
              "text-ui-11p5",
              isolationMode === "auto"
                ? "text-amber-700 dark:text-amber-300"
                : "text-muted-foreground/85",
            )}
          >
            {isolationMode === "auto"
              ? t("rl.rewards.isolationAutoWarning")
              : t("rl.rewards.isolationRequiredHint")}
          </p>
        </div>
      )}

      <div className={RL_PANEL_CLASS}>
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <HugeiconsIcon
            icon={TestTube01Icon}
            className="size-3.5 text-muted-foreground"
          />
          <p className="text-xs font-medium text-foreground">
            {t("rl.rewards.tryTitle")}
          </p>
          <span className="text-ui-11p5 text-muted-foreground">
            {t("rl.rewards.tryHint")}
          </span>
          {preview.result && (
            <span className="ml-auto flex items-center gap-1.5 text-xs text-muted-foreground">
              {t("rl.rewards.tryTotalLabel")}
              <ScoreChip value={preview.result.total} />
            </span>
          )}
        </div>
        <div className="grid gap-2 md:grid-cols-[minmax(0,1fr)_minmax(0,14rem)]">
          <Textarea
            rows={6}
            aria-label={t("rl.rewards.tryCompletion")}
            className="font-mono text-xs"
            value={completion}
            onChange={(e) => setCompletion(e.target.value)}
          />
          <div className="flex flex-col gap-1.5">
            <Label className="text-xs font-medium text-muted-foreground">
              {referenceColumn && referenceEdit === null && rowReference
                ? t("rl.rewards.tryReferenceFromRow", {
                    column: referenceColumn,
                  })
                : t("rl.rewards.tryReference")}
            </Label>
            <Textarea
              rows={4}
              aria-label={t("rl.rewards.tryReference")}
              className="font-mono text-xs"
              value={reference}
              onChange={(e) => setReferenceEdit(e.target.value)}
            />
          </div>
        </div>
        {preview.result && preview.result.scores.length > 1 && (
          <table className="text-ui-11p5 text-muted-foreground">
            <caption className="sr-only">{t("rl.rewards.breakdown")}</caption>
            <tbody className="font-mono">
              {[...preview.result.scores]
                .sort(
                  (a, b) =>
                    (b.weighted ?? Number.NEGATIVE_INFINITY) -
                    (a.weighted ?? Number.NEGATIVE_INFINITY),
                )
                .map((s) => (
                  <tr key={s.name}>
                    <th
                      scope="row"
                      className="py-0.5 pe-3 text-start font-sans font-normal text-foreground/80"
                    >
                      {s.name}
                    </th>
                    <td dir="ltr" className="pe-3 text-end">
                      {formatScore(s.score)} ×{" "}
                      {rewards.find((r) => r.name === s.name)?.weight ?? 1}
                    </td>
                    <td dir="ltr" className="text-end text-foreground">
                      {formatScore(s.weighted)}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        )}
        {isolation && !preview.error && (
          <p
            className={cn(
              "flex items-center gap-1.5 text-ui-11p5",
              isolation.os_isolation
                ? "text-emerald-700 dark:text-emerald-300"
                : "text-amber-700 dark:text-amber-300",
            )}
          >
            <HugeiconsIcon icon={Shield01Icon} className="size-3.5 shrink-0" />
            {isolation.os_isolation
              ? t("rl.rewards.isolationOs", {
                  backend: SANDBOX_NAME[isolation.backend] ?? isolation.backend,
                })
              : t("rl.rewards.isolationSoftware")}
          </p>
        )}
        {(preview.error ? [preview.error] : errorTexts).map((text) => (
          <p
            key={text}
            className="whitespace-pre-wrap break-words text-ui-11p5 text-destructive"
          >
            {text}
          </p>
        ))}
      </div>

      <CodeDialog
        record={codeFor}
        onOpenChange={(open) => !open && setCodeFor(null)}
      />
      <ImportRewardDialog
        open={importOpen}
        onOpenChange={setImportOpen}
        onImported={(records) => {
          refreshLibrary();
          addToRun(records.map((r) => r.name));
        }}
      />
      {editor && (
        <Suspense fallback={null}>
          <RewardEditorDialog
            record={editor.record}
            library={library}
            completion={completion}
            referenceFor={referenceFor}
            row={previewRow}
            mapping={mapping}
            onClose={() => setEditor(null)}
            onSaved={(record) => {
              refreshLibrary();
              // Read now, not when the dialog opened: edits made meanwhile must survive.
              setRewards(
                withSavedReward(
                  useTrainingConfigStore.getState().grpoRewards,
                  editor.record?.name,
                  record.name,
                  MAX_GRPO_REWARDS,
                ),
              );
            }}
          />
        </Suspense>
      )}
    </div>
  );
}
