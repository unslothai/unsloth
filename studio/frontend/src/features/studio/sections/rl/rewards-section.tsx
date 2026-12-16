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
import {
  MAX_GRPO_REWARDS,
  type RewardPreviewScore,
  type RewardRecord,
  type RuleType,
  canEditReward,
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
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { cn } from "@/lib/utils";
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
  InformationCircleIcon,
  MoreVerticalIcon,
  RegexIcon,
  RulerIcon,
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

function ScoreChip({ value }: { value: number | undefined }): ReactElement {
  if (value === undefined) {
    return <span className="w-14" />;
  }
  return (
    <span
      dir="ltr"
      className={cn(
        "w-14 rounded-md px-1.5 py-0.5 text-center font-mono text-ui-11",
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
          className="font-mono text-xs"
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
        {head?.name && !isPython && (
          <div className="flex items-start gap-2 rounded-lg border border-border/70 px-3 py-2 text-xs">
            <HugeiconsIcon
              icon={TextIcon}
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
              icon={InformationCircleIcon}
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
        {error && !isPython && (
          <p className="text-ui-11p5 text-destructive">{error}</p>
        )}
        <DialogFooter>
          <Button type="button" onClick={submit}>
            {t("rl.rewards.importAction")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function RewardsSection(): ReactElement {
  const t = useT();
  const { rewards, setRewards, mapping } = useTrainingConfigStore(
    useShallow((s) => ({
      rewards: s.grpoRewards,
      setRewards: s.setGrpoRewards,
      mapping: s.rlRoleMapping,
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
  const [completion, setCompletion] = useState(SAMPLE_COMPLETION);
  const [referenceEdit, setReferenceEdit] = useState<string | null>(null);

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
  const addable = active.filter(
    (r) => r.valid && r.kind === "rule" && !selectedNames.has(r.name),
  );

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
  // The raw row and the run's role mapping: the backend builds each reward's inputs with
  // training's own row conversion. An edited reference replaces the answer cell and every
  // compare_to column the selected rewards read; with no row it stands in for all of them.
  // An edit or overwrite keeps the selection but changes the rule, so the scores must rerun.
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
    },
    completion,
    JSON.stringify(rewards.map((r) => byName.get(r.name)?.rule ?? null)),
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
    try {
      await navigator.clipboard.writeText(await exportReward(name));
      setCopied(name);
      window.setTimeout(() => setCopied(null), 1500);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    }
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
          return (
            <div
              key={selection.name}
              className="grid grid-cols-[auto_minmax(0,1fr)_auto_auto_auto] items-center gap-3 px-4 py-3"
            >
              <span className="flex size-8 items-center justify-center rounded-lg bg-muted/70 text-muted-foreground">
                <HugeiconsIcon
                  icon={type ? RULE_ICON[type] : TextIcon}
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
                <ScoreChip value={scored?.weighted} />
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
        <span className="text-ui-11p5 text-muted-foreground/85">
          {atLimit
            ? t("rl.rewards.atLimit", { max: MAX_GRPO_REWARDS })
            : t("rl.rewards.pythonLocked")}
        </span>
      </div>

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
                .sort((a, b) => b.weighted - a.weighted)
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
        {preview.error && (
          <p className="text-ui-11p5 text-destructive">{preview.error}</p>
        )}
      </div>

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
