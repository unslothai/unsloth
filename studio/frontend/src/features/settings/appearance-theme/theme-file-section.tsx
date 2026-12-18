// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { Download01Icon, Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useId, useMemo, useRef, useState } from "react";

import { useHolidayStore } from "../../holiday/holiday-store";
import { COLOR_THEMES } from "../lib/color-themes";
import {
  applyAppearanceSnapshot,
  applyThemeBackground,
  exportThemeFile,
  portableGlass,
  readAppearanceSnapshot,
  readLoadedAppearanceSnapshot,
  readThemeFile,
  restoreBackground,
  withLoadableFonts,
} from "./snapshot";
import {
  type AppearanceTheme,
  encodeThemeCode,
  MAX_THEME_NAME,
  parseThemeCode,
  planThemeApply,
  type ThemeWarning,
  undoTarget,
} from "./theme-file";

type T = ReturnType<typeof useT>;
const K = "settings.appearance.themeFile";

function warningText(t: T, w: ThemeWarning): string {
  if (w.kind === "more") return t(`${K}.warning.more`, { count: w.count });
  if (w.kind === "unknownPalette")
    return t(`${K}.warning.unknownPalette`, { palette: w.palette });
  if (w.kind === "unknown" || w.kind === "invalid")
    return t(`${K}.warning.${w.kind}`, { path: w.path });
  return t(`${K}.warning.${w.kind}`);
}

function Toggle({
  id,
  label,
  checked,
  onChange,
  disabled,
}: {
  id: string;
  label: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled: boolean;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <Label htmlFor={id}>{label}</Label>
      <Switch
        id={id}
        checked={checked}
        onCheckedChange={onChange}
        disabled={disabled}
      />
    </div>
  );
}

function Swatches({
  theme,
  mode,
}: { theme: AppearanceTheme; mode: "light" | "dark" }) {
  const t = useT();
  const fallback = COLOR_THEMES[theme.palette][mode];
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-sm text-foreground">
        {t(`settings.appearance.theme.${mode}`)}
      </span>
      <div className="flex items-center gap-1.5">
        {(["background", "foreground", "accent"] as const).map((key) => {
          const hex = theme.customization.colors[mode][key] ?? fallback[key];
          return (
            <span
              key={key}
              role="img"
              aria-label={`${t(`settings.appearance.custom.colors.${key}`)} ${hex}`}
              title={hex}
              className="size-5 rounded-full ring-1 ring-inset ring-wash-15"
              style={{ backgroundColor: hex }}
            />
          );
        })}
      </div>
    </div>
  );
}

function ExportForm({
  busy,
  setBusy,
  onClose,
  themeName,
}: {
  busy: boolean;
  setBusy: (b: boolean) => void;
  onClose: () => void;
  themeName: string;
}) {
  const t = useT();
  const id = useId();
  const [name, setName] = useState("");
  const [includeLayout, setIncludeLayout] = useState(false);
  const [includeAssets, setIncludeAssets] = useState(false);
  const shownName = () => name.trim() || themeName;

  async function copy() {
    const code = encodeThemeCode(readAppearanceSnapshot(), shownName(), includeLayout);
    if (!(await copyToClipboard(code))) {
      toast.error(t(`${K}.copyFailed`));
      return;
    }
    onClose();
    toast.success(t(`${K}.copied`));
  }

  async function download() {
    setBusy(true);
    try {
      const result = await exportThemeFile({
        name: shownName(),
        includeLayout,
        includeAssets,
      });
      if (!result) return; // Cancelled: keep the dialog and what was typed.
      onClose();
      toast.success(t(`${K}.exported`, { name: result.fileName }));
      if (result.backgroundOmitted)
        toast.warning(t(`${K}.exportBackgroundOmitted`));
    } catch {
      toast.error(t(`${K}.exportFailed`));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form
      className="flex flex-col gap-6"
      onSubmit={(e) => {
        e.preventDefault();
        void download();
      }}
    >
      <DialogHeader>
        <DialogTitle>{t(`${K}.exportTitle`)}</DialogTitle>
      </DialogHeader>
      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-1.5">
          <Label htmlFor={`${id}-name`}>{t(`${K}.exportName`)}</Label>
          <Input
            id={`${id}-name`}
            autoFocus={true}
            value={name}
            maxLength={MAX_THEME_NAME}
            placeholder={themeName}
            disabled={busy}
            onChange={(e) => setName(e.target.value)}
          />
        </div>
        <Toggle
          id={`${id}-layout`}
          label={t(`${K}.exportIncludeLayout`)}
          checked={includeLayout}
          onChange={setIncludeLayout}
          disabled={busy}
        />
        <Toggle
          id={`${id}-assets`}
          label={t(`${K}.exportIncludeAssets`)}
          checked={includeAssets}
          onChange={setIncludeAssets}
          disabled={busy}
        />
      </div>
      <DialogFooter>
        <Button type="submit" variant="outline" disabled={busy}>
          <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} />
          {t(`${K}.exportAction`)}
        </Button>
        {/* One line on the clipboard cannot carry fonts or an image; those need the file. */}
        <Button
          type="button"
          variant="dark"
          disabled={busy || includeAssets}
          title={includeAssets ? t(`${K}.copyNeedsFile`) : undefined}
          onClick={() => void copy()}
        >
          <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} />
          {t(`${K}.copyAction`)}
        </Button>
      </DialogFooter>
    </form>
  );
}

function ImportForm({
  theme,
  warnings,
  busy,
  setBusy,
  onClose,
}: {
  theme: AppearanceTheme;
  warnings: ThemeWarning[];
  busy: boolean;
  setBusy: (b: boolean) => void;
  onClose: () => void;
}) {
  const t = useT();
  const id = useId();
  const [snapshot] = useState(readAppearanceSnapshot);
  const [applyLayout, setApplyLayout] = useState(false);
  const [applyAssets, setApplyAssets] = useState(true);
  const plan = useMemo(
    () => planThemeApply(snapshot, theme, { applyLayout, applyAssets }),
    [snapshot, theme, applyLayout, applyAssets],
  );
  const shown = [
    ...warnings,
    ...plan.droppedFonts.map(
      (path): ThemeWarning => ({ kind: "invalid", path }),
    ),
  ];

  async function apply() {
    setBusy(true);
    try {
      const before = await readLoadedAppearanceSnapshot();
      const { restorePalette, removedSeason } = useHolidayStore.getState();
      const [loadable, badFonts] = applyAssets
        ? await withLoadableFonts(theme)
        : [theme, []];
      for (const path of badFonts)
        toast.warning(t(`${K}.warning.invalid`, { path }));
      const next = portableGlass(
        planThemeApply(before, loadable, { applyLayout, applyAssets }),
      );
      applyAppearanceSnapshot(next);
      if (
        next.background !== "keep" &&
        !(await applyThemeBackground(next.background))
      ) {
        toast.warning(t(`${K}.warning.backgroundSkipped`));
      }
      onClose();
      toast.success(
        t(`${K}.applied`, { name: theme.name || t(`${K}.importTitle`) }),
        {
          action: {
            label: t(`${K}.undo`),
            // Undo puts back the whole look from before the import.
            onClick: () => {
              applyAppearanceSnapshot(
                undoTarget(before, readAppearanceSnapshot()),
              );
              // Undo is not a holiday pick: restore the holiday state as it was.
              useHolidayStore.setState({ restorePalette, removedSeason });
              const restoring =
                next.background === "keep"
                  ? Promise.resolve(true)
                  : restoreBackground(before.background);
              void restoring.then((ok) =>
                ok
                  ? toast(t(`${K}.undone`))
                  : toast.warning(t(`${K}.undoneWithoutBackground`)),
              );
            },
          },
        },
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-6">
      <DialogHeader>
        <DialogTitle>{t(`${K}.importTitle`)}</DialogTitle>
        <DialogDescription className="font-medium text-foreground">
          {theme.name}
        </DialogDescription>
      </DialogHeader>
      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-2 rounded-xl bg-wash-5 px-4 py-3">
          <Swatches theme={theme} mode="light" />
          <Swatches theme={theme} mode="dark" />
        </div>
        <section
          aria-labelledby={`${id}-changes`}
          className="flex flex-col gap-2"
        >
          <p
            id={`${id}-changes`}
            className="text-sm font-medium text-foreground"
          >
            {t(`${K}.changesTitle`)}
          </p>
          {plan.changes.length > 0 ? (
            <ul className="flex flex-wrap gap-1.5">
              {plan.changes.map((change) => (
                <li key={change}>
                  <Badge variant="secondary">
                    {t(`${K}.change.${change}`)}
                  </Badge>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-muted-foreground">
              {t(`${K}.noChanges`)}
            </p>
          )}
        </section>
        {shown.length > 0 ? (
          <section
            aria-labelledby={`${id}-warnings`}
            className="flex flex-col gap-2"
          >
            <p
              id={`${id}-warnings`}
              className="text-sm font-medium text-foreground"
            >
              {t(`${K}.warningsTitle`)}
            </p>
            <ul
              tabIndex={0}
              className="scroll-rounded flex max-h-40 flex-col gap-1 overflow-y-auto rounded-xl bg-wash-5 px-4 py-3 text-xs text-muted-foreground"
            >
              {shown.map((w, i) => (
                <li key={`${w.kind}-${i}`}>{warningText(t, w)}</li>
              ))}
            </ul>
          </section>
        ) : null}
        {theme.hasLayout ? (
          <Toggle
            id={`${id}-layout`}
            label={t(`${K}.importApplyLayout`)}
            checked={applyLayout}
            onChange={setApplyLayout}
            disabled={busy}
          />
        ) : null}
        {theme.fonts?.length || theme.background ? (
          <Toggle
            id={`${id}-assets`}
            label={t(`${K}.importApplyAssets`)}
            checked={applyAssets}
            onChange={setApplyAssets}
            disabled={busy}
          />
        ) : null}
      </div>
      <DialogFooter>
        <Button
          type="button"
          variant="outline"
          disabled={busy}
          onClick={onClose}
        >
          {t("common.cancel")}
        </Button>
        <Button
          type="button"
          variant="dark"
          data-initial-focus=""
          // Stepping over from the paste form drops focus on the dialog itself, which draws its ring.
          autoFocus={true}
          disabled={busy}
          onClick={() => void apply()}
        >
          {t(`${K}.importApply`)}
        </Button>
      </DialogFooter>
    </div>
  );
}

type Parsed = { theme: AppearanceTheme; warnings: ThemeWarning[] };

function PasteForm({ onParsed }: { onParsed: (parsed: Parsed) => void }) {
  const t = useT();
  const id = useId();
  const fileRef = useRef<HTMLInputElement>(null);
  const [text, setText] = useState("");
  const [invalid, setInvalid] = useState(false);

  async function importFile(file: File) {
    const result = await readThemeFile(file).catch(() => null);
    if (result?.ok) onParsed(result);
    else
      toast.error(
        t(result?.error === "tooLarge" ? `${K}.fileTooLarge` : `${K}.fileInvalid`),
      );
  }

  function submit(value: string) {
    const result = parseThemeCode(value);
    if (!result.ok) {
      setInvalid(true);
      return;
    }
    onParsed(result);
  }

  return (
    <form
      className="flex flex-col gap-6"
      onSubmit={(e) => {
        e.preventDefault();
        submit(text);
      }}
    >
      <DialogHeader>
        <DialogTitle>{t(`${K}.importCode`)}</DialogTitle>
        <DialogDescription>{t(`${K}.pasteDescription`)}</DialogDescription>
      </DialogHeader>
      <div className="flex flex-col gap-1.5">
        <Textarea
          id={`${id}-code`}
          autoFocus={true}
          value={text}
          rows={4}
          spellCheck={false}
          aria-label={t(`${K}.importCode`)}
          aria-invalid={invalid || undefined}
          placeholder={t(`${K}.pastePlaceholder`)}
          className="max-h-40 resize-none break-all font-mono text-xs"
          onChange={(e) => {
            setText(e.target.value);
            setInvalid(false);
          }}
          // A paste of a whole theme goes straight to the preview.
          onPaste={(e) => {
            const pasted = e.clipboardData.getData("text");
            if (text.trim() === "" && parseThemeCode(pasted).ok) {
              e.preventDefault();
              submit(pasted);
            }
          }}
        />
        {invalid ? (
          <p role="alert" className="text-xs text-destructive">
            {t(`${K}.codeInvalid`)}
          </p>
        ) : null}
      </div>
      <DialogFooter className="sm:justify-between">
        <Button
          type="button"
          variant="outline"
          onClick={() => fileRef.current?.click()}
        >
          {t(`${K}.chooseFile`)}
        </Button>
        <input
          ref={fileRef}
          type="file"
          accept=".json,application/json"
          className="sr-only"
          tabIndex={-1}
          aria-label={t(`${K}.chooseFile`)}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) void importFile(file);
          }}
        />
        <Button type="submit" variant="dark" disabled={text.trim() === ""}>
          {t(`${K}.pasteContinue`)}
        </Button>
      </DialogFooter>
    </form>
  );
}

function IconAction({
  icon,
  label,
  tooltip,
  onClick,
}: {
  icon: IconSvgElement;
  label: string;
  tooltip: string;
  onClick: () => void;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={onClick}
          className="flex size-control shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <HugeiconsIcon
            icon={icon}
            strokeWidth={1.75}
            className="size-[calc(18px*var(--ui-space-scale,1))]"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" sideOffset={6}>
        {tooltip}
      </TooltipContent>
    </Tooltip>
  );
}

/** Import, copy or download the current look, so it is easy to keep before trying another. */
export function ThemeCodeActions({ themeName }: { themeName: string }) {
  const t = useT();
  const [parsed, setParsed] = useState<Parsed | null>(null);
  const [dialog, setDialog] = useState<"paste" | "import" | "export" | null>(null);
  const [busy, setBusy] = useState(false);
  const close = () => setDialog(null);

  return (
    <>
      <IconAction
        icon={Upload01Icon}
        label={t(`${K}.importCode`)}
        tooltip={t(`${K}.importCode`)}
        onClick={() => setDialog("paste")}
      />
      <IconAction
        icon={Copy01Icon}
        label={t(`${K}.copyCode`)}
        tooltip={t(`${K}.copyCode`)}
        onClick={() => setDialog("export")}
      />
      <Dialog
        open={dialog !== null}
        onOpenChange={(open) => !open && !busy && close()}
      >
        <DialogContent
          showCloseButton={!busy}
          onOpenAutoFocus={(e) => {
            const target = (
              e.currentTarget as HTMLElement
            ).querySelector<HTMLElement>("[data-initial-focus]");
            if (!target) return;
            e.preventDefault();
            target.focus();
          }}
          onCloseAutoFocus={() => setParsed(null)}
        >
          {dialog === "export" ? (
            <ExportForm busy={busy} setBusy={setBusy} onClose={close} themeName={themeName} />
          ) : null}
          {dialog === "paste" ? (
            <PasteForm
              onParsed={(next) => {
                setParsed(next);
                setDialog("import");
              }}
            />
          ) : null}
          {dialog === "import" && parsed ? (
            <ImportForm
              theme={parsed.theme}
              warnings={parsed.warnings}
              busy={busy}
              setBusy={setBusy}
              onClose={close}
            />
          ) : null}
        </DialogContent>
      </Dialog>
    </>
  );
}
