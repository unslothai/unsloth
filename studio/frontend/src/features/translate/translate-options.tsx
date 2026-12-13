// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
// Imported directly: the feature index re-exports the Audio page, kept out of this chunk.
import { FieldLabel } from "@/features/audio/components/field";
import { NumericValueInput } from "@/features/model-picker/components/numeric-value-input";
import { CHAT_SETTINGS_WIDTH_DEFAULT } from "@/hooks/use-chat-settings-width";
import { useIsCompact } from "@/hooks/use-mobile";
import { layoutScale, subscribeLayoutScale } from "@/lib/layout-scale";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useLocale, useT } from "@/i18n";
import { Settings01Icon } from "@/lib/hugeicons-derived";
import { SwapArrowsIcon } from "@/lib/swap-arrows-icon";
import { cn } from "@/lib/utils";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type CSSProperties,
  type ReactNode,
  useId,
  useMemo,
  useState,
  useSyncExternalStore,
} from "react";
import { useShallow } from "zustand/react/shallow";
import { ICON_ACTION } from "./icon-action";
import {
  TRANSLATE_LANGUAGES,
  translateLanguageLabel,
  translatesLanguage,
} from "./languages";
import { CHAT_TRANSLATE_SAMPLING, translateModelSampling } from "./models";
import {
  SAMPLING_RANGE,
  type SamplingSetting,
  withPairLanguage,
} from "./translate-settings";
import { translatesWithDedicated, useTranslateStore } from "./translate-store";

const HINT = "text-ui-12 leading-normal text-muted-foreground";

function OptionRow({
  label,
  description,
  children,
}: {
  label: string;
  description?: string;
  children: (id: string) => ReactNode;
}) {
  const id = useId();
  return (
    <div className="flex items-start justify-between gap-4">
      <div className="grid min-w-0 gap-2">
        <FieldLabel
          htmlFor={id}
          className="text-ui-13 font-medium text-foreground"
        >
          {label}
        </FieldLabel>
        {description && <p className={HINT}>{description}</p>}
      </div>
      <div className="flex h-[1lh] shrink-0 items-center text-ui-13">
        {children(id)}
      </div>
    </div>
  );
}

function SwitchRow({
  label,
  description,
  checked,
  onCheckedChange,
}: {
  label: string;
  description: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  return (
    <OptionRow label={label} description={description}>
      {(id) => (
        <Switch id={id} checked={checked} onCheckedChange={onCheckedChange} />
      )}
    </OptionRow>
  );
}

function SamplingRow({
  setting,
  label,
}: {
  setting: SamplingSetting;
  label: string;
}) {
  const t = useT();
  const { value, modelId, customModel } = useTranslateStore(
    useShallow((state) => ({
      value: state.prefs[setting],
      modelId: state.prefs.modelId,
      customModel: state.prefs.customModel,
    })),
  );
  const setPrefs = useTranslateStore((state) => state.setPrefs);
  const range = SAMPLING_RANGE[setting];
  // Hy-MT's model-card values, else what the chat request sends.
  const preset =
    translateModelSampling(modelId, customModel) ?? CHAT_TRANSLATE_SAMPLING;
  const modelDefault =
    (setting === "temperature" ? preset.temperature : preset.top_p) ??
    range.max;
  // Back on the default is no override, so a model switch moves it with the model.
  const save = (next: number) =>
    setPrefs({ [setting]: next === modelDefault ? null : next });
  // Saved on release: every drag step would rewrite the stored settings.
  const [dragged, setDragged] = useState<number | null>(null);
  const shown = dragged ?? value ?? modelDefault;
  return (
    <div className="grid gap-2">
      <div className="flex min-h-8 items-center justify-between gap-3">
        <span className="text-ui-13 font-medium text-foreground">{label}</span>
        <div className="flex items-center gap-2 text-ui-12">
          {value !== null && (
            <button
              type="button"
              className="cursor-pointer text-muted-foreground hover:text-foreground"
              onClick={() => setPrefs({ [setting]: null })}
            >
              {t("translate.promptReset")}
            </button>
          )}
          <NumericValueInput
            value={shown}
            min={range.min}
            max={range.max}
            step={range.step}
            onChange={save}
            displayValue={shown.toFixed(range.digits)}
            ariaLabel={label}
            size={4}
            className="panel-number-input"
          />
        </div>
      </div>
      <Slider
        min={range.min}
        max={range.max}
        step={range.step}
        value={[shown]}
        aria-label={label}
        onValueChange={([next]) => setDragged(next)}
        onValueCommit={([next]) => {
          setDragged(null);
          save(next);
        }}
      />
    </div>
  );
}

function LanguagePairPicker() {
  const t = useT();
  const locale = useLocale();
  const { pair, dedicated } = useTranslateStore(
    useShallow((state) => ({
      pair: state.prefs.languagePair,
      dedicated: translatesWithDedicated(state.prefs),
    })),
  );
  const setPrefs = useTranslateStore((state) => state.setPrefs);
  const languages = useMemo(
    () =>
      // A pick Hy-MT cannot translate stays listed, so the picker still names it.
      TRANSLATE_LANGUAGES.filter(
        (language) =>
          translatesLanguage(language.code, dedicated) ||
          pair.includes(language.code),
      )
        .map((language) => ({
          code: language.code,
          label: translateLanguageLabel(language, locale),
        }))
        .sort((a, b) => a.label.localeCompare(b.label, locale)),
    [locale, dedicated, pair],
  );
  const picker = (index: 0 | 1, label: string) => (
    <Select
      value={pair[index]}
      onValueChange={(code) =>
        setPrefs({ languagePair: withPairLanguage(pair, index, code) })
      }
    >
      <SelectTrigger
        aria-label={label}
        className="h-8 min-w-0 flex-1 text-ui-13"
      >
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {languages.map((language) => (
          <SelectItem key={language.code} value={language.code}>
            {language.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
  return (
    <div className="flex items-center gap-2">
      {picker(0, t("translate.options.pairFirst"))}
      <SwapArrowsIcon className="size-4 shrink-0 text-muted-foreground" />
      {picker(1, t("translate.options.pairSecond"))}
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="grid gap-5">
      <h3 className="text-ui-12 font-medium text-muted-foreground">{title}</h3>
      {children}
    </section>
  );
}

const OPEN_KEY = "unsloth_translate_settings_open";

/** Open or closed as last left, like Run settings. */
export function useTranslateSettingsOpen(): [boolean, (open: boolean) => void] {
  const [open, setOpen] = useState(() => {
    try {
      return window.localStorage.getItem(OPEN_KEY) === "1";
    } catch {
      return false;
    }
  });
  const update = (next: boolean) => {
    setOpen(next);
    try {
      window.localStorage.setItem(OPEN_KEY, next ? "1" : "0");
    } catch {
      return;
    }
  };
  return [open, update];
}

export function TranslateSettingsButton({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const t = useT();
  return (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      title={t("translate.options.title")}
      aria-label={t("translate.options.title")}
      aria-pressed={open}
      onClick={() => onOpenChange(!open)}
      className={cn(ICON_ACTION, "size-[calc(36px*var(--ui-space-scale,1))]")}
    >
      <HugeiconsIcon icon={Settings01Icon} className="size-5" />
    </Button>
  );
}

function SettingsBody() {
  const t = useT();
  const prefs = useTranslateStore(
    useShallow((state) => ({
      autoTranslate: state.prefs.autoTranslate,
      saveHistory: state.prefs.saveHistory,
      showPrompt: state.prefs.showPrompt,
      keepNames: state.prefs.keepNames,
      autoCopy: state.prefs.autoCopy,
      markdown: state.prefs.markdown,
      scrollSync: state.prefs.scrollSync,
      bidirectional: state.prefs.bidirectional,
    })),
  );
  const setPrefs = useTranslateStore((state) => state.setPrefs);
  const fade = useScrollFades();
  return (
    <div
      ref={fade.attach}
      onScroll={fade.onScroll}
      className={cn(
        "hover-scrollbar panel-scroll-fade-action min-h-0 flex-1 overflow-y-auto px-[calc(18px*var(--ui-space-scale,1))] pt-2 pb-6",
        fade.className,
      )}
    >
      <div className="flex flex-col gap-8">
        <Section title={t("translate.options.sectionGeneral")}>
          <SwitchRow
            label={t("translate.options.auto")}
            description={t("translate.options.autoDescription")}
            checked={prefs.autoTranslate}
            onCheckedChange={(checked) => setPrefs({ autoTranslate: checked })}
          />
          <SwitchRow
            label={t("translate.options.saveHistory")}
            description={t("translate.options.saveHistoryDescription")}
            checked={prefs.saveHistory}
            onCheckedChange={(checked) => setPrefs({ saveHistory: checked })}
          />
          <SwitchRow
            label={t("translate.options.showPrompt")}
            description={t("translate.options.showPromptDescription")}
            checked={prefs.showPrompt}
            onCheckedChange={(checked) => setPrefs({ showPrompt: checked })}
          />
          <SwitchRow
            label={t("translate.options.keepNames")}
            description={t("translate.options.keepNamesDescription")}
            checked={prefs.keepNames}
            onCheckedChange={(checked) => setPrefs({ keepNames: checked })}
          />
        </Section>
        <Section title={t("translate.options.sectionResult")}>
          <SwitchRow
            label={t("translate.options.autoCopy")}
            description={t("translate.options.autoCopyDescription")}
            checked={prefs.autoCopy}
            onCheckedChange={(checked) => setPrefs({ autoCopy: checked })}
          />
          <SwitchRow
            label={t("translate.options.markdown")}
            description={t("translate.options.markdownDescription")}
            checked={prefs.markdown}
            onCheckedChange={(checked) => setPrefs({ markdown: checked })}
          />
          <SwitchRow
            label={t("translate.options.scrollSync")}
            description={t("translate.options.scrollSyncDescription")}
            checked={prefs.scrollSync}
            onCheckedChange={(checked) => setPrefs({ scrollSync: checked })}
          />
        </Section>
        <Section title={t("translate.options.sectionLanguages")}>
          <div className="grid gap-3">
            <SwitchRow
              label={t("translate.options.bidirectional")}
              description={t("translate.options.bidirectionalDescription")}
              checked={prefs.bidirectional}
              onCheckedChange={(checked) =>
                setPrefs({ bidirectional: checked })
              }
            />
            {prefs.bidirectional && <LanguagePairPicker />}
          </div>
        </Section>
        <Section title={t("translate.options.sectionModel")}>
          <SamplingRow
            setting="temperature"
            label={t("translate.options.temperature")}
          />
          <SamplingRow setting="topP" label={t("translate.options.topP")} />
        </Section>
      </div>
    </div>
  );
}

/** Docked beside the page like Run settings; a sheet on compact screens. */
export function TranslateSettingsPanel({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const t = useT();
  const compact = useIsCompact();
  const scale = useSyncExternalStore(
    subscribeLayoutScale,
    layoutScale,
    () => 1,
  );
  if (compact) {
    return (
      <Sheet open={open} onOpenChange={onOpenChange}>
        <SheetContent
          side="right"
          aria-describedby={undefined}
          overlayClassName="bg-transparent"
          className="w-full sm:max-w-100"
        >
          <SheetHeader className="px-5 pt-5 pb-2">
            <SheetTitle>{t("translate.options.title")}</SheetTitle>
          </SheetHeader>
          <SettingsBody />
        </SheetContent>
      </Sheet>
    );
  }
  return (
    <aside
      data-slot="translate-settings-panel"
      aria-label={t("translate.options.title")}
      inert={!open}
      className={cn(
        "sticky top-0 shrink-0 self-start bg-panel-surface text-panel-surface-fg font-heading",
        open
          ? "w-(--translate-settings-width) border-l border-border/60"
          : "w-0 overflow-hidden",
      )}
      // The page scrolls under it; the panel keeps the window's height.
      style={
        {
          // Run settings' default width, scaled the same way.
          "--translate-settings-width": `${CHAT_SETTINGS_WIDTH_DEFAULT * scale}px`,
          height: "calc(100dvh - var(--studio-custom-titlebar-height, 0px))",
        } as CSSProperties
      }
    >
      {open && (
        <div className="flex h-full min-h-0 flex-col">
          <div className="flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-center gap-2 px-[calc(18px*var(--ui-space-scale,1))] pt-1">
            <h2 className="flex-1 text-ui-16 font-semibold text-foreground">
              {t("translate.options.title")}
            </h2>
            <button
              type="button"
              onClick={() => onOpenChange(false)}
              title={t("common.close")}
              aria-label={t("common.close")}
              className="flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-[10px] text-nav-icon-idle transition-colors hover:bg-nav-surface-hover hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:text-nav-fg-muted"
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={1.75}
                className="size-icon"
              />
            </button>
          </div>
          <SettingsBody />
        </div>
      )}
    </aside>
  );
}
