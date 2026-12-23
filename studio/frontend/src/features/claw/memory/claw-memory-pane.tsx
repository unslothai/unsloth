// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Alert02Icon, CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type RefObject, useCallback, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { type TranslationKey, useT } from "@/i18n";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { toast } from "@/lib/toast";
import { createWakeDedupe } from "@/lib/wake-dedupe";
import { ClawApiError, getClawFile, saveClawFile } from "../api";
import { useAskClaw } from "../chat/use-ask-claw";
import { useClawView } from "../chat/use-claw-view";
import { CARD_FILL, SETTINGS_CARD } from "../settings/settings-ui";
import { onClawEffect, refreshClawStatus, useClawStore } from "../store";
import { MemoryDoc, type MemoryParts, joinMemory, splitMemory } from "./memory-doc";
import { FIELD_FILES, memoryDescriptionKey, memoryTitleKey } from "./memory-files";
import { MemoryPicker, isPickedField } from "./memory-picker";

// Same share as the backend.
const NEARLY_FULL = 0.8;
const SAVE_AFTER_MS = 700;

const FIELD_KEYS: Record<string, TranslationKey> = {
  Name: "claw.memory.fields.name",
  "What to call them": "claw.memory.fields.callYou",
  Language: "claw.memory.fields.language",
  Timezone: "claw.settings.timezone.label",
  Notes: "claw.memory.titles.memory",
  "What you are": "claw.memory.fields.role",
};

const INPUT =
  "min-h-9 resize-none rounded-[18px] border border-border bg-background px-3 py-2 text-sm leading-snug md:text-sm dark:border-transparent";

const PICKER =
  "min-h-9 rounded-[18px] border border-border bg-background px-3 text-sm outline-none transition-colors hover:bg-accent/50 focus-visible:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:data-[state=open]:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]";

function kb(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : `${Number((bytes / 1024).toFixed(1))} KB`;
}

export function ClawMemoryPane(): ReactElement {
  const [file, setFile] = useState<string>(() => useClawStore.getState().memoryFile ?? "USER.md");
  useEffect(() => {
    useClawStore.setState({ memoryFile: null });
    return useClawStore.subscribe((store) => {
      if (store.memoryFile) {
        setFile(store.memoryFile);
        useClawStore.setState({ memoryFile: null });
      }
    });
  }, []);
  return <MemoryEditor key={file} file={file} />;
}

/** Its own part: only a page with the agent's message box can ask. */
function TidyButton({
  file,
  cap,
  name,
  save,
}: { file: string; cap: number; name: string; save: () => Promise<boolean> }): ReactElement {
  const t = useT();
  const ask = useAskClaw();
  return (
    <Button
      size="xs"
      variant="outline"
      className="rounded-full"
      onClick={() => {
        void save().then((done) => {
          if (done) ask(t("claw.memory.tidyPrompt", { file, cap: kb(cap) }));
        });
      }}
      data-claw-tidy=""
    >
      {t("claw.memory.tidy", { name })}
    </Button>
  );
}

type SaveState = "idle" | "saving" | "saved" | "conflict" | "error";

/** With `saveRef` it sits under its own row in the settings, which closes it. */
export function MemoryEditor({
  file,
  saveRef,
}: { file: string; saveRef?: RefObject<(() => Promise<boolean>) | null> }): ReactElement {
  const t = useT();
  const { setPane } = useClawView();
  const inline = saveRef !== undefined;
  const root = useRef<HTMLDivElement>(null);
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const doc = useRef<MemoryDoc | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const refused = useRef(false);
  const [parts, setParts] = useState<MemoryParts | null>(null);
  const [cap, setCap] = useState<number | null>(null);
  const [state, setState] = useState<SaveState>("idle");
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const opened = await getClawFile(file);
      if (doc.current?.dirty && !refused.current) return;
      if (doc.current?.etag === opened.etag && !refused.current) return;
      refused.current = false;
      doc.current = new MemoryDoc(file, opened.text, opened.etag, saveClawFile);
      setParts(splitMemory(opened.text, FIELD_FILES.includes(file)));
      setCap(opened.cap);
      setError(null);
      setState("idle");
    } catch (reason) {
      if (doc.current) return;
      setError(`${t("claw.memory.loadFailed", { file })} (${reason instanceof Error ? reason.message : String(reason)})`);
      setState("error");
    }
  }, [file, t]);

  const save = useCallback(
    async (force = false): Promise<boolean> => {
      window.clearTimeout(timer.current);
      const open = doc.current;
      if (!open || !open.dirty) return true;
      if (refused.current && !force) return false;
      setState("saving");
      setError(null);
      try {
        await open.flush(force);
        refused.current = false;
        setState("saved");
        if (file === "IDENTITY.md") void refreshClawStatus();
        return true;
      } catch (reason) {
        const status = reason instanceof ClawApiError ? reason.status : 0;
        refused.current = status === 409;
        setState(status === 409 ? "conflict" : "error");
        if (status !== 409) {
          setError(
            status === 413 ? t("claw.memory.tooLarge") : reason instanceof Error ? reason.message : String(reason),
          );
        }
        return false;
      }
    },
    [file, t],
  );

  const latest = useRef(save);
  useEffect(() => {
    latest.current = save;
    if (!saveRef) return;
    saveRef.current = save;
    return () => {
      saveRef.current = null;
    };
  }, [save, saveRef]);

  const loaded = parts !== null;
  useEffect(() => {
    if (inline && loaded) root.current?.parentElement?.scrollIntoView({ block: "nearest" });
  }, [inline, loaded]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    const sync = () => {
      if (!doc.current?.dirty) void load();
    };
    const off = onClawEffect((effect) => {
      if (effect.kind === "turnFinished" || effect.kind === "jobsChanged") sync();
    });
    const isFreshWake = createWakeDedupe();
    const onWake = () => {
      if (document.hidden) void latest.current();
      else if (isFreshWake()) sync();
    };
    window.addEventListener("focus", onWake);
    document.addEventListener("visibilitychange", onWake);
    return () => {
      off();
      window.removeEventListener("focus", onWake);
      document.removeEventListener("visibilitychange", onWake);
    };
  }, [load]);

  useEffect(
    () => () => {
      window.clearTimeout(timer.current);
      const open = doc.current;
      if (!open?.dirty) return;
      const failed = () => toast.error(`${open.name}: ${t("claw.settings.saveFailed")}`);
      if (refused.current) failed();
      else open.flush().catch(failed);
    },
    [t],
  );

  const edit = (next: MemoryParts) => {
    if (!doc.current) return;
    setParts(next);
    doc.current.draft = joinMemory(next);
    if (refused.current) return;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void latest.current(), SAVE_AFTER_MS);
  };
  const editBody = (body: string) => {
    if (!parts) return;
    const first = parts.body === "" && parts.gap === "\n";
    edit({ ...parts, gap: first ? "\n\n" : parts.gap, body });
  };
  const back = async () => {
    if (!(await save())) return;
    useClawStore.setState({ libraryTab: "memory" });
    setPane("library");
  };

  const bytes = parts ? new TextEncoder().encode(joinMemory(parts)).length : 0;
  const nearCap = cap != null && bytes >= cap * NEARLY_FULL;
  const overCap = cap != null && bytes > cap;
  const title = t(memoryTitleKey(file));
  const status = (
    <span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground" role="status" data-claw-memory-state={state}>
      {state === "saving" ? (
        t("claw.memory.saving")
      ) : state === "saved" ? (
        <>
          <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={1.75} className="size-3.5" />
          {t("claw.memory.saved")}
        </>
      ) : null}
    </span>
  );
  return (
    <div
      ref={root}
      className={
        inline
          ? "flex flex-col gap-3 pt-1 pb-4"
          : "mx-auto flex w-full max-w-[calc(44rem*var(--ui-space-scale,1))] flex-1 flex-col gap-4 px-5 pb-10"
      }
      data-claw-pane={inline ? undefined : "memory"}
      data-claw-memory-open={file}
    >
      {inline ? (
        <p className="flex items-baseline justify-between gap-3 text-xs text-muted-foreground">
          {t(memoryDescriptionKey(file))}
          {status}
        </p>
      ) : (
        <>
          <div className="flex min-h-7 items-center justify-between gap-3">
            <button
              type="button"
              onClick={() => void back()}
              className="-ml-1.5 flex w-fit cursor-pointer items-center gap-1 rounded-full py-1 pr-2.5 pl-1 text-ui-13 text-muted-foreground transition-colors hover:bg-nav-surface-hover hover:text-foreground"
              data-claw-customize-back=""
            >
              <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={2} className="size-4" />
              {t("claw.settings.library.memory")}
            </button>
            {status}
          </div>
          <div className="flex flex-col gap-0.5">
            <h2 className="flex items-baseline justify-between gap-3 text-ui-15 font-semibold text-foreground">
              {title}
              <span className="text-xs font-normal text-muted-foreground">{file}</span>
            </h2>
            <p className="text-ui-13 text-muted-foreground">{t(memoryDescriptionKey(file))}</p>
          </div>
        </>
      )}
      {state === "conflict" ? (
        <div className="flex flex-col gap-3 rounded-2xl bg-amber-500/10 px-4 py-3 text-sm text-amber-800 dark:text-amber-300" data-claw-conflict="">
          <span className="flex items-center gap-2">
            <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-4 shrink-0" />
            {t("claw.memory.conflict", { name })}
          </span>
          <span className="flex flex-wrap gap-2">
            <Button size="sm" variant="outline" className="rounded-full" onClick={() => void load()}>
              {t("claw.memory.loadTheirs")}
            </Button>
            <Button size="sm" variant="dark" className="rounded-full" onClick={() => void save(true)}>
              {t("claw.memory.keepMine")}
            </Button>
          </span>
        </div>
      ) : null}
      {error ? <p className="text-sm text-destructive">{error}</p> : null}
      {parts ? (
        <>
          {parts.fields.length > 0 ? (
            <div className={SETTINGS_CARD} data-claw-memory-fields="">
              {parts.fields.map((field, index) => {
                const label = field.label in FIELD_KEYS ? t(FIELD_KEYS[field.label]) : field.label;
                const set = (value: string) =>
                  edit({ ...parts, fields: parts.fields.map((entry, at) => (at === index ? { ...entry, value } : entry)) });
                const picked = file === "USER.md" && isPickedField(field.label) ? field.label : null;
                const Field = picked ? "div" : "label";
                return (
                  <Field key={index} className="grid grid-cols-[min(28%,6rem)_minmax(0,1fr)] items-center gap-x-3 py-2.5">
                    <span className="text-sm leading-snug font-medium wrap-anywhere text-foreground">{label}</span>
                    {picked ? (
                      <MemoryPicker field={picked} label={label} value={field.value} onChange={set} className={PICKER} />
                    ) : (
                      <Textarea
                        rows={1}
                        value={field.value}
                        onChange={(event) => set(event.target.value.replace(/\s*\n\s*/g, " "))}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" && !event.nativeEvent.isComposing) event.preventDefault();
                        }}
                        className={INPUT}
                      />
                    )}
                  </Field>
                );
              })}
            </div>
          ) : null}
          <Textarea
            value={parts.body}
            onChange={(event) => editBody(event.target.value)}
            placeholder={t("claw.memory.bodyPlaceholder", { name })}
            aria-label={title}
            className={`${parts.fields.length > 0 ? "min-h-24" : "min-h-56"} resize-none rounded-2xl border-0 ${CARD_FILL} px-4 py-3 text-sm leading-relaxed md:text-sm dark:focus-visible:bg-muted/60`}
            data-claw-editor=""
          />
          {nearCap && cap != null ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
              <span className={overCap ? "text-amber-600 dark:text-amber-400" : undefined}>
                {overCap ? t("claw.memory.overCap", { name }) : t("claw.memory.size", { size: kb(bytes), cap: kb(cap), name })}
              </span>
              {inline ? null : <TidyButton file={file} cap={cap} name={name} save={save} />}
            </div>
          ) : null}
        </>
      ) : error ? null : (
        <Spinner className="mx-auto my-10 size-5" />
      )}
    </div>
  );
}
