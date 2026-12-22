// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Alert02Icon, CheckmarkCircle02Icon, File01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useAskClaw } from "../chat/use-ask-claw";
import { createWakeDedupe } from "@/lib/wake-dedupe";
import { ClawApiError, getClawFile, listClawFiles, saveClawFile } from "../api";
import { onClawEffect, useClawStore } from "../store";
import type { ClawMemoryFile } from "../types";

export const DESCRIPTION_KEYS: Record<string, string> = {
  "IDENTITY.md": "identity",
  "SOUL.md": "soul",
  "USER.md": "user",
  "AGENTS.md": "agents",
  "TOOLS.md": "tools",
  "MEMORY.md": "memory",
  "HEARTBEAT.md": "heartbeat",
};

function kb(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : `${Number((bytes / 1024).toFixed(1))} KB`;
}

// As the backend: past this share of the limit the model is told to shorten the file.
const NEARLY_FULL = 0.8;

interface Opened {
  name: string;
  text: string;
  etag: string;
  cap: number | null;
}

export function ClawMemoryPane(): ReactElement {
  const t = useT();
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const [files, setFiles] = useState<ClawMemoryFile[] | null>(null);
  const [selected, setSelected] = useState<string>(() => useClawStore.getState().memoryFile ?? "USER.md");
  const [opened, setOpened] = useState<Opened | null>(null);
  const [draft, setDraft] = useState("");
  const [state, setState] = useState<"idle" | "loading" | "saving" | "saved" | "conflict" | "error">("loading");
  const [error, setError] = useState<string | null>(null);
  const [loadFailed, setLoadFailed] = useState<string | null>(null);
  const loadList = useCallback(() => {
    listClawFiles().then((result) => setFiles(result.files), () => setFiles((current) => current ?? []));
  }, []);
  const [reads, setReads] = useState(0);
  useEffect(() => {
    let live = true;
    getClawFile(selected).then(
      (file) => {
        if (!live) return;
        setOpened(file);
        setDraft(file.text);
        setError(null);
        setLoadFailed(null);
        setState("idle");
      },
      (reason: unknown) => {
        if (!live) return;
        setLoadFailed(reason instanceof Error ? reason.message : String(reason));
        setState("error");
      },
    );
    return () => {
      live = false;
    };
  }, [selected, reads]);
  const shown = useRef({ selected, opened, draft, state });
  useLayoutEffect(() => {
    shown.current = { selected, opened, draft, state };
  });
  const sync = useCallback(() => {
    loadList();
    const { selected: asked, opened: was } = shown.current;
    if (was?.name !== asked) return;
    getClawFile(asked).then(
      (file) => {
        const now = shown.current;
        if (now.selected !== asked || now.opened !== was || now.state === "loading" || now.state === "saving") return;
        if (file.etag === was.etag) return;
        if (now.draft !== was.text) {
          setState("conflict");
          return;
        }
        setOpened(file);
        setDraft(file.text);
        setError(null);
        setLoadFailed(null);
        setState("idle");
      },
      () => {},
    );
  }, [loadList]);
  useEffect(
    () =>
      useClawStore.subscribe((store) => {
        if (store.memoryFile) {
          setSelected(store.memoryFile);
          useClawStore.setState({ memoryFile: null });
        }
      }),
    [],
  );
  useEffect(() => {
    useClawStore.setState({ memoryFile: null });
    loadList();
    const off = onClawEffect((effect) => {
      if (effect.kind === "turnFinished" || effect.kind === "jobsChanged") sync();
    });
    const isFreshWake = createWakeDedupe();
    const onWake = () => {
      if (!document.hidden && isFreshWake()) sync();
    };
    window.addEventListener("focus", onWake);
    document.addEventListener("visibilitychange", onWake);
    return () => {
      off();
      window.removeEventListener("focus", onWake);
      document.removeEventListener("visibilitychange", onWake);
    };
  }, [loadList, sync]);
  const open = (name: string) => {
    setState("loading");
    setError(null);
    if (name === selected) setReads((count) => count + 1);
    else setSelected(name);
  };
  const dirty = opened !== null && draft !== opened.text;
  const save = async (force = false) => {
    if (!opened) return;
    setState("saving");
    setError(null);
    try {
      const { etag } = await saveClawFile(opened.name, draft, force ? null : opened.etag);
      setOpened({ ...opened, text: draft, etag });
      setState("saved");
      loadList();
      window.setTimeout(() => setState((current) => (current === "saved" ? "idle" : current)), 1800);
    } catch (reason) {
      if (reason instanceof ClawApiError && reason.status === 409) {
        setState("conflict");
        return;
      }
      setError(
        reason instanceof ClawApiError && reason.status === 413
          ? t("claw.memory.tooLarge")
          : reason instanceof Error
            ? reason.message
            : String(reason),
      );
      setState("error");
    }
  };
  const bytes = new TextEncoder().encode(draft).length;
  const overCap = opened?.cap != null && bytes > opened.cap;
  const nearCap = opened?.cap != null && bytes >= opened.cap * NEARLY_FULL;
  const ask = useAskClaw();
  return (
    <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-6 px-6 pb-10 font-heading @container/memory max-sm:px-4" data-claw-pane="memory">
      <div className="flex flex-col gap-0.5">
        <h2 className="text-ui-15 font-semibold text-foreground">{t("claw.memory.title")}</h2>
        <p className="text-ui-13 text-muted-foreground">{t("claw.memory.hint", { name })}</p>
      </div>
      <div className="flex min-h-0 flex-1 flex-col gap-4 @3xl/memory:flex-row @3xl/memory:gap-6">
        <div className="flex flex-wrap gap-1 @3xl/memory:w-56 @3xl/memory:shrink-0 @3xl/memory:gap-0.5 @3xl/memory:flex-col @3xl/memory:flex-nowrap" role="tablist">
          {(files ?? []).map((file) => {
            const active = file.name === selected;
            return (
              <button
                key={file.name}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => {
                  if (file.name !== selected) open(file.name);
                }}
                title={t(`claw.memory.descriptions.${DESCRIPTION_KEYS[file.name]}` as TranslationKey)}
                className="flex cursor-pointer items-center gap-2 rounded-full px-3 py-1.5 text-left text-sm text-muted-foreground transition-colors hover:bg-muted/60 hover:text-foreground aria-selected:bg-muted aria-selected:text-foreground"
                data-claw-file={file.name}
              >
                <HugeiconsIcon icon={File01Icon} strokeWidth={1.75} className="size-4 shrink-0" />
                <span
                  className={cn(
                    "truncate",
                    file.cap != null && file.size > file.cap && "text-amber-600 dark:text-amber-400",
                  )}
                >
                  {file.name}
                </span>
              </button>
            );
          })}
        </div>
        <div className="flex min-h-[calc(22rem*var(--ui-space-scale,1))] min-w-0 flex-1 flex-col gap-3">
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 px-1">
            <div className="flex min-w-0 flex-1 flex-col gap-0.5">
              <span className="text-sm font-medium text-foreground">{selected}</span>
              <span className="truncate text-ui-13 text-muted-foreground">
                {t(`claw.memory.descriptions.${DESCRIPTION_KEYS[selected]}` as TranslationKey)}
              </span>
            </div>
            <span className="flex items-center gap-2">
              {state === "saved" ? (
                <span className="flex items-center gap-1 text-xs text-muted-foreground">
                  <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={1.75} className="size-3.5" />
                  {t("claw.memory.saved")}
                </span>
              ) : dirty ? (
                <span className="text-xs text-muted-foreground">{t("claw.memory.unsaved")}</span>
              ) : null}
              <Button size="sm" variant="ghost" disabled={!dirty} onClick={() => opened && setDraft(opened.text)}>
                {t("claw.memory.revert")}
              </Button>
              <Button size="sm" variant="primary" disabled={!dirty || state === "saving"} onClick={() => void save()}>
                {state === "saving" ? <Spinner className="size-3.5" /> : null}
                {state === "saving" ? t("claw.memory.saving") : t("claw.memory.save")}
              </Button>
            </span>
          </div>
          {state === "conflict" ? (
            <div className="flex flex-wrap items-center gap-3 rounded-2xl bg-amber-500/10 px-4 py-3 text-sm text-amber-800 dark:text-amber-300" data-claw-conflict="">
              <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-4 shrink-0" />
              <span className="min-w-0 flex-[1_1_14rem]">{t("claw.memory.conflict", { name })}</span>
              <Button size="sm" variant="outline" onClick={() => open(selected)}>
                {t("claw.memory.loadTheirs")}
              </Button>
              <Button size="sm" variant="dark" onClick={() => void save(true)}>
                {t("claw.memory.keepMine")}
              </Button>
            </div>
          ) : null}
          {state === "loading" && opened?.name !== selected ? (
            <div className="flex flex-1 items-center justify-center">
              <Spinner className="size-5" />
            </div>
          ) : (
            <Textarea
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === "s") {
                  event.preventDefault();
                  if (dirty) void save();
                }
              }}
              spellCheck={false}
              fieldSizing="fixed"
              aria-label={selected}
              className="min-h-0 flex-1 rounded-2xl border-0 bg-muted px-5 py-4 font-mono text-ui-13 leading-relaxed md:text-ui-13 dark:bg-muted/40 dark:focus-visible:bg-muted/60"
              data-claw-editor=""
            />
          )}
          <div className="flex flex-wrap items-center justify-end gap-2 px-1 text-xs text-muted-foreground">
            {state === "error" && (loadFailed !== null || error) ? (
              <span className="mr-auto text-destructive">
                {loadFailed !== null
                  ? `${t("claw.memory.loadFailed", { file: selected })} (${loadFailed})`
                  : error}
              </span>
            ) : null}
            {overCap && opened?.cap != null ? (
              <span className="text-amber-600 dark:text-amber-400">{t("claw.memory.overCap", { name })}</span>
            ) : null}
            {nearCap && !dirty && opened?.cap != null ? (
              <Button
                size="xs"
                variant="ghost"
                className="rounded-full"
                onClick={() =>
                  ask(t("claw.memory.tidyPrompt", { file: opened.name, cap: kb(opened.cap ?? 0) }))
                }
                data-claw-tidy=""
              >
                {t("claw.memory.tidy", { name })}
              </Button>
            ) : null}
            <span
              className={cn("tabular-nums", overCap && "text-amber-600 dark:text-amber-400")}
              title={opened?.cap != null ? t("claw.memory.size", { size: kb(bytes), cap: kb(opened.cap), name }) : undefined}
            >
              {t("claw.memory.sizeNoCap", { size: kb(bytes) })}
              {opened?.cap != null ? ` / ${kb(opened.cap)}` : null}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
