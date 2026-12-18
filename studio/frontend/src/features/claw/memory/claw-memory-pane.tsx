// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Alert02Icon, CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { createWakeDedupe } from "@/lib/wake-dedupe";
import { ClawApiError, getClawFile, listClawFiles, saveClawFile } from "../api";
import { onClawEffect, useClawStore } from "../store";
import type { ClawMemoryFile } from "../types";

const DESCRIPTION_KEYS: Record<string, string> = {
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

interface Opened {
  name: string;
  text: string;
  etag: string;
  cap: number | null;
}

/** The persona and memory files the claw reads every turn, to read and fix by hand. */
export function ClawMemoryPane(): ReactElement {
  const t = useT();
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const [files, setFiles] = useState<ClawMemoryFile[] | null>(null);
  const [selected, setSelected] = useState<string>(() => useClawStore.getState().memoryFile ?? "USER.md");
  const [opened, setOpened] = useState<Opened | null>(null);
  const [draft, setDraft] = useState("");
  const [state, setState] = useState<"idle" | "loading" | "saving" | "saved" | "conflict" | "error">("loading");
  const [error, setError] = useState<string | null>(null);
  // The server's reason when the shown file could not be read.
  const [loadFailed, setLoadFailed] = useState<string | null>(null);
  const loadList = useCallback(() => {
    listClawFiles().then((result) => setFiles(result.files), () => setFiles((current) => current ?? []));
  }, []);
  // Bumped to read the shown file again (after a conflict).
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
  // The pane as last rendered: a check decides on what is on screen when its answer arrives.
  const shown = useRef({ selected, opened, draft, state });
  useLayoutEffect(() => {
    shown.current = { selected, opened, draft, state };
  });
  // Lists the files again and reads the shown one, as a tool, a job or an editor outside Studio
  // may have written it: shown at once, or under unsaved edits the conflict banner.
  const sync = useCallback(() => {
    loadList();
    const { selected: asked, opened: was } = shown.current;
    if (was?.name !== asked) return;
    getClawFile(asked).then(
      (file) => {
        const now = shown.current;
        // Another file picked, or the shown one saved or read again since: this answer is stale.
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
  useEffect(() => {
    // Opened from a link to a given file: that link is used up.
    useClawStore.setState({ memoryFile: null });
    loadList();
    // Checked again when a turn or a job ends, and on coming back to the window, as Studio
    // re-reads the loaded models.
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
  return (
    <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-6 px-6 pb-10 font-heading @container/memory max-sm:px-4 sm:px-10" data-claw-pane="memory">
      <div className="flex flex-col gap-1">
        <h2 className="text-base font-semibold text-foreground">{t("claw.memory.title")}</h2>
        <p className="max-w-3xl text-ui-15 text-muted-foreground">{t("claw.memory.hint", { name })}</p>
      </div>
      <div className="flex min-h-0 flex-1 flex-col gap-4 @3xl/memory:flex-row @3xl/memory:gap-6">
        <div className="flex flex-wrap gap-1 @3xl/memory:w-56 @3xl/memory:shrink-0 @3xl/memory:flex-col @3xl/memory:flex-nowrap" role="tablist">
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
                className="flex max-w-56 cursor-pointer flex-col items-start gap-0.5 rounded-md px-3 py-2 text-left text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground aria-selected:bg-accent aria-selected:text-accent-foreground @3xl/memory:max-w-none"
                data-claw-file={file.name}
              >
                <span
                  className={cn(
                    "text-ui-13p5 font-medium",
                    file.cap != null && file.size > file.cap && "text-amber-600 dark:text-amber-400",
                  )}
                >
                  {file.name}
                </span>
                <span className="text-xs leading-snug text-muted-foreground">
                  {t(`claw.memory.descriptions.${DESCRIPTION_KEYS[file.name]}` as TranslationKey)}
                </span>
              </button>
            );
          })}
        </div>
        <div className="flex min-h-[calc(22rem*var(--ui-space-scale,1))] min-w-0 flex-1 flex-col gap-3">
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            <div className="flex min-w-0 flex-1 flex-col gap-0.5">
              <span className="text-sm font-medium text-foreground">{selected}</span>
              <span className="truncate text-xs text-muted-foreground">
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
              <Button size="sm" variant="outline" disabled={!dirty} onClick={() => opened && setDraft(opened.text)}>
                {t("claw.memory.revert")}
              </Button>
              <Button size="sm" variant="dark" disabled={!dirty || state === "saving"} onClick={() => void save()}>
                {state === "saving" ? <Spinner className="size-3.5" /> : null}
                {state === "saving" ? t("claw.memory.saving") : t("claw.memory.save")}
              </Button>
            </span>
          </div>
          {state === "conflict" ? (
            <div className="flex flex-wrap items-center gap-3 rounded-lg bg-amber-500/10 px-4 py-3 text-sm text-amber-800 dark:text-amber-300" data-claw-conflict="">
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
              // Fills the pane and scrolls: sized to its text, a long file would stretch the pane.
              fieldSizing="fixed"
              aria-label={selected}
              className="min-h-0 flex-1 font-mono text-ui-13 leading-relaxed md:text-ui-13"
              data-claw-editor=""
            />
          )}
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            <span className={cn("tabular-nums", overCap && "text-amber-600 dark:text-amber-400")}>
              {opened?.cap != null
                ? t("claw.memory.size", { size: kb(bytes), cap: kb(opened.cap), name })
                : t("claw.memory.sizeNoCap", { size: kb(bytes) })}
            </span>
            {overCap && opened?.cap != null ? (
              <span className="text-amber-600 dark:text-amber-400">
                · {t("claw.memory.overCap", { cap: kb(opened.cap), name })}
              </span>
            ) : null}
            {state === "error" && (loadFailed !== null || error) ? (
              <span className="ml-auto text-destructive">
                {loadFailed !== null
                  ? `${t("claw.memory.loadFailed", { file: selected })} (${loadFailed})`
                  : error}
              </span>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}
