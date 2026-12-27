// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import { useDetachThreadFromBottom } from "@/components/assistant-ui/use-intent-aware-autoscroll";
import { Button } from "@/components/ui/button";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { authFetch } from "@/features/auth";
import { openHtmlInBrowser } from "@/features/browser";
import { useT } from "@/i18n";
import { StopIcon } from "@/lib/media-control-icons";
import { downloadFile } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { InternetIcon, LayoutAlignRightIcon, Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useCallback, useEffect, useLayoutEffect } from "react";
import {
  ARTIFACT_CARD_ICON_DISC_CLASS,
  ARTIFACT_CARD_SURFACE_CLASS,
  ARTIFACT_CARD_TEXT_CLASS,
  ARTIFACT_CARD_TITLE_CLASS,
} from "../artifacts/artifact-card-chrome";
import { buildPageFixPrompt } from "../artifacts/canvas-console";
import type { LiveFence } from "../artifacts/html-fences";
import { needsNode } from "../artifacts/react-preview/node-availability";
import { getArtifactFilename } from "../artifacts/types";
import { CodeWithNote, LiveActions, LiveButton, useCodeView } from "./live-actions";
import { LiveExpand, useExpansion } from "./live-expand";
import { LivePageFrame } from "./live-page-frame";
import { useLiveReply } from "./live-reply";
import { fileNameOf } from "./live-text";
import { useAddToMessageBox } from "./message-box";
import type { PageLine, PageView } from "./page-manager";
import { type PageFault, withPictures } from "./python-page";
import { useLivePage } from "./use-live-page";

const HOSTS_SHOWN = 3;

function hostList(hosts: readonly string[]): string {
  return hosts.slice(0, HOSTS_SHOWN).join(", ") + (hosts.length > HOSTS_SHOWN ? "…" : "");
}

function useLineText(): (line: PageLine | { fault: PageFault; name: string }) => string {
  const t = useT();
  return (line) => {
    if ("fault" in line) {
      return line.fault === "failed" ? t("liveReplies.failed") : t(`liveReplies.page.${line.fault}`, { name: line.name });
    }
    if (line.line === "leftAddress") return t("liveReplies.page.leftAddress", { address: line.address });
    if (line.line === "unavailable") {
      return needsNode(line.reason) ? t("browser.file.reactNeedsNode") : t("browser.file.reactFailed");
    }
    return t(`liveReplies.page.${line.line}`);
  };
}

function PageCard({
  title,
  note,
  busy,
  height,
  children,
}: {
  title: string;
  note: string;
  busy: boolean;
  height?: number;
  children: ReactNode;
}) {
  return (
    <div className={cn(ARTIFACT_CARD_SURFACE_CLASS, "flex-wrap")} style={{ minHeight: height }}>
      {busy && (
        <span
          aria-hidden={true}
          className="artifact-card-shimmer pointer-events-none absolute inset-0 z-0 motion-reduce:hidden"
        />
      )}
      <span aria-hidden={true} className={ARTIFACT_CARD_ICON_DISC_CLASS}>
        <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className="size-6 text-control-accent" />
      </span>
      <span className={cn(ARTIFACT_CARD_TEXT_CLASS, "basis-44")}>
        <span dir="auto" className={cn(ARTIFACT_CARD_TITLE_CLASS, "max-w-full justify-self-start")}>
          {title}
        </span>
        <span className="text-muted-foreground text-sm leading-snug">
          {busy ? <span className="shimmer motion-reduce:animate-none">{note}</span> : note}
        </span>
      </span>
      <div className="relative flex items-center gap-1.5">{children}</div>
    </div>
  );
}

function Note({ text, children }: { text: ReactNode; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <span className="min-w-0 break-words">{text}</span>
      <span className="flex gap-1.5">{children}</span>
    </div>
  );
}

function PageNotes({
  view: { frame, built, errors, hosts, sites },
  onFix,
  onCode,
  onOpenBeside,
}: {
  view: PageView;
  onFix: () => void;
  onCode: () => void;
  onOpenBeside: () => void;
}) {
  const t = useT();
  const [error] = errors;
  const where = !error?.line
    ? ""
    : error.column
      ? t("settings.chat.artifacts.errorLocation", { line: error.line, column: error.column })
      : t("settings.chat.artifacts.errorLine", { line: error.line });
  const library = built?.missing.map(({ name }) => name).join(", ");
  const needs = library
    ? t("liveReplies.page.missingLibrary", { library })
    : hosts.length > 0 && !frame?.network
      ? t("liveReplies.page.needsNetwork", { hosts: hostList(hosts) })
      : sites.length > 0
        ? t("liveReplies.page.otherSite", { hosts: hostList(sites) })
        : null;
  return (
    <div role="status" className="grid min-w-0 flex-1 grid-cols-1 gap-2 py-1.5 text-muted-foreground text-sm">
      {needs && (
        <Note text={needs}>
          <Button size="xs" onClick={onOpenBeside}>
            {t("liveReplies.page.openBeside")}
          </Button>
        </Note>
      )}
      {error && (
        <Note
          text={
            error.prompt ? (
              t("liveReplies.page.usesPrompt")
            ) : (
              <>
                <span className="block text-foreground">
                  {errors.length === 1
                    ? t("settings.chat.artifacts.errorTitle")
                    : t("settings.chat.artifacts.errorTitlePlural", { count: errors.length })}
                </span>
                <span className="line-clamp-3">
                  <bdi>{error.text}</bdi>
                  {where && ` (${where})`}
                </span>
              </>
            )
          }
        >
          <Button size="xs" title={t("settings.chat.artifacts.errorHint")} onClick={onFix}>
            {t("settings.chat.artifacts.errorBannerAction")}
          </Button>
          <Button size="xs" variant="ghost" onClick={onCode}>
            {t("chatFiles.summary.code")}
          </Button>
        </Note>
      )}
    </div>
  );
}

export default function LivePage({
  fence,
  code: codeOf,
  counted,
}: {
  fence: LiveFence;
  code: (source: string) => ReactNode;
  counted?: boolean;
}) {
  const t = useT();
  const lineText = useLineText();
  const addToMessageBox = useAddToMessageBox();
  const { messageId, running: writing } = useLiveReply() ?? { messageId: "", running: true };
  const { place, showCode, setShowCode, keepFocus } = useCodeView();
  const detachFromBottom = useDetachThreadFromBottom();
  const expansion = useExpansion();
  const { open: expanded, close } = expansion;
  const { page, view, height, placeHeight, onScreen, title, source, lang, file, fault, loadAgain } = useLivePage(
    fence,
    place,
    expanded,
  );
  const { state, line, frame, built, ground, themed, errors } = view;
  const running = state === "running";

  useEffect(() => {
    if (!running) close();
  }, [running, close]);
  // A page that grows under the reader's hand grows downwards.
  useLayoutEffect(() => {
    const inside = document.activeElement;
    if (running && inside?.tagName === "IFRAME" && place.current?.contains(inside)) detachFromBottom();
  }, [running, height, place, detachFromBottom]);

  const askModel = useCallback(
    (text: string) => {
      close();
      addToMessageBox(text);
    },
    [close, addToMessageBox],
  );
  const run = () => {
    if (fault) loadAgain();
    else page?.run();
    keepFocus();
  };
  const stop = () => {
    page?.stop();
    keepFocus();
  };
  const startOver = () => {
    page?.startOver();
    keepFocus();
  };
  const standalone = async (text: string) => {
    const { pageFile } = await import("./prepare-page");
    return pageFile({ source: text, lang, title });
  };
  const openBeside = () => {
    const key = `live:${page?.id.pageKey}:${messageId}`;
    const name = file ? fileNameOf(file.file) : `${title}.html`;
    const sandbox = file ? { sessionId: file.sessionId, file: file.file } : undefined;
    standalone(source).then(
      (code) => openHtmlInBrowser({ key, name, code, sandbox }),
      () => toast.error(t("browser.file.reactFailed")),
    );
  };
  const download = async () => {
    const text = file ? await withPictures(source, file, authFetch) : source;
    const name = file ? fileNameOf(file.file) : getArtifactFilename({ title });
    await downloadFile(await standalone(text), name, "text/html;charset=utf-8");
  };

  const runButton = (
    <Button size="sm" onClick={run}>
      {t("settings.data.fineTuneRunAction")}
    </Button>
  );
  if (state === "stopped" && line?.line === "unavailable") {
    return (
      <div ref={place} tabIndex={-1} className="outline-none">
        <CodeWithNote
          code={codeOf(source)}
          note={
            <>
              <span>{lineText(line)}</span>
              {runButton}
            </>
          }
        />
      </div>
    );
  }
  const note = writing
    ? t("settings.voice.readAloud.preparingAction")
    : fault
      ? lineText({ fault, name: title })
      : line
        ? lineText(line)
        : t("shell.search.loading");
  return (
    <div
      ref={place}
      role="group"
      aria-label={title}
      tabIndex={-1}
      className={cn("aui-live relative my-4 outline-none", (showCode || !running) && "overflow-y-clip")}
      data-chat-snippet={counted || showCode || fence.source.trim() === "" ? undefined : ""}
    >
      <span role="status" className="sr-only">
        {line?.line === "noAnswer" || line?.line === "leftAddress" ? note : ""}
      </span>
      {showCode ? (
        <CodeWithNote
          code={codeOf(source)}
          note={
            <Button size="xs" onClick={() => setShowCode(false)}>
              {t("liveReplies.page.show")}
            </Button>
          }
        />
      ) : (
        !running && (
          <PageCard
            title={title}
            note={note}
            busy={writing || (state === "loading" && !line && !fault)}
            height={placeHeight}
          >
            {(state === "stopped" || fault === "failed") && runButton}
            {!fault && (
              <Button size="sm" variant="ghost" onClick={() => setShowCode(true)}>
                {t("chatFiles.summary.code")}
              </Button>
            )}
          </PageCard>
        )
      )}
      {page && frame && (
        // Behind its code or its card the page stays as it is. Without its box it would load again.
        <div
          inert={showCode || !running}
          className={cn(
            "transition-opacity duration-200 ease-out motion-reduce:transition-none",
            showCode ? "invisible absolute inset-x-0 top-0" : !running && "absolute inset-x-0 top-0 opacity-0",
          )}
        >
          <LiveExpand
            title={title}
            expansion={expansion}
            buttons={
              <Button size="sm" variant="outline" onClick={stop}>
                {t("settings.voice.readAloud.stopAction")}
              </Button>
            }
          >
            <div className={cn(expanded && "min-h-0 flex-1 px-3 pb-3")}>
              <LivePageFrame
                key={frame.id}
                page={page}
                frame={frame}
                built={built}
                ground={ground}
                themed={themed}
                title={title}
                height={expanded ? "100%" : height}
                animated={onScreen && !showCode}
                onAsk={askModel}
                onLeave={keepFocus}
              />
            </div>
          </LiveExpand>
        </div>
      )}
      {placeHeight !== undefined && !showCode && <div className="aui-live-below" />}
      {page && running && !showCode && (
        <div className="aui-live-below">
          <PageNotes
            view={view}
            onFix={() => askModel(buildPageFixPrompt(title, errors, lang, file?.file))}
            onCode={() => setShowCode(true)}
            onOpenBeside={openBeside}
          />
          <LiveActions
            source={source}
            onCode={() => setShowCode(true)}
            onDownload={download}
            onExpand={expansion.expand}
            more={
              <>
                <DropdownMenuItem onSelect={startOver}>
                  <HugeiconsIcon icon={Refresh01Icon} strokeWidth={1.75} />
                  {t("liveReplies.page.startOver")}
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={openBeside}>
                  <HugeiconsIcon icon={LayoutAlignRightIcon} strokeWidth={1.75} />
                  {t("liveReplies.page.openBeside")}
                </DropdownMenuItem>
              </>
            }
          >
            <LiveButton label={t("settings.voice.readAloud.stopAction")} onClick={stop}>
              <HugeiconsIcon icon={StopIcon} className="size-3.5 fill-current" />
            </LiveButton>
          </LiveActions>
        </div>
      )}
    </div>
  );
}
