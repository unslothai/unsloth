// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import type { AttachmentSource } from "@/components/assistant-ui/use-attachment-source";
import { authFetch } from "@/features/auth";
import {
  attachmentBodyText,
  fetchChatAttachmentBlob,
  isPastedTextContent,
  isPastedTextFile,
  parseAttachmentText,
  pastedTextOpening,
  pastedTextTitle,
} from "@/features/chat";
import { translate } from "@/i18n";
import { canShowFile, openFileInBrowser } from "@/features/browser";
import { isStudioUrl } from "@/lib/api-base";
import { urlToBlob } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { useAuiState } from "@assistant-ui/react";
import { Slot } from "radix-ui";
import {
  type ComponentProps,
  type FC,
  type PropsWithChildren,
  type ReactElement,
  useCallback,
  useContext,
  useLayoutEffect,
  useRef,
} from "react";
import { AttachmentBrowserOpenContext } from "./attachment-browser-open-context";
import { FileContextMenu } from "./link-context-menu";
import {
  isExtracted,
  isSentText,
  keepsOriginal,
  sentFile,
  sentText,
  storedOriginal,
  textName,
} from "./sent-attachment-file";

type Opened = { blob: Blob; plainText?: boolean; original?: () => Promise<File | null> };

// Documents, text and videos open as tabs; images and audio keep the lightbox.
const OPENS_IN_BROWSER: ReadonlySet<AttachmentSource["kind"]> = new Set(["document", "text", "video"]);

function localLoader(source: AttachmentSource): (() => Promise<Opened>) | null {
  const { file, text } = source;
  // Copied: the tab can outlive the composer's File.
  if (file) return () => file.arrayBuffer().then((data) => ({ blob: new Blob([data], { type: file.type }) }));
  switch (source.kind) {
    case "video": {
      // A sent clip is only its base64 part until someone opens it.
      const { video, src } = source;
      const url = video ? (video.data.startsWith("data:") ? video.data : `data:${video.mimeType};base64,${video.data}`) : src;
      if (!url) return null;
      // Not fetch(): connect-src allows no data:, so a packaged or served build refuses it.
      return () => urlToBlob(url).then((blob) => ({ blob }));
    }
    case "document":
      return !source.hasOriginal && text !== undefined
        ? () => Promise.resolve({ blob: new Blob([attachmentBodyText(text)], { type: "text/plain" }), plainText: true })
        : null;
    default:
      return text === undefined
        ? null
        : () => Promise.resolve({ blob: sentText(source), plainText: isExtracted(source) });
  }
}

function pasteTitle({ file, text }: AttachmentSource): string | undefined {
  if (!(file ? isPastedTextFile(file) : isPastedTextContent(text))) return undefined;
  return pastedTextTitle(pastedTextOpening(file, text)) || translate("chatComposer.attachment.pasted");
}

function opener(source: AttachmentSource, id: string, load: () => Promise<Opened>) {
  return () =>
    void load()
      .then(({ blob, plainText, original }) => {
        const name = source.name || "attachment";
        const pasted = pasteTitle(source);
        if (pasted) {
          openFileInBrowser({ blob, name, contentType: "text/plain", plainText: true, key: `${id}:${name}`, pasteTitle: pasted });
          return;
        }
        // Extracted text, not the original bytes, so name and type it as text.
        openFileInBrowser({
          blob,
          name: plainText ? textName(name) : name,
          contentType: plainText ? "text/plain" : source.contentType || blob.type,
          plainText,
          key: `${id}:${source.name}`,
          original,
        });
      })
      .catch(() => toast.error(`Could not open ${source.name || "attachment"}`));
}

const OpenerProvider: FC<PropsWithChildren<{ open: () => void }>> = ({ open, children }) => {
  const openRef = useRef(open);
  useLayoutEffect(() => {
    openRef.current = open;
  });
  const stable = useCallback(() => openRef.current(), []);
  return <AttachmentBrowserOpenContext.Provider value={stable}>{children}</AttachmentBrowserOpenContext.Provider>;
};

const SentOriginalProvider: FC<PropsWithChildren<{ source: AttachmentSource; attachmentId: string }>> = ({
  source,
  attachmentId,
  children,
}) => {
  const messageId = useAuiState(({ message }) => message.id);
  // Attachment ids are only unique within their message.
  const open = opener(source, `${messageId}:${attachmentId}`, async () => {
    const original = () => storedOriginal(source, messageId, attachmentId);
    const { kind, name, contentType, text } = source;
    const showsText =
      kind === "text" && text !== undefined && (parseAttachmentText(text).label || canShowFile(name, contentType ?? ""));
    if (showsText) return { blob: sentText(source), plainText: isExtracted(source), original };
    const file = await original();
    return file ? { blob: file } : { blob: sentText(source), plainText: isExtracted(source) };
  });
  return <OpenerProvider open={open}>{children}</OpenerProvider>;
};

export const AttachmentBrowserOpenProvider: FC<PropsWithChildren<{ source: AttachmentSource }>> = ({
  source,
  children,
}) => {
  const attachmentId = useAuiState(({ attachment }) => attachment.id);
  if (!OPENS_IN_BROWSER.has(source.kind)) return children;
  const load = keepsOriginal(source) ? null : localLoader(source);
  if (load) {
    return <OpenerProvider open={opener(source, attachmentId, load)}>{children}</OpenerProvider>;
  }
  if (keepsOriginal(source)) {
    return (
      <SentOriginalProvider source={source} attachmentId={attachmentId}>
        {children}
      </SentOriginalProvider>
    );
  }
  return children;
};

function blobLoader(source: AttachmentSource): (() => Promise<Blob>) | null {
  const { file, src } = source;
  if (file) return () => Promise.resolve(file);
  const local = localLoader(source);
  if (local) return () => local().then(({ blob }) => blob);
  if (src) {
    if (/^(blob|data):/i.test(src)) return () => urlToBlob(src);
    // Only Studio's own URLs get the sign-in; a foreign image must not receive it.
    const request = isStudioUrl(src) ? () => authFetch(src) : () => fetch(src, { credentials: "omit" });
    return () =>
      request().then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.blob();
      });
  }
  return null;
}

type MenuProps = { source: AttachmentSource; children: ReactElement } & Omit<ComponentProps<"button">, "children">;

const AttachmentMenu: FC<MenuProps & { load: () => Promise<Blob>; asFile?: () => Promise<File> }> = ({
  source,
  load,
  asFile,
  children,
  onContextMenu,
  ...rest
}) => {
  const chip = useRef<HTMLElement | null>(null);
  const openInBrowser = useContext(AttachmentBrowserOpenContext) ?? undefined;
  return (
    <FileContextMenu
      file={{
        name: source.name || "attachment",
        contentType: source.contentType,
        load,
        asFile,
        open: () => chip.current?.click(),
        openInBrowser,
      }}
      {...rest}
      onContextMenu={(event) => {
        chip.current = event.currentTarget;
        onContextMenu?.(event as Parameters<NonNullable<typeof onContextMenu>>[0]);
      }}
    >
      {children}
    </FileContextMenu>
  );
};

const SentOriginalMenu: FC<MenuProps> = (props) => {
  const messageId = useAuiState(({ message }) => message.id);
  const attachmentId = useAuiState(({ attachment }) => attachment.id);
  const { source } = props;
  return (
    <AttachmentMenu
      {...props}
      load={blobLoader(source) ?? (() => fetchChatAttachmentBlob(messageId, attachmentId))}
      asFile={() => sentFile(source, messageId, attachmentId)}
    />
  );
};

export const AttachmentFileContextMenu: FC<MenuProps> = ({ source, children, ...rest }) => {
  const load = keepsOriginal(source) ? null : blobLoader(source);
  if (load) {
    const asFile = isSentText(source) ? () => Promise.resolve(sentText(source)) : undefined;
    return (
      <AttachmentMenu source={source} load={load} asFile={asFile} {...rest}>
        {children}
      </AttachmentMenu>
    );
  }
  if (keepsOriginal(source)) {
    return (
      <SentOriginalMenu source={source} {...rest}>
        {children}
      </SentOriginalMenu>
    );
  }
  return <Slot.Root {...rest}>{children}</Slot.Root>;
};
