// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { listProjectFiles, searchProjectFiles } from "@/features/chat/api/chat-api";
import { projectFile } from "@/features/chat/api/project-file";
import { ChatFileIcon } from "@/features/chat/components/chat-file-icon";
import { splitProjectPath } from "@/features/chat/utils/project-files";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { toast } from "@/lib/toast";
import { type RefObject, useEffect, useLayoutEffect, useMemo, useState } from "react";
import { PlusItemText, type usePlusMenuSearch } from "./plus-menu-parts";
import { pathMatches, pathStartsWith } from "./plus-search-match";
import { withWord } from "./skill-mention-token";

const MAX_FILE_ROWS = 6;
const SEARCH_DELAY_MS = 120;

type Found = { key: string; paths: string[] };

/** Files of the project's folder for the open panel: the search's, or after a bare @ those of its top folder. */
export function usePlusProjectFiles({ query, viaAt, highlightFirst }: ReturnType<typeof usePlusMenuSearch>): {
  files: string[];
  first: boolean;
  pending: boolean;
} {
  const projectId = useChatRuntimeStore((s) => s.activeProjectId);
  const [found, setFound] = useState<Found | null>(null);
  const key = projectId && (query || viaAt) ? `${projectId}\n${query}` : null;
  useEffect(() => {
    if (!key || !projectId) {
      setFound(null);
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    const timer = window.setTimeout(
      () => {
        const load = query
          ? searchProjectFiles(projectId, query, signal, MAX_FILE_ROWS).then(({ results }) => results.map((file) => file.path))
          : listProjectFiles(projectId, "", false, signal).then(({ entries }) =>
              entries.flatMap((entry) => (entry.kind === "file" ? [entry.name] : [])),
            );
        void load
          // A missing folder is reported by the project page; here it only means no rows.
          .catch(() => [])
          .then((paths) => {
            if (!signal.aborted) setFound({ key, paths: paths.slice(0, MAX_FILE_ROWS) });
          });
      },
      query ? SEARCH_DELAY_MS : 0,
    );
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [key, projectId, query]);
  const files = useMemo(() => {
    if (!key || !found || !found.key.startsWith(`${projectId}\n`)) return [];
    // Until the new results arrive, keep those of the last ones that still fit, so Enter never picks a wrong file.
    return found.key === key ? found.paths : found.paths.filter((path) => pathMatches(path, query));
  }, [key, found, projectId, query]);
  useLayoutEffect(highlightFirst, [files, highlightFirst]);
  return {
    files,
    first: !query || files.some((path) => pathStartsWith(path, query)),
    pending: key !== null && found?.key !== key,
  };
}

/** Names a picked file in the draft, where the search was typed, and hands the file over to attach. */
export async function pickProjectFile(
  path: string,
  inputRef: RefObject<HTMLTextAreaElement | null>,
  setText: (text: string) => void,
  attach: (file: File) => unknown,
): Promise<void> {
  const { activeProjectId: projectId } = useChatRuntimeStore.getState();
  if (!projectId) return;
  const input = inputRef.current;
  const next = withWord(input?.value ?? "", path);
  setText(next);
  requestAnimationFrame(() => {
    input?.focus();
    input?.setSelectionRange(next.length, next.length);
  });
  try {
    const file = await projectFile(projectId, path);
    if (useChatRuntimeStore.getState().activeProjectId === projectId) await attach(file);
  } catch (error) {
    toast.error(error instanceof Error ? error.message : String(error));
  }
}

export function PlusFileRows({ files, onPick }: { files: readonly string[]; onPick: (path: string) => void }) {
  return files.map((path) => {
    const { dir, name } = splitProjectPath(path);
    return (
      <DropdownMenuItem key={`file:${path}`} title={path} onSelect={() => onPick(path)}>
        <ChatFileIcon file={{ id: path, name, kind: "file", messageId: null, prompt: null }} />
        <PlusItemText
          label={<span className="block max-w-[calc(240px*var(--ui-space-scale,1))] truncate">{name}</span>}
          description={dir ? <span className="block max-w-[calc(240px*var(--ui-space-scale,1))] truncate">{dir}</span> : undefined}
        />
      </DropdownMenuItem>
    );
  });
}
