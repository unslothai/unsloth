// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAuiState } from "@assistant-ui/react";
import {
  createContext,
  memo,
  type ReactNode,
  type RefObject,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
} from "react";
import { PromptStorageDialog } from "@/features/chat/prompt-storage/prompt-storage-dialog";

type ComposerActions = {
  onUse: (text: string) => void;
  onRunList: (items: string[]) => void;
};

export const ThreadPromptStorageContext = createContext<{
  actions: RefObject<ComposerActions | null>;
  setOpen: (open: boolean) => void;
} | null>(null);

const MemoPromptStorageDialog = memo(PromptStorageDialog);

function ThreadPromptStorageHost({ children }: { children: ReactNode }) {
  // null skips mounting until first open; boolean keeps drafts across close and composer swaps.
  const [openState, setOpenState] = useState<boolean | null>(null);
  const actions = useRef<ComposerActions | null>(null);
  const setOpen = useCallback((next: boolean) => {
    setOpenState((prev) => (next ? true : prev === null ? null : false));
  }, []);
  const onUse = useCallback((text: string) => actions.current?.onUse(text), []);
  const onRunList = useCallback(
    (items: string[]) => actions.current?.onRunList(items),
    [],
  );
  const value = useMemo(() => ({ actions, setOpen }), [setOpen]);
  return (
    <ThreadPromptStorageContext.Provider value={value}>
      {children}
      {openState !== null && (
        <MemoPromptStorageDialog
          open={openState}
          onOpenChange={setOpen}
          onUse={onUse}
          onRunList={onRunList}
        />
      )}
    </ThreadPromptStorageContext.Provider>
  );
}

export function ThreadPromptStorage({
  children,
  hideComposer,
}: {
  children: ReactNode;
  hideComposer?: boolean;
}) {
  const inherited = useContext(ThreadPromptStorageContext);
  if (hideComposer || inherited) return children;
  return <ThreadPromptStorageHost>{children}</ThreadPromptStorageHost>;
}

export function RuntimeThreadPromptStorage({
  children,
}: {
  children: ReactNode;
}) {
  const runtimeThreadId = useAuiState(({ threadListItem }) => threadListItem.id);
  return (
    <ThreadPromptStorage key={runtimeThreadId}>{children}</ThreadPromptStorage>
  );
}
