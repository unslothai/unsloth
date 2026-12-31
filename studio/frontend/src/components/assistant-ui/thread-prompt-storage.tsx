// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  createContext,
  type ReactNode,
  type RefObject,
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

// The first send replaces the welcome composer. Keep drafts and pending saves
// together in one dialog for the lifetime of the mounted runtime thread.
export function ThreadPromptStorage({
  children,
  hideComposer,
}: {
  children: ReactNode;
  hideComposer?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const actions = useRef<ComposerActions | null>(null);
  const value = useMemo(() => ({ actions, setOpen }), []);
  return (
    <ThreadPromptStorageContext.Provider value={value}>
      {children}
      {!hideComposer && (
        <PromptStorageDialog
          open={open}
          onOpenChange={setOpen}
          onUse={(text) => actions.current?.onUse(text)}
          onRunList={(items) => actions.current?.onRunList(items)}
        />
      )}
    </ThreadPromptStorageContext.Provider>
  );
}
