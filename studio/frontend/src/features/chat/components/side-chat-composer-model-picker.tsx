// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ComposerModelPickerContext, useComposerModelPickerSource } from "@/components/assistant-ui/composer-model-picker/context";
import { type ReactNode, useMemo, useState } from "react";

export function SideChatComposerModelPickerProvider({
  active,
  onOpen,
  children,
}: {
  active: boolean;
  onOpen: () => void;
  children: ReactNode;
}) {
  const shared = useComposerModelPickerSource();
  const [open, setOpen] = useState(false);
  if (!active && open) setOpen(false);

  const picker = useMemo(() => shared && ({
    ...shared,
    configRequest: null,
    open: active && open,
    onOpenChange(next: boolean) {
      if (active && next && !open) onOpen();
      setOpen(active && next);
    },
  }), [shared, active, open, onOpen]);

  return (
    <ComposerModelPickerContext.Provider value={picker}>
      {children}
    </ComposerModelPickerContext.Provider>
  );
}
