// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Backports assistant-ui#5119, #5127, #5948 for stale index throws (#10288).

import type { MessageMethods, PartMethods } from "@assistant-ui/core/store";
import { AuiProvider, useAui, useAuiState } from "@assistant-ui/react";
import { Derived } from "@assistant-ui/store";
import { type FC, type PropsWithChildren, useMemo } from "react";

import {
  type TextPartState,
  createStaleSafeMessageResolver,
  textPartOrEmpty,
} from "@/components/assistant-ui/stale-safe-scope-logic";

export const MessageByIndexProvider: FC<
  PropsWithChildren<{ index: number }>
> = ({ index, children }) => {
  const resolve = useMemo(
    () => createStaleSafeMessageResolver<PartMethods, MessageMethods>(index),
    [index],
  );
  const aui = useAui({
    message: Derived({
      source: "thread",
      query: { type: "index", index },
      get: (aui) => resolve(aui.thread()),
    }),
    composer: Derived({
      source: "message",
      query: {},
      get: (aui) => resolve(aui.thread()).composer(),
    }),
  });
  return <AuiProvider value={aui}>{children}</AuiProvider>;
};

export const ComposerAttachmentByIdProvider: FC<
  PropsWithChildren<{ id: string }>
> = ({ id, children }) => {
  const aui = useAui({
    attachment: Derived({
      source: "composer",
      query: { type: "id", id },
      get: (aui) => aui.composer().attachment({ id }),
    }),
  });
  return <AuiProvider value={aui}>{children}</AuiProvider>;
};

export const useMessagePartTextSafe = (): TextPartState =>
  useAuiState((s) => textPartOrEmpty(s.part));
