// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback } from "react";
import { useClawView } from "./use-claw-view";

/** Opens Chat with `text` written in the composer, for the owner to read, change and send. */
export function useAskClaw(): (text: string) => void {
  const { setPane } = useClawView();
  const aui = useAui();
  return useCallback(
    (text: string) => {
      setPane("chat");
      aui.composer().setText(text);
      window.setTimeout(
        () =>
          document
            .querySelector<HTMLTextAreaElement>(".aui-composer-input")
            ?.focus(),
        50,
      );
    },
    [aui, setPane],
  );
}
