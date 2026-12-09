// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// This module is lazy-loaded: keep every OpenUI import here so a chat that never
// renders generative UI never downloads the component library or its stylesheet.
import "@openuidev/react-ui/index.css";
import { useTheme } from "@/features/settings";
import {
  type ActionEvent,
  type OpenUIError,
  Renderer,
} from "@openuidev/react-lang";
import { ThemeProvider } from "@openuidev/react-ui";
import { useId } from "react";
import { openUiLibrary } from "./library.ts";

interface GenerativeUiRendererProps {
  ui: string;
  isStreaming: boolean;
  onAction: (message: string) => void;
  onError: (errors: readonly OpenUIError[]) => void;
}

export default function GenerativeUiRenderer({
  ui,
  isStreaming,
  onAction,
  onError,
}: GenerativeUiRendererProps) {
  const { resolved } = useTheme();
  const scope = `unsloth-openui-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;

  const handleAction = (event: ActionEvent) => {
    // Only a follow-up chat turn is allowed. @OpenUrl and custom actions are ignored:
    // generated interfaces must not navigate or reach the network on their own.
    if (event.type !== "continue_conversation") return;
    const message = event.humanFriendlyMessage.trim();
    if (message.length > 0) onAction(message);
  };

  return (
    <div className={scope} data-generative-ui-root="">
      <ThemeProvider mode={resolved} cssSelector={`.${scope}`}>
        <Renderer
          response={ui}
          library={openUiLibrary}
          isStreaming={isStreaming}
          onAction={handleAction}
          onError={(errors) => onError(errors)}
        />
      </ThemeProvider>
    </div>
  );
}
