// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// This module is lazy-loaded: keep every OpenUI import here so a chat that never
// renders generative UI never downloads the component library or its stylesheet.
import "@openuidev/react-ui/index.css";
import "./renderer.css";
import { useTheme } from "@/features/settings";
import {
  type ActionEvent,
  type OpenUIError,
  Renderer,
} from "@openuidev/react-lang";
import { ThemeProvider } from "@openuidev/react-ui";
import { useId, useState } from "react";
import { openUiLibrary } from "./library.ts";
import { openUiDarkTheme, openUiLightTheme } from "./theme.ts";

interface GenerativeUiRendererProps {
  ui: string;
  isStreaming: boolean;
  onAction: (message: string, event: ActionEvent) => void;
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
  const [referenceProblem, setReferenceProblem] = useState<{
    ui: string;
    message: string;
  } | null>(null);

  const handleAction = (event: ActionEvent) => {
    // Only a follow-up chat turn is allowed. @OpenUrl and custom actions are ignored:
    // generated interfaces must not navigate or reach the network on their own.
    if (event.type !== "continue_conversation") return;
    const message = event.humanFriendlyMessage.trim();
    if (message) onAction(message, event);
  };

  return (
    <div className={scope} data-generative-ui-root="">
      <ThemeProvider
        mode={resolved}
        cssSelector={`.${scope}`}
        lightTheme={openUiLightTheme}
        darkTheme={openUiDarkTheme}
      >
        <Renderer
          response={ui}
          library={openUiLibrary}
          isStreaming={isStreaming}
          publishObservability={false}
          onAction={handleAction}
          onError={onError}
          onParseResult={(result) => {
            if (isStreaming || !result) return;
            if (result.meta.incomplete || result.meta.unresolved.length > 0) {
              setReferenceProblem({
                ui,
                message: result.meta.incomplete
                  ? "The generated program ended before it was complete."
                  : "Some generated elements reference values that were never defined.",
              });
            } else {
              setReferenceProblem(null);
            }
          }}
        />
        {!isStreaming && referenceProblem?.ui === ui && (
          <p role="status" className="unsloth-openui-diagnostic">
            {referenceProblem.message}
          </p>
        )}
      </ThemeProvider>
    </div>
  );
}
