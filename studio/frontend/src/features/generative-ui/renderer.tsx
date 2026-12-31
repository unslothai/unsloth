// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// This module is lazy-loaded: keep every OpenUI import here so a chat that never
// renders generative UI never downloads the component library or its stylesheet.
// Load the allowed components and their dependencies in package order. The
// full sheet includes an unused agent chat shell with expensive :has() rules.
import "@openuidev/react-ui/defaults.css";
import "@openuidev/react-ui/styles/button.css";
import "@openuidev/react-ui/styles/buttons.css";
import "@openuidev/react-ui/styles/calendar.css";
import "@openuidev/react-ui/styles/callout.css";
import "@openuidev/react-ui/styles/card.css";
import "@openuidev/react-ui/styles/cardHeader.css";
import "@openuidev/react-ui/styles/charts.css";
import "@openuidev/react-ui/styles/checkBoxGroup.css";
import "@openuidev/react-ui/styles/checkBoxItem.css";
import "@openuidev/react-ui/styles/chips.css";
import "@openuidev/react-ui/styles/citation.css";
import "@openuidev/react-ui/styles/codeBlock.css";
import "@openuidev/react-ui/styles/datePicker.css";
import "@openuidev/react-ui/styles/formControl.css";
import "@openuidev/react-ui/styles/iconButton.css";
import "@openuidev/react-ui/styles/inlineHeader.css";
import "@openuidev/react-ui/styles/inlineMarkdownRenderer.css";
import "@openuidev/react-ui/styles/input.css";
import "@openuidev/react-ui/styles/label.css";
import "@openuidev/react-ui/styles/markDownRenderer.css";
import "@openuidev/react-ui/styles/optionCards.css";
import "@openuidev/react-ui/styles/radioGroup.css";
import "@openuidev/react-ui/styles/radioItem.css";
import "@openuidev/react-ui/styles/select.css";
import "@openuidev/react-ui/styles/separator.css";
import "@openuidev/react-ui/styles/skeleton.css";
import "@openuidev/react-ui/styles/slider.css";
import "@openuidev/react-ui/styles/sourceFaviconImage.css";
import "@openuidev/react-ui/styles/sources.css";
import "@openuidev/react-ui/styles/table.css";
import "@openuidev/react-ui/styles/tag.css";
import "@openuidev/react-ui/styles/textArea.css";
import "@openuidev/react-ui/styles/textContentWrapper.css";
import "./renderer.css";
import { useTheme } from "@/features/settings";
import {
  type ActionEvent,
  type OpenUIError,
  Renderer,
} from "@openuidev/react-lang";
import { ThemeProvider } from "@openuidev/react-ui";
import { useId, useState } from "react";
import { FormSubmissions, openUiLibrary } from "./library.ts";
import { openUiDarkTheme, openUiLightTheme } from "./theme.ts";

interface GenerativeUiRendererProps {
  ui: string;
  isStreaming: boolean;
  onAction: (message: string, event: ActionEvent) => void;
  onError: (errors: readonly OpenUIError[]) => void;
}

// OpenUI also turns bare addresses in nested Markdown into links, bypassing
// onAction. Strip destinations on mount and on streamed or reactive updates.
function disableMarkdownLinks(root: HTMLDivElement | null) {
  if (!root) return;
  const strip = () => {
    for (const link of root.querySelectorAll("a[href]")) {
      link.removeAttribute("href");
      link.classList.remove("openui-markdown-renderer-link");
    }
  };
  strip();
  const observer = new MutationObserver(strip);
  observer.observe(root, { childList: true, subtree: true, attributeFilter: ["href"] });
  return () => observer.disconnect();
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

  const [submissions] = useState<FormSubmissions>(() => new Map());
  const handleAction = (event: ActionEvent) => {
    // Only a follow-up chat turn is allowed. @OpenUrl and custom actions are ignored:
    // generated interfaces must not navigate or reach the network on their own.
    if (event.type !== "continue_conversation") return;
    const message = event.humanFriendlyMessage.trim();
    if (!message) return;
    const submission = event.formName
      ? submissions.get(event.formName)?.()
      : undefined;
    onAction(message, {
      ...event,
      formName: submission?.formName,
      formState: submission?.formState,
    });
  };

  return (
    <div ref={disableMarkdownLinks} className={scope} data-generative-ui-root="">
      <ThemeProvider
        mode={resolved}
        cssSelector={`.${scope}`}
        lightTheme={openUiLightTheme}
        darkTheme={openUiDarkTheme}
      >
        <FormSubmissions.Provider value={submissions}>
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
        </FormSubmissions.Provider>
        {!isStreaming && referenceProblem?.ui === ui && (
          <p role="status" className="unsloth-openui-diagnostic">
            {referenceProblem.message}
          </p>
        )}
      </ThemeProvider>
    </div>
  );
}
