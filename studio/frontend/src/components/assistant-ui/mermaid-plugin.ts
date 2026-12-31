// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  DiagramPlugin,
  MermaidConfig,
  MermaidInstance,
} from "@streamdown/mermaid";

// Mermaid's secure keys + CSS that can load url()
const SECURE_KEYS = [
  "secure",
  "securityLevel",
  "startOnLoad",
  "maxTextSize",
  "suppressErrorRendering",
  "maxEdges",
  "themeCSS",
  "fontFamily",
  "altFontFamily",
];

let stock: DiagramPlugin | null = null;
let loading: Promise<DiagramPlugin> | null = null;
let pendingConfig: MermaidConfig | undefined;

const VIEWER_CONTENT = 'body > [role="button"] > [role="presentation"]';

// Streamdown stops every keydown in its viewer's content, so Escape is lost once a zoom button has focus.
function closeViewerOnEscape(event: KeyboardEvent): void {
  if (event.key !== "Escape" || !(event.target instanceof Element)) return;
  const viewer = event.target.closest(VIEWER_CONTENT)?.parentElement;
  if (!viewer) return;
  event.stopPropagation();
  viewer.querySelector<HTMLButtonElement>(":scope > button")?.click();
}

function loadStock(): Promise<DiagramPlugin> {
  if (!loading) {
    loading = import("@streamdown/mermaid").then(({ createMermaidPlugin }) => {
      stock = createMermaidPlugin({ config: { secure: SECURE_KEYS } });
      if (pendingConfig) {
        stock.getMermaid(pendingConfig);
      }
      pendingConfig = undefined;
      // Not on window: the find bar and update popup stop the key there first.
      globalThis.document?.addEventListener?.("keydown", closeViewerOnEscape, true);
      return stock;
    });
    loading.catch(() => {
      loading = null;
    });
  }
  return loading;
}

const lazyInstance: MermaidInstance = {
  initialize(config) {
    if (stock) {
      stock.getMermaid().initialize(config);
    } else {
      pendingConfig = config;
    }
  },
  async render(id, source) {
    const [instance, { stripRemoteDiagramImages }] = await Promise.all([
      loadStock().then((plugin) => plugin.getMermaid()),
      import("./mermaid-guard.ts"),
    ]);
    return instance.render(id, stripRemoteDiagramImages(source));
  },
};

/** Package imports only. */
export const mermaid: DiagramPlugin = {
  name: "mermaid",
  type: "diagram",
  language: "mermaid",
  getMermaid(config) {
    if (config) {
      lazyInstance.initialize(config);
    }
    return lazyInstance;
  },
};
