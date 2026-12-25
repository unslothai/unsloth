// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { useTrainingConfigStore } from "@/features/training";
import { useT } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { toast } from "@/lib/toast";
import { useNavigate } from "@tanstack/react-router";
import { useCallback } from "react";
import {
  applyNotebookStudioMethod,
  studioSupportsNotebook,
  type NotebookStudioMethod,
} from "./notebook-studio-support";

export {
  applyNotebookStudioMethod,
  deviceSupportsNotebook,
  studioSupportsNotebook,
  type NotebookStudioMethod,
} from "./notebook-studio-support";

export interface NotebookCatalogEntry {
  id: string;
  title: string;
  notebook_file: string;
  category: string;
  featured: boolean;
  studio_model: string | null;
  /** Set on the RL / preference recipes Studio can train; the rest of that category stays Colab-only. */
  studio_method?: NotebookStudioMethod | null;
  colab_url: string;
  github_url: string;
}

export interface NotebookCatalogResponse {
  notebooks: NotebookCatalogEntry[];
  categories: string[];
}

export async function fetchNotebookCatalog(
  query?: string,
): Promise<NotebookCatalogResponse> {
  const params = new URLSearchParams();
  const normalizedQuery = query?.trim();
  if (normalizedQuery) {
    params.set("q", normalizedQuery);
  }
  const suffix = params.toString() ? `?${params.toString()}` : "";
  const response = await authFetch(`/api/notebooks${suffix}`);
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
  return (await response.json()) as NotebookCatalogResponse;
}

function normalizeNotebookSearch(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "");
}

export function notebookMatchesQuery(
  notebook: NotebookCatalogEntry,
  query: string,
): boolean {
  const normalizedQuery = normalizeNotebookSearch(query);
  if (!normalizedQuery) return true;
  const haystack = [
    notebook.title,
    notebook.notebook_file,
    notebook.studio_model ?? "",
    notebook.category,
  ]
    .map(normalizeNotebookSearch)
    .join("");
  return haystack.includes(normalizedQuery);
}

export function useOpenNotebookInStudio(): {
  openInStudio: (notebook: NotebookCatalogEntry) => void;
} {
  const t = useT();
  const navigate = useNavigate();
  const setSelectedModel = useTrainingConfigStore((s) => s.setSelectedModel);

  const openInStudio = useCallback(
    (notebook: NotebookCatalogEntry) => {
      if (!studioSupportsNotebook(notebook)) return;
      if (notebook.studio_model) {
        setSelectedModel(notebook.studio_model);
        if (notebook.studio_method) {
          applyNotebookStudioMethod(notebook.studio_method);
        }
      } else {
        toast.message(t("notebooks.studioOpenedWithoutModel"));
      }
      void navigate({ to: "/studio" });
    },
    [navigate, setSelectedModel, t],
  );

  return { openInStudio };
}
