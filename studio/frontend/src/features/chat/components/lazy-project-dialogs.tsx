// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { type OnceLoader, onceLoader } from "@/lib/once-loader";
import { toast } from "@/lib/toast";
import {
  type ComponentProps,
  useEffect,
  useEffectEvent,
  useState,
} from "react";
import { useChatProjects } from "../hooks/use-chat-projects";
import { closeProjectSettings, useProjectSettingsDialogStore } from "../stores/project-settings-dialog-store";
import type { ProjectRecord } from "../types";
import type { NewProjectDialog as NewProjectDialogImpl } from "./new-project-dialog";

// The sidebar, composer and chat page all hold these dialogs, but none opens on the first screen:
// load each on its first open instead of in the startup bundle.
const newProjectDialog = onceLoader(() =>
  import("./new-project-dialog").then((module) => module.NewProjectDialog),
);

const projectSettingsDialog = onceLoader(() =>
  import("./project-settings-panel").then((module) => module.ProjectSettingsDialog),
);

/** The dialog once requested and loaded; stays mounted after that so closing keeps its animation.
 * Not React.lazy: a failed chunk (a tab left open across a Studio update) would throw out of the
 * sidebar with no boundary above it, and lazy() caches the failure. Here it closes and retries. */
function useLoadedDialog<C>(
  loader: OnceLoader<C>,
  requested: boolean,
  close: () => void,
): C | null {
  const t = useT();
  const [loaded, setLoaded] = useState<C | null>(loader.current);
  const onFailed = useEffectEvent(() => {
    toast.error(t("settings.dialog.panelFailed"));
    close();
  });
  // Fetch at idle once the first screen is up, so a first open shows the dialog in the same commit
  // as the click; an async open loses the Edit dialog's name selection to the closing row menu.
  useEffect(() => {
    if (loaded) {
      return;
    }
    let live = true;
    const load = () =>
      loader.load().then(
        (component) => {
          if (live) {
            setLoaded(() => component);
          }
        },
        () => undefined,
      );
    const handle =
      typeof window.requestIdleCallback === "function"
        ? window.requestIdleCallback(load, { timeout: 5000 })
        : window.setTimeout(load, 2000);
    return () => {
      live = false;
      if (typeof window.cancelIdleCallback === "function") {
        window.cancelIdleCallback(handle);
      } else {
        window.clearTimeout(handle);
      }
    };
  }, [loader, loaded]);
  useEffect(() => {
    if (!requested || loaded) return;
    let live = true;
    loader.load().then(
      (component) => {
        if (live) setLoaded(() => component);
      },
      () => {
        if (live) {
          onFailed();
        }
      },
    );
    return () => {
      live = false;
    };
  }, [loader, requested, loaded]);
  return loaded;
}

export function NewProjectDialog(
  props: ComponentProps<typeof NewProjectDialogImpl>,
) {
  const Dialog = useLoadedDialog(newProjectDialog, props.open, () =>
    props.onOpenChange(false),
  );
  return Dialog ? <Dialog {...props} /> : null;
}

export function ProjectSettingsDialog({ onDelete }: { onDelete: (project: ProjectRecord) => void }) {
  const { projectId, showFolder } = useProjectSettingsDialogStore();
  const { projects } = useChatProjects();
  const project = projectId ? projects.find(({ id }) => id === projectId) : undefined;
  const Dialog = useLoadedDialog(projectSettingsDialog, projectId !== null, closeProjectSettings);
  return Dialog && project ? (
    <Dialog
      key={project.id}
      project={project}
      showFolder={showFolder}
      onClose={closeProjectSettings}
      onDelete={() => onDelete(project)}
    />
  ) : null;
}
