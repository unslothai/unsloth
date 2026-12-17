// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ComponentProps,
  lazy,
  Suspense,
  useEffect,
  useState,
} from "react";
import type { EditProjectDialog as EditProjectDialogImpl } from "./edit-project-dialog";
import type { NewProjectDialog as NewProjectDialogImpl } from "./new-project-dialog";

// The sidebar, composer and chat page all hold these dialogs, but none opens on the first screen:
// load each on its first open instead of in the startup bundle.
const LazyNewProjectDialog = lazy(() =>
  import("./new-project-dialog").then((module) => ({
    default: module.NewProjectDialog,
  })),
);

const LazyEditProjectDialog = lazy(() =>
  import("./edit-project-dialog").then((module) => ({
    default: module.EditProjectDialog,
  })),
);

/** True from the first request on, so a loaded dialog stays mounted and keeps its close animation. */
function useMountOnceRequested(requested: boolean): boolean {
  const [loaded, setLoaded] = useState(requested);
  useEffect(() => {
    if (requested) setLoaded(true);
  }, [requested]);
  return requested || loaded;
}

export function NewProjectDialog(
  props: ComponentProps<typeof NewProjectDialogImpl>,
) {
  return useMountOnceRequested(props.open) ? (
    <Suspense fallback={null}>
      <LazyNewProjectDialog {...props} />
    </Suspense>
  ) : null;
}

export function EditProjectDialog(
  props: ComponentProps<typeof EditProjectDialogImpl>,
) {
  return useMountOnceRequested(props.project !== null) ? (
    <Suspense fallback={null}>
      <LazyEditProjectDialog {...props} />
    </Suspense>
  ) : null;
}
