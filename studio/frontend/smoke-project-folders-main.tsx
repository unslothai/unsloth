// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Production project dialog and settings, with native IPC and HTTP supplied by the Playwright driver.
import { createRoot } from "react-dom/client";
import { useState } from "react";
import {
  createMemoryHistory,
  createRootRoute,
  createRouter,
  RouterProvider,
} from "@tanstack/react-router";
import { NewProjectDialog } from "@/features/chat/components/new-project-dialog";
import { ProjectSettingsPanel } from "@/features/chat/components/project-settings-panel";
import { getChatProject } from "@/features/chat/api/chat-api";
import type { ProjectRecord } from "@/features/chat/types";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Toaster } from "sonner";
import { setApiBase } from "@/lib/api-base";
import { initializeLocale } from "@/i18n";
import "./src/index.css";

setApiBase(Number(location.port));
initializeLocale();
function App() {
  const [open, setOpen] = useState(true);
  const [created, setCreated] = useState<ProjectRecord | null>(null);
  const [editing, setEditing] = useState(false);
  return (
    <TooltipProvider>
      <div className="aui-root" style={{ minHeight: "100vh" }}>
        <NewProjectDialog
          open={open}
          onOpenChange={setOpen}
          onCreated={setCreated}
        />
        <p data-testid="created">{created?.id}</p>
        {created && (
          <button
            onClick={async () => {
              setCreated(await getChatProject(created.id));
              setEditing(true);
            }}
          >
            Edit project
          </button>
        )}
        {editing && created && (
          <div data-testid="settings">
            <button onClick={() => setEditing(false)}>Close settings</button>
            <ProjectSettingsPanel project={created} onDelete={() => setCreated(null)} />
          </div>
        )}
        <Toaster />
      </div>
    </TooltipProvider>
  );
}
const root = createRootRoute({ component: App });
const router = createRouter({
  routeTree: root,
  history: createMemoryHistory({ initialEntries: ["/"] }),
});
createRoot(document.getElementById("root")!).render(
  <RouterProvider router={router} />,
);
