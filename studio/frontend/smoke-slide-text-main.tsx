// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A .pptx picked by the test, on its small card and in the file viewer.
import { AttachmentCardPreview } from "@/components/assistant-ui/attachment-card-preview";
import { DocumentView } from "@/components/file-viewer";
import { useState } from "react";
import { createRoot } from "react-dom/client";
import "./src/index.css";

function Viewer() {
  const [file, setFile] = useState<File | null>(null);
  return (
    <div className="flex h-screen flex-col">
      <input type="file" onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
      {file && (
        <>
          <div className="h-20 w-32">
            <AttachmentCardPreview file={file} preview={{ kind: "document", document: "slides" }} fallback={null} />
          </div>
          <div className="min-h-0 flex-1">
            <DocumentView file={file} kind="slides" name={file.name} />
          </div>
        </>
      )}
    </div>
  );
}

createRoot(document.getElementById("root") as HTMLElement).render(<Viewer />);
