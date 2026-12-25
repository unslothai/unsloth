// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The file viewer with a .pptx picked by the test.
import OfficeView from "@/components/file-viewer/office-view";
import { useState } from "react";
import { createRoot } from "react-dom/client";
import "./src/index.css";

function Viewer() {
  const [file, setFile] = useState<File | null>(null);
  return (
    <div className="flex h-screen flex-col">
      <input type="file" onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
      <div className="min-h-0 flex-1">
        {file && <OfficeView file={file} kind="slides" name={file.name} contentType={file.type} scale={1} />}
      </div>
    </div>
  );
}

createRoot(document.getElementById("root") as HTMLElement).render(<Viewer />);
