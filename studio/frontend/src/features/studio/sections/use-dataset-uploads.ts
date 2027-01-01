// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useIsAccountOwner } from "@/features/auth";
import { useServerFolderPick } from "@/features/chat";
import { bumpInventoryVersion } from "@/features/hub";
import {
  type NativeIntent,
  consumeNativePathToken,
  nativeDropTargetAt,
  pickNativeDataset,
  registerNativeDatasetPath,
  useNativePathLeasesSupported,
} from "@/features/native-intents";
import {
  formatUploadSize,
  getCachedUploadLimitBytes,
  getCachedUploadLimitLabel,
  loadUploadLimitSettings,
  subscribeUploadLimitSettings,
} from "@/features/settings";
import {
  type DatasetImportOptions,
  TRAINING_DATASET_UPLOAD_EXTENSIONS,
  TRAINING_DOCUMENT_REDIRECT_EXTENSIONS,
  classifyNativeTrainingDatasetDrop,
  findTrainingDataset,
  isTrainingDatasetUploadPath,
  linkTrainingDataset,
  nativeDropPositionHitsBounds,
  nativePathFilename,
  uploadNativeTrainingDataset,
  uploadTrainingDataset,
  useTrainingConfigStore,
} from "@/features/training";
import { useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { OPEN_LEARNING_RECIPES_ON_ARRIVAL_KEY } from "@/lib/navigation-intents";
import { toast } from "@/lib/toast";
import { useNavigate } from "@tanstack/react-router";
import {
  type ChangeEvent,
  type DragEvent,
  useCallback,
  useEffect,
  useEffectEvent,
  useId,
  useRef,
  useState,
} from "react";
import { getFileExtension } from "./dataset-panel-helpers";

type ImportToggles = { pandasJson: boolean; semicolonCsv: boolean };
export type DatasetPurpose = "train" | "eval";

function importOptions(
  filename: string,
  toggles: ImportToggles,
): DatasetImportOptions {
  const extension = getFileExtension(filename);
  return {
    jsonColumns: toggles.pandasJson && extension === ".json",
    csvDelimiter: toggles.semicolonCsv && extension === ".csv" ? ";" : ",",
  };
}

export const TRAINING_UPLOAD_EXTENSIONS = [
  ...TRAINING_DATASET_UPLOAD_EXTENSIONS,
  ...TRAINING_DOCUMENT_REDIRECT_EXTENSIONS,
] as const;
const TRAINING_UPLOAD_EXTENSION_SET = new Set<string>(
  TRAINING_UPLOAD_EXTENSIONS,
);
export const TRAINING_UPLOAD_ACCEPT = TRAINING_UPLOAD_EXTENSIONS.join(",");
export const TRAINING_UPLOAD_LABEL = TRAINING_UPLOAD_EXTENSIONS.map(
  (extension) => extension.slice(1).toUpperCase(),
).join(", ");
const TRAINING_DATASET_UPLOAD_LABEL = TRAINING_DATASET_UPLOAD_EXTENSIONS.map(
  (extension) => extension.slice(1).toUpperCase(),
).join(", ");
const DOCUMENT_REDIRECT_EXTENSIONS = new Set<string>(
  TRAINING_DOCUMENT_REDIRECT_EXTENSIONS,
);
export function useDatasetUploads() {
  const t = useT();
  const navigate = useNavigate();
  const selectLocalDataset = useTrainingConfigStore(
    (state) => state.selectLocalDataset,
  );
  const setUploadedEvalFile = useTrainingConfigStore(
    (state) => state.setUploadedEvalFile,
  );
  const [isUploading, setIsUploading] = useState(false);
  const [pandasJson, setPandasJson] = useState(false);
  const [pandasEvalJson, setPandasEvalJson] = useState(false);
  const [semicolonCsv, setSemicolonCsv] = useState(false);
  const [semicolonEvalCsv, setSemicolonEvalCsv] = useState(false);
  const uploadLockRef = useRef(false);
  const [isDatasetDragOver, setIsDatasetDragOver] = useState(false);
  const [uploadLimitBytes, setUploadLimitBytes] = useState(
    getCachedUploadLimitBytes,
  );
  const [uploadLimitLabel, setUploadLimitLabel] = useState(
    getCachedUploadLimitLabel,
  );
  const isOwner = useIsAccountOwner();
  const nativeLeases = useNativePathLeasesSupported();
  const serverPaths = useServerFolderPick(isOwner);
  // A dataset of this computer is used where it is. Everyone else uploads a copy.
  const nativePicker = isTauri && isOwner && nativeLeases;
  const inPlace = nativePicker || serverPaths;
  const [browsingFor, setBrowsingFor] = useState<DatasetPurpose | null>(null);
  const [documentRedirectOpen, setDocumentRedirectOpen] = useState(false);
  const [redirectFileName, setRedirectFileName] = useState<string | null>(null);
  const datasetDropTargetId = useId();

  useEffect(() => {
    let cancelled = false;
    const applyLimit = (settings: {
      maxUploadSizeBytes: number;
      maxUploadSizeLabel: string;
    }) => {
      setUploadLimitBytes(settings.maxUploadSizeBytes);
      setUploadLimitLabel(settings.maxUploadSizeLabel);
    };
    const unsubscribe = subscribeUploadLimitSettings(applyLimit);
    loadUploadLimitSettings()
      .then((settings) => {
        if (!cancelled) {
          applyLimit(settings);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, []);

  const getLatestUploadLimit = async () => {
    try {
      const settings = await loadUploadLimitSettings();
      setUploadLimitBytes(settings.maxUploadSizeBytes);
      setUploadLimitLabel(settings.maxUploadSizeLabel);
      return settings;
    } catch {
      return {
        maxUploadSizeBytes: uploadLimitBytes,
        maxUploadSizeLabel: uploadLimitLabel,
      };
    }
  };

  const acquireUploadLock = () => {
    if (uploadLockRef.current) {
      return false;
    }
    uploadLockRef.current = true;
    setIsUploading(true);
    return true;
  };

  const releaseUploadLock = () => {
    uploadLockRef.current = false;
    setIsUploading(false);
  };

  const uploadFile = async (
    file: File,
    onSuccess: (storedPath: string) => void,
    successMessage: string,
    importToggles: ImportToggles,
  ) => {
    if (!acquireUploadLock()) {
      return;
    }
    try {
      const latestLimit = await getLatestUploadLimit();
      if (file.size > latestLimit.maxUploadSizeBytes) {
        toast.error(t("studio.dataset.fileTooLarge"), {
          description: t("studio.dataset.fileTooLargeDescription", {
            file: file.name,
            size: formatUploadSize(file.size),
            limit: latestLimit.maxUploadSizeLabel,
          }),
        });
        return;
      }
      const uploaded = await uploadTrainingDataset(
        file,
        importOptions(file.name, importToggles),
      );
      bumpInventoryVersion();
      onSuccess(uploaded.stored_path);
      toast.success(successMessage, { description: uploaded.filename });
    } catch (error) {
      toast.error(t("studio.dataset.uploadFailed"), {
        description:
          error instanceof Error
            ? error.message
            : typeof error === "string"
              ? error
              : t("studio.dataset.unknownError"),
      });
    } finally {
      releaseUploadLock();
    }
  };

  const togglesFor = (purpose: DatasetPurpose): ImportToggles =>
    purpose === "train"
      ? { pandasJson, semicolonCsv }
      : { pandasJson: pandasEvalJson, semicolonCsv: semicolonEvalCsv };

  const showAdded = (
    added: { filename: string; stored_path: string },
    purpose: DatasetPurpose,
    options: DatasetImportOptions,
  ) => {
    bumpInventoryVersion();
    if (purpose === "train") {
      selectLocalDataset(added.stored_path);
    } else {
      setUploadedEvalFile(added.stored_path);
    }
    const converted = options.jsonColumns || options.csvDelimiter === ";";
    toast.success(t("studio.dataset.datasetAdded"), {
      description:
        converted || !isOwner
          ? added.filename
          : t("studio.dataset.usedInPlace", { file: added.filename }),
    });
  };

  const showAddError = (error: unknown) => {
    toast.error(t("studio.dataset.uploadFailed"), {
      description:
        error instanceof Error
          ? error.message
          : typeof error === "string"
            ? error
            : t("studio.dataset.unknownError"),
    });
  };

  const addNativeDataset = async (
    register: () => Promise<NativeIntent>,
    path: string,
    purpose: DatasetPurpose,
  ) => {
    if (!acquireUploadLock()) {
      return;
    }
    try {
      const intent = await register();
      // An account that is not the owner's gets a copy, so its limit still counts.
      const latestLimit = isOwner ? null : await getLatestUploadLimit();
      if (
        latestLimit &&
        intent.path.sizeBytes != null &&
        intent.path.sizeBytes > latestLimit.maxUploadSizeBytes
      ) {
        toast.error(t("studio.dataset.fileTooLarge"), {
          description: t("studio.dataset.fileTooLargeDescription", {
            file: nativePathFilename(path),
            size: formatUploadSize(intent.path.sizeBytes),
            limit: latestLimit.maxUploadSizeLabel,
          }),
        });
        return;
      }
      const grant = await consumeNativePathToken(
        intent.path.token,
        "dataset-import",
      );
      const options = importOptions(path, togglesFor(purpose));
      showAdded(
        await uploadNativeTrainingDataset(grant.nativePathLease, options),
        purpose,
        options,
      );
    } catch (error) {
      showAddError(error);
    } finally {
      releaseUploadLock();
    }
  };

  const redirectDocument = (filename: string) => {
    setRedirectFileName(filename);
    setDocumentRedirectOpen(true);
  };

  /** Rejects, so that the folder browser stays open and shows why. */
  const addServerDataset = async (path: string, purpose: DatasetPurpose) => {
    if (DOCUMENT_REDIRECT_EXTENSIONS.has(getFileExtension(path))) {
      redirectDocument(nativePathFilename(path));
      return;
    }
    if (!acquireUploadLock()) {
      return;
    }
    try {
      const options = importOptions(path, togglesFor(purpose));
      showAdded(await linkTrainingDataset(path, options), purpose, options);
    } finally {
      releaseUploadLock();
    }
  };

  /** False: this Studio cannot name a path, so the caller opens the browser's own file dialog. */
  const chooseDataset = (purpose: DatasetPurpose, folder = false): boolean => {
    if (!inPlace) {
      return false;
    }
    if (!nativePicker) {
      setBrowsingFor(purpose);
      return true;
    }
    pickNativeDataset(folder)
      .then(async (picked) => {
        if (!picked) {
          return;
        }
        const { intent, name } = picked;
        if (intent) {
          await addNativeDataset(() => Promise.resolve(intent), name, purpose);
        } else {
          redirectDocument(name);
        }
      })
      .catch(showAddError);
    return true;
  };

  /** True when a file given to the page needs no upload. */
  const usedInPlace = async (file: File): Promise<boolean> => {
    if (isTauri || !serverPaths) {
      return false;
    }
    const path = await findTrainingDataset(file).catch(() => null);
    if (path) {
      try {
        await addServerDataset(path, "train");
        return true;
      } catch {
        return false;
      }
    }
    const limit = await getLatestUploadLimit();
    if (file.size <= limit.maxUploadSizeBytes) {
      return false;
    }
    toast.info(t("studio.dataset.chooseLargeFile", { file: file.name }));
    setBrowsingFor("train");
    return true;
  };

  const handleDatasetFile = async (file: File) => {
    const extension = getFileExtension(file.name);
    if (!TRAINING_UPLOAD_EXTENSION_SET.has(extension)) {
      toast.error(t("studio.dataset.unsupportedFileType"), {
        description: t("studio.dataset.uploadOneFileType", {
          types: TRAINING_UPLOAD_LABEL,
        }),
      });
      return;
    }
    if (DOCUMENT_REDIRECT_EXTENSIONS.has(extension)) {
      redirectDocument(file.name);
      return;
    }
    if (await usedInPlace(file)) {
      return;
    }
    await uploadFile(
      file,
      selectLocalDataset,
      t("studio.dataset.datasetUploaded"),
      { pandasJson, semicolonCsv },
    );
  };

  const handleDatasetFileChange = async (
    event: ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) {
      await handleDatasetFile(file);
    }
  };

  const handleDatasetDrop = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault();
    setIsDatasetDragOver(false);
    if (uploadLockRef.current) {
      return;
    }
    const files = Array.from(event.dataTransfer.files);
    if (files.length === 0) {
      return;
    }
    const isFolder = Array.from(event.dataTransfer.items).some(
      (item) => item.webkitGetAsEntry?.()?.isDirectory,
    );
    if (isFolder && !isTauri && serverPaths) {
      setBrowsingFor("train");
      return;
    }
    if (files.length > 1) {
      toast.error(t("studio.dataset.uploadOneFileAtATime"), {
        description: t("studio.dataset.uploadSingleFileDescription"),
      });
      return;
    }
    handleDatasetFile(files[0]).catch(() => undefined);
  };

  const handleDatasetDragOver = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault();
    if (uploadLockRef.current) {
      return;
    }
    event.dataTransfer.dropEffect = "copy";
    setIsDatasetDragOver(true);
  };

  const handleNativeDrop = useEffectEvent((paths: string[]) => {
    const dropped = classifyNativeTrainingDatasetDrop(paths);
    if (dropped.kind === "multiple") {
      toast.error(t("studio.dataset.uploadOneFileAtATime"), {
        description: t("studio.dataset.uploadSingleFileDescription"),
      });
      return;
    }
    if (dropped.kind === "unsupported") {
      toast.error(t("studio.dataset.unsupportedFileType"), {
        description: t("studio.dataset.uploadOneFileType", {
          types: TRAINING_UPLOAD_LABEL,
        }),
      });
      return;
    }
    if (dropped.kind === "document") {
      redirectDocument(dropped.filename);
      return;
    }
    void addNativeDataset(
      () => registerNativeDatasetPath(dropped.path),
      dropped.path,
      "train",
    );
  });
  const canHandleNativeDrop = useEffectEvent(() => !uploadLockRef.current);

  useEffect(() => {
    if (!isTauri) {
      return;
    }
    let disposed = false;
    let unlistenDragDrop: (() => void) | undefined;
    let unlistenScaleChanged: (() => void) | undefined;
    let scaleFactor = window.devicePixelRatio || 1;
    let scaleFactorRevision = 0;
    let eligible = false;
    const stopListening = () => {
      const stopDragDrop = unlistenDragDrop;
      const stopScaleChanged = unlistenScaleChanged;
      unlistenDragDrop = undefined;
      unlistenScaleChanged = undefined;
      stopDragDrop?.();
      stopScaleChanged?.();
    };
    const hitsTarget = (position: { x: number; y: number }) => {
      // A registered drop zone owns this position, or a dialog over the button would double-upload.
      if (nativeDropTargetAt(position) !== null) return false;
      const target = document.getElementById(datasetDropTargetId);
      return (
        target != null &&
        nativeDropPositionHitsBounds(
          position,
          scaleFactor,
          target.getBoundingClientRect(),
        )
      );
    };

    void Promise.all([
      import("@tauri-apps/api/window"),
      import("@tauri-apps/api/webview"),
    ])
      .then(async ([{ getCurrentWindow }, { getCurrentWebview }]) => {
        const currentWindow = getCurrentWindow();
        const stopScaleChanged = await currentWindow.onScaleChanged(
          ({ payload }) => {
            if (disposed) {
              return;
            }
            scaleFactor = payload.scaleFactor;
            scaleFactorRevision += 1;
          },
        );
        if (disposed) {
          stopScaleChanged();
          return;
        }
        unlistenScaleChanged = stopScaleChanged;

        const revisionBeforeRead = scaleFactorRevision;
        const currentScaleFactor = await currentWindow.scaleFactor();
        if (disposed) {
          return;
        }
        if (scaleFactorRevision === revisionBeforeRead) {
          scaleFactor = currentScaleFactor;
        }

        const stopDragDrop = await getCurrentWebview().onDragDropEvent((event) => {
          if (disposed) {
            return;
          }
          if (event.payload.type === "enter") {
            const dropped = classifyNativeTrainingDatasetDrop(
              event.payload.paths,
            );
            eligible =
              canHandleNativeDrop() &&
              (dropped.kind === "dataset" || dropped.kind === "document");
            setIsDatasetDragOver(
              eligible && hitsTarget(event.payload.position),
            );
            return;
          }
          if (event.payload.type === "over") {
            setIsDatasetDragOver(
              eligible && hitsTarget(event.payload.position),
            );
            return;
          }
          if (event.payload.type === "leave") {
            eligible = false;
            setIsDatasetDragOver(false);
            return;
          }
          const shouldHandle =
            canHandleNativeDrop() && hitsTarget(event.payload.position);
          eligible = false;
          setIsDatasetDragOver(false);
          if (shouldHandle) {
            handleNativeDrop(event.payload.paths);
          }
        });
        if (disposed) {
          stopDragDrop();
        } else {
          unlistenDragDrop = stopDragDrop;
        }
      })
      .catch(stopListening);

    return () => {
      disposed = true;
      stopListening();
    };
  }, [datasetDropTargetId]);

  const handleEvalFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) {
      if (!isTrainingDatasetUploadPath(file.name)) {
        toast.error(t("studio.dataset.unsupportedFileType"), {
          description: t("studio.dataset.uploadOneFileType", {
            types: TRAINING_DATASET_UPLOAD_LABEL,
          }),
        });
        return;
      }
      await uploadFile(
        file,
        setUploadedEvalFile,
        t("studio.dataset.evalDatasetUploaded"),
        { pandasJson: pandasEvalJson, semicolonCsv: semicolonEvalCsv },
      );
    }
  };

  const handleOpenLearningRecipes = useCallback(() => {
    try {
      sessionStorage.setItem(OPEN_LEARNING_RECIPES_ON_ARRIVAL_KEY, "1");
    } catch {
      // Continue when session storage is unavailable.
    }
    setDocumentRedirectOpen(false);
    navigate({ to: "/data-recipes" }).catch(() => undefined);
  }, [navigate]);

  return {
    addServerDataset,
    browsingFor,
    chooseDataset,
    datasetDropTargetId,
    documentRedirectOpen,
    handleDatasetDragOver,
    handleDatasetDrop,
    handleDatasetFileChange,
    handleEvalFileChange,
    handleOpenLearningRecipes,
    inPlace,
    isDatasetDragOver,
    isUploading,
    nativePicker,
    pandasJson,
    pandasEvalJson,
    redirectFileName,
    semicolonCsv,
    semicolonEvalCsv,
    setBrowsingFor,
    setDocumentRedirectOpen,
    setIsDatasetDragOver,
    setPandasJson,
    setPandasEvalJson,
    setSemicolonCsv,
    setSemicolonEvalCsv,
    uploadLimitLabel,
  };
}

export type DatasetUploads = ReturnType<typeof useDatasetUploads>;
