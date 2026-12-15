import { useRef, useState } from "react";
// The directory browser.
import { Link, useNavigate } from "react-router";
import useSWR from "swr";
import AlertCircle from "~icons/tabler/alert-circle";
import DotsVertical from "~icons/tabler/dots-vertical";
import File from "~icons/tabler/file";
import FilePlus from "~icons/tabler/file-plus";
import Folder from "~icons/tabler/folder";
import FolderPlus from "~icons/tabler/folder-plus";
import Home from "~icons/tabler/home";
import LayoutGrid from "~icons/tabler/layout-grid";
import LayoutGridAdd from "~icons/tabler/layout-grid-add";
import Lock from "~icons/tabler/lock";
import Settings from "~icons/tabler/settings";
import Star from "~icons/tabler/star";
import StarFilled from "~icons/tabler/star-filled";
import Upload from "~icons/tabler/upload";
import type { DirectoryEntry } from "./apiTypes.ts";
import {
  apiFetch,
  apiJson,
  getConfig,
  triggerLogin,
  uploadFile,
  useAuth,
  useFolderPermissions,
  usePath,
} from "./common.ts";
import DownloadProgressToast, {
  type DownloadAction,
  type DownloadProgress,
  type PendingDownload,
} from "./DownloadProgressToast.tsx";
import { FolderSettingsModal, type FolderSettingsModalHandle } from "./FolderSettingsModal.tsx";
import ManagementPage from "./ManagementPage.tsx";
import { Modal, type ModalHandle } from "./Modal.tsx";
import { WorkspaceProgressList } from "./ProgressSidebar.tsx";
import {
  entryLink,
  removeEntry,
  renameEntry,
  shortName,
  toggleFavorite,
  useFavorites,
} from "./sidebarStore.ts";
import UploadProgressToast, { type UploadProgress } from "./UploadProgressToast.tsx";

const fetcher = (url: string) => apiJson<DirectoryEntry[]>(url);

type UploadItem = { file: File; path: string };

async function collectDroppedEntry(
  entry: FileSystemEntry,
  parent: string,
  files: UploadItem[],
  directories: string[],
): Promise<void> {
  const path = parent ? `${parent}/${entry.name}` : entry.name;
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) =>
      (entry as FileSystemFileEntry).file(resolve, reject),
    );
    files.push({ file, path });
  } else if (entry.isDirectory) {
    directories.push(path);
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    while (true) {
      const children = await new Promise<FileSystemEntry[]>((resolve, reject) =>
        reader.readEntries(resolve, reject),
      );
      if (!children.length) break;
      for (const child of children) {
        await collectDroppedEntry(child, path, files, directories);
      }
    }
  }
}

function Breadcrumbs(props: { path: string }) {
  if (!props.path) {
    return (
      <div className="breadcrumbs">
        <span className="current-folder">Files</span>
        <title>LynxKite 2000:MM</title>
      </div>
    );
  }

  return (
    <div className="breadcrumbs">
      <Link to="/dir/" aria-label="home">
        <Home />
      </Link>
      <span className="current-folder">
        {props.path
          .split("/")
          .filter(Boolean)
          .map((part, index, parts) => {
            const encodedPartPath = parts
              .slice(0, index + 1)
              .map((segment) => encodeURIComponent(segment))
              .join("/");
            const isLast = index === parts.length - 1;
            return (
              <span key={encodedPartPath}>
                {index > 0 ? <span className="path-delimiter">/</span> : null}
                {isLast ? <span>{part}</span> : <Link to={`/dir/${encodedPartPath}`}>{part}</Link>}
              </span>
            );
          })}
      </span>
      <title>{props.path}</title>
    </div>
  );
}

function DirectoryError({
  error,
  path,
  permissions,
}: {
  error: Error;
  path: string;
  permissions: { read: boolean; isLoading: boolean; error?: unknown };
}) {
  const user = useAuth();
  const loggedIn = !!user && !user.expired;
  if (permissions.isLoading) return null;
  if (permissions.read || permissions.error) {
    return (
      <div className="directory-error">
        <AlertCircle style={{ verticalAlign: "baseline" }} />
        <div>
          <h1>Error</h1>
          {error.message}
        </div>
      </div>
    );
  }
  return (
    <div className="directory-error">
      <Lock style={{ verticalAlign: "baseline" }} />
      <div>
        <h1>No access</h1>
        {loggedIn ? (
          <p>You don't have access to this folder. Ask an administrator to give you access.</p>
        ) : (
          <p>Sign in to see the files here.</p>
        )}
        {path && (
          <p>
            <Link to="/">Go to the main folder</Link>
          </p>
        )}
      </div>
      {!loggedIn && (
        <button type="button" className="btn btn-primary" onClick={() => triggerLogin()}>
          Sign in
        </button>
      )}
    </div>
  );
}

export default function Directory() {
  const path = usePath().replace(/^[/]$|^[/]dir$|^[/]dir[/]/, "");
  const encodedPath = encodeURIComponent(path || "");
  const config = getConfig();
  const permissions = useFolderPermissions(path || "");
  const canWrite = permissions.write;
  const list = useSWR(`/api/dir/list?path=${encodedPath}`, fetcher, {
    dedupingInterval: 0,
  });
  const navigate = useNavigate();
  const renameModalRef = useRef<ModalHandle>(null);
  const folderSettingsModalRef = useRef<FolderSettingsModalHandle>(null);
  const [renameTarget, setRenameTarget] = useState<DirectoryEntry | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const newWorkspaceModalRef = useRef<ModalHandle>(null);
  const newCodeFileModalRef = useRef<ModalHandle>(null);
  const newFolderModalRef = useRef<ModalHandle>(null);
  const favorites = useFavorites();
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);
  const [pendingDownload, setPendingDownload] = useState<PendingDownload | null>(null);

  function encodePathSegments(path: string): string {
    const segments = path.split("/");
    return segments.map((segment) => encodeURIComponent(segment)).join("/");
  }

  function boxDirectoryPath(item: DirectoryEntry): string {
    return `${item.name}/node_data`;
  }

  function newWorkspaceIn(path: string, workspaceName: string) {
    const pathSlash = path ? `${encodePathSegments(path)}/` : "";
    navigate(`/edit/${pathSlash}${encodeURIComponent(workspaceName)}.lynxkite`, {
      replace: true,
    });
  }
  function newCodeFile(path: string, name: string) {
    const pathSlash = path ? `${encodePathSegments(path)}/` : "";
    navigate(`/code/${pathSlash}${encodeURIComponent(name)}`, {
      replace: true,
    });
  }
  async function uploadFiles(files: UploadItem[], directories: string[] = []) {
    const dirParam = encodeURIComponent(path || "");
    if (directories.length) {
      const formData = new FormData();
      for (const directory of directories) formData.append("directory", directory);
      const res = await apiFetch(`/api/upload?dir=${dirParam}`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        alert("Failed to upload folders.");
        return;
      }
    }
    const totalBytes = files.reduce((total, item) => total + item.file.size, 0);
    const totalFiles = files.length;
    if (totalFiles) {
      setUploadProgress({ uploadedBytes: 0, totalBytes, completedFiles: 0, totalFiles });
    }
    let completedBytes = 0;
    let completedFiles = 0;
    for (const { file, path: relativePath } of files) {
      try {
        await uploadFile(file, {
          directory: path || "",
          path: relativePath,
          onProgress: (uploadedBytes) => {
            setUploadProgress({
              uploadedBytes: completedBytes + uploadedBytes,
              totalBytes,
              completedFiles,
              totalFiles,
            });
          },
        });
        completedBytes += file.size;
        completedFiles += 1;
        setUploadProgress({
          uploadedBytes: completedBytes,
          totalBytes,
          completedFiles,
          totalFiles,
        });
      } catch {
        setUploadProgress(null);
        list.mutate();
        alert(`Failed to upload ${file.name}.`);
        return;
      }
    }
    setUploadProgress(null);
    list.mutate();
  }

  async function uploadDroppedItems(dataTransfer: DataTransfer) {
    const entries = Array.from(dataTransfer.items)
      .filter((item) => item.kind === "file")
      .map((item) => item.webkitGetAsEntry?.())
      .filter((entry): entry is FileSystemEntry => entry !== null && entry !== undefined);
    if (!entries.length) {
      await uploadFiles(Array.from(dataTransfer.files, (file) => ({ file, path: file.name })));
      return;
    }
    const files: UploadItem[] = [];
    const directories: string[] = [];
    try {
      for (const entry of entries) {
        await collectDroppedEntry(entry, "", files, directories);
      }
      await uploadFiles(files, directories);
    } catch {
      alert("Failed to read dropped files or folders.");
    }
  }

  async function newFolderIn(path: string, folderName: string) {
    const pathSlash = path ? `${path}/` : "";
    const res = await apiFetch("/api/dir/mkdir", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: pathSlash + folderName }),
    });
    list.mutate();
    if (!res.ok) {
      alert("Failed to create folder.");
    }
  }

  async function deleteItem(item: DirectoryEntry) {
    const confirmationEnabled = localStorage.getItem("lynxkite-delete-confirmation") !== "false";
    if (confirmationEnabled && !window.confirm(`Are you sure you want to delete "${item.name}"?`))
      return;
    const apiPath = item.type === "directory" ? "/api/dir/delete" : "/api/delete";
    const res = await apiFetch(apiPath, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: item.name }),
    });
    if (res.ok) removeEntry(item.name);
    list.mutate();
  }

  async function duplicateWorkspace(item: DirectoryEntry) {
    const parts = item.name.split("/");
    const baseName = parts.pop()!.replace(/\.lynxkite$/, "");
    const parentPath = parts.join("/");
    const taken = new Set(list.data?.map((e) => e.name) ?? []);
    const prefix = parentPath ? `${parentPath}/` : "";
    let newPath = `${prefix}${baseName} copy.lynxkite`;
    for (let i = 2; taken.has(newPath); i++) newPath = `${prefix}${baseName} copy ${i}.lynxkite`;
    try {
      // Collect everything inside the workspace bundle.
      const files: string[] = [];
      const dirs: string[] = [];
      async function walk(dir: string) {
        const entries = await apiJson<DirectoryEntry[]>(
          `/api/dir/list?path=${encodeURIComponent(dir)}`,
        );
        for (const entry of entries) {
          if (entry.type === "file") files.push(entry.name);
          else {
            dirs.push(entry.name);
            await walk(entry.name);
          }
        }
      }
      await walk(item.name);
      const rel = (name: string) => name.slice(item.name.length + 1);
      const formData = new FormData();
      formData.append("directory", newPath.split("/").pop()!);
      for (const d of dirs) formData.append("directory", `${newPath.split("/").pop()}/${rel(d)}`);
      const mk = await apiFetch(`/api/upload?dir=${encodeURIComponent(parentPath)}`, {
        method: "POST",
        body: formData,
      });
      if (!mk.ok) throw new Error("mkdir failed");
      for (const f of files) {
        const res = await apiFetch("/api/download", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: f }),
        });
        if (!res.ok) throw new Error("download failed");
        const blob = await res.blob();
        await uploadFile(new globalThis.File([blob], f.split("/").pop()!), {
          directory: parentPath,
          path: `${newPath.split("/").pop()}/${rel(f)}`,
        });
      }
    } catch (e) {
      console.error("Duplicate failed", e);
      alert(`Failed to duplicate workspace: ${e instanceof Error ? e.message : String(e)}`);
    }
    list.mutate();
  }

  function openRenameModal(item: DirectoryEntry) {
    setRenameTarget(item);
    renameModalRef.current?.open(shortName(item) ?? "");
  }

  async function submitRename(newName: string) {
    if (!renameTarget) return;
    const oldParts = renameTarget.name.split("/");
    oldParts.pop();
    const parentPath = oldParts.join("/");
    const targetName = renameTarget.type === "workspace" ? `${newName}.lynxkite` : newName;
    const newPath = parentPath ? `${parentPath}/${targetName}` : targetName;
    if (newPath === renameTarget.name) {
      setRenameTarget(null);
      return;
    }
    const res = await apiFetch("/api/rename", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ old_path: renameTarget.name, new_path: newPath }),
    });
    if (!res.ok) {
      alert("Failed to rename item.");
      return;
    }
    renameEntry(renameTarget.name, newPath);
    setRenameTarget(null);
    list.mutate();
  }

  async function downloadBlob(
    apiPath: string,
    item: DirectoryEntry,
    fileName: string,
    onProgress: (progress: DownloadProgress) => void,
  ) {
    const res = await apiFetch(apiPath, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: item.name }),
    });
    if (!res.ok) {
      alert("Failed to download file.");
      return false;
    }
    const headerLength = Number(res.headers.get("Content-Length"));
    const totalBytes = Number.isFinite(headerLength) && headerLength > 0 ? headerLength : null;
    onProgress({ phase: "downloading", receivedBytes: 0, totalBytes });
    let blob: Blob;
    if (res.body) {
      const reader = res.body.getReader();
      const chunks: Uint8Array<ArrayBuffer>[] = [];
      let receivedBytes = 0;
      let lastProgressUpdate = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value as Uint8Array<ArrayBuffer>);
        receivedBytes += value.byteLength;
        if (performance.now() - lastProgressUpdate >= 100) {
          onProgress({ phase: "downloading", receivedBytes, totalBytes });
          lastProgressUpdate = performance.now();
        }
      }
      onProgress({ phase: "downloading", receivedBytes, totalBytes });
      blob = new Blob(chunks, { type: res.headers.get("Content-Type") ?? "" });
    } else {
      blob = await res.blob();
      onProgress({ phase: "downloading", receivedBytes: blob.size, totalBytes });
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fileName;
    a.click();
    URL.revokeObjectURL(url);
    return true;
  }

  function closeDropdown(trigger: HTMLElement) {
    const dropdown = trigger.closest(".dropdown");
    if (dropdown?.contains(document.activeElement)) {
      (document.activeElement as HTMLElement).blur();
    }
    trigger.blur();
  }

  async function runDownloadAction(
    action: DownloadAction,
    apiPath: string,
    item: DirectoryEntry,
    fileName: string,
    trigger: HTMLElement,
  ) {
    if (pendingDownload !== null) return;
    setPendingDownload({
      action,
      itemName: item.name,
      phase: "preparing",
      receivedBytes: 0,
      totalBytes: null,
    });
    try {
      const started = await downloadBlob(apiPath, item, fileName, (progress) => {
        setPendingDownload({ action, itemName: item.name, ...progress });
      });
      if (started) {
        closeDropdown(trigger);
      }
    } finally {
      setPendingDownload(null);
    }
  }

  const sidebarBottom = config.enterprise_available ? <WorkspaceProgressList /> : null;

  if (list.error) {
    return (
      <ManagementPage sidebarBottom={sidebarBottom}>
        <DirectoryError error={list.error} path={path} permissions={permissions} />
      </ManagementPage>
    );
  }

  return (
    <ManagementPage sidebarBottom={sidebarBottom}>
      {list.isLoading && (
        <output className="loading spinner-border">
          <span className="visually-hidden">Loading...</span>
        </output>
      )}

      {list.data && (
        <>
          {canWrite && (
            <div className="actions">
              <input
                type="file"
                ref={fileInputRef}
                style={{ display: "none" }}
                multiple
                onChange={(e) => {
                  if (e.target.files?.length)
                    uploadFiles(Array.from(e.target.files, (file) => ({ file, path: file.name })));
                  e.target.value = "";
                }}
              />
              <button type="button" onClick={() => newWorkspaceModalRef.current?.open()}>
                <LayoutGridAdd /> New workspace
              </button>
              <button type="button" onClick={() => newCodeFileModalRef.current?.open()}>
                <FilePlus /> New code file
              </button>
              <button type="button" onClick={() => newFolderModalRef.current?.open()}>
                <FolderPlus /> New folder
              </button>
              <button type="button" onClick={() => fileInputRef.current?.click()}>
                <Upload /> Upload file
              </button>
              <button
                type="button"
                onClick={() => folderSettingsModalRef.current?.open(path || "")}
              >
                <Settings /> Folder settings
              </button>
            </div>
          )}

          <Breadcrumbs path={path} />

          <div
            className={`entry-drop-zone${isDragOver && canWrite ? " drag-over" : ""}`}
            onDragOver={
              canWrite
                ? (e) => {
                    e.preventDefault();
                    setIsDragOver(true);
                  }
                : undefined
            }
            onDragLeave={
              canWrite
                ? (e) => {
                    if (!e.currentTarget.contains(e.relatedTarget as Node)) {
                      setIsDragOver(false);
                    }
                  }
                : undefined
            }
            onDrop={
              canWrite
                ? (e) => {
                    e.preventDefault();
                    setIsDragOver(false);
                    if (e.dataTransfer.items.length || e.dataTransfer.files.length)
                      uploadDroppedItems(e.dataTransfer);
                  }
                : undefined
            }
          >
            {list.data.map(
              (item: DirectoryEntry) =>
                !shortName(item)?.startsWith("__") && (
                  <div key={item.name} className="entry">
                    <Link key={entryLink(item)} to={entryLink(item)}>
                      {item.type === "directory" ? (
                        <Folder />
                      ) : item.type === "workspace" ? (
                        <LayoutGrid />
                      ) : (
                        <File />
                      )}
                      <span className="entry-name">{shortName(item)}</span>
                    </Link>
                    <button
                      type="button"
                      className={`entry-favorite-button${favorites.some((f) => f.name === item.name) ? " active" : ""}`}
                      aria-label={`Toggle favorite for ${shortName(item)}`}
                      onClick={() => toggleFavorite(item)}
                    >
                      {favorites.some((f) => f.name === item.name) ? <StarFilled /> : <Star />}
                    </button>
                    <div className="dropdown dropdown-left dropdown-end">
                      <button
                        className="entry-actions-button"
                        tabIndex={0}
                        type="button"
                        aria-label={`Open actions for ${shortName(item)}`}
                      >
                        <DotsVertical />
                      </button>
                      <ul tabIndex={0} className="dropdown-content menu">
                        {item.type === "workspace" && (
                          <li>
                            <Link to={`/dir/${encodePathSegments(boxDirectoryPath(item))}`}>
                              View box files
                            </Link>
                          </li>
                        )}
                        {canWrite && (
                          <>
                            <li>
                              <button
                                className="delete-button"
                                type="button"
                                onClick={() => {
                                  deleteItem(item);
                                }}
                              >
                                Delete
                              </button>
                            </li>
                            <li>
                              <button
                                type="button"
                                onClick={() => {
                                  openRenameModal(item);
                                }}
                              >
                                Rename
                              </button>
                            </li>
                            {item.type === "workspace" && (
                              <li>
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    closeDropdown(e.currentTarget);
                                    duplicateWorkspace(item);
                                  }}
                                >
                                  Duplicate
                                </button>
                              </li>
                            )}
                          </>
                        )}
                        <li>
                          <button
                            type="button"
                            aria-disabled={pendingDownload !== null}
                            onClick={async (e) => {
                              const fileName = item.name.split("/").pop()!;
                              await runDownloadAction(
                                "download",
                                "/api/download",
                                item,
                                item.type === "workspace" ? `${fileName}.zip` : fileName,
                                e.currentTarget,
                              );
                            }}
                          >
                            {pendingDownload?.action === "download" &&
                            pendingDownload.itemName === item.name
                              ? pendingDownload.phase === "preparing"
                                ? "Preparing..."
                                : "Downloading..."
                              : "Download"}
                          </button>
                        </li>
                        {item.type === "workspace" && (
                          <li>
                            <button
                              type="button"
                              aria-disabled={pendingDownload !== null}
                              onClick={async (e) => {
                                const fileName = `${shortName(item)}.zip`;
                                await runDownloadAction(
                                  "export",
                                  "/api/export_workspace",
                                  item,
                                  fileName,
                                  e.currentTarget,
                                );
                              }}
                            >
                              {pendingDownload?.action === "export" &&
                              pendingDownload.itemName === item.name
                                ? pendingDownload.phase === "preparing"
                                  ? "Preparing..."
                                  : "Exporting..."
                                : "Export static page"}
                            </button>
                          </li>
                        )}
                      </ul>
                    </div>
                  </div>
                ),
            )}
            {list.data.length === 0 && <div className="entry empty">This folder is empty.</div>}
          </div>
        </>
      )}
      {canWrite && (
        <>
          <Modal
            ref={renameModalRef}
            title="Rename item"
            description={renameTarget ? `Current name: ${shortName(renameTarget)}` : ""}
            inputLabel="New name"
            submitLabel="Rename"
            onSubmit={submitRename}
          />
          <Modal
            ref={newWorkspaceModalRef}
            title="New workspace"
            inputLabel="Name"
            submitLabel="Create"
            onSubmit={(name) => newWorkspaceIn(path || "", name)}
          />
          <Modal
            ref={newCodeFileModalRef}
            title="New code file"
            inputLabel="Name"
            submitLabel="Create"
            onSubmit={(name) => newCodeFile(path || "", name)}
          />
          <Modal
            ref={newFolderModalRef}
            title="New folder"
            inputLabel="Name"
            submitLabel="Create"
            onSubmit={(name) => newFolderIn(path || "", name)}
          />
        </>
      )}
      {pendingDownload && <DownloadProgressToast pendingDownload={pendingDownload} />}
      {uploadProgress && <UploadProgressToast {...uploadProgress} />}
      {canWrite && <FolderSettingsModal ref={folderSettingsModalRef} />}
    </ManagementPage>
  );
}
