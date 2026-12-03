"""Where original documents live, selected with BLOB_STORE.

  local  (default) a folder under DATA_DIR/blobs/<container>, no account needed
  azure  Azure Blob Storage (AZURE_STORAGE_CONNECTION_STRING, AZURE_STORAGE_CONTAINER)

Staff-uploaded knowledge documents are written here as Markdown with front matter at
`knowledge/<collection>/<doc_id>.md`. The knowledge service indexes whatever it finds under
that prefix, so a file uploaded straight into the container (Azure portal, Storage Explorer,
azcopy) is picked up by `POST /sync` or the next restart. Other prefixes (e.g. `claims/`
for claim documents in phase 3) can share the same container.

A new backend is a class with the same members (`name`, `put_text`, `get_text`, `delete`,
`list`) plus a branch in `make_blob_store()`.
"""
from __future__ import annotations

import os
from typing import Protocol

from common import config

DEFAULT_CONTAINER = "insureco-documents"


class BlobStore(Protocol):
    name: str

    def put_text(self, path: str, text: str, content_type: str = "text/markdown") -> None: ...
    def get_text(self, path: str) -> str: ...
    def delete(self, path: str) -> bool: ...
    def list(self, prefix: str = "") -> list[str]: ...


def _clean(path: str) -> str:
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"invalid blob path '{path}'")
    return "/".join(parts)


class LocalBlobStore:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.name = f"local:{root}"

    def _file(self, path: str) -> str:
        return os.path.join(self.root, *_clean(path).split("/"))

    def put_text(self, path, text, content_type="text/markdown"):
        f = self._file(path)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tmp = f + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, f)

    def get_text(self, path):
        with open(self._file(path), encoding="utf-8") as fh:
            return fh.read()

    def delete(self, path):
        try:
            os.remove(self._file(path))
            return True
        except FileNotFoundError:
            return False

    def list(self, prefix=""):
        out = []
        for dirpath, _, files in os.walk(self.root):
            for name in files:
                if name.endswith(".tmp"):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, name), self.root).replace(os.sep, "/")
                if rel.startswith(prefix):
                    out.append(rel)
        return sorted(out)


class AzureBlobStore:
    def __init__(self, connection_string: str, container: str = DEFAULT_CONTAINER, service_client=None):
        from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
        from azure.storage.blob import BlobServiceClient, ContentSettings

        self._not_found, self._content_settings = ResourceNotFoundError, ContentSettings
        svc = service_client or BlobServiceClient.from_connection_string(connection_string)
        self._container = svc.get_container_client(container)
        try:
            self._container.create_container()
        except ResourceExistsError:
            pass
        self.name = f"azure:{svc.account_name}/{container}"

    def put_text(self, path, text, content_type="text/markdown"):
        self._container.upload_blob(_clean(path), text.encode("utf-8"), overwrite=True,
                                    content_settings=self._content_settings(content_type=f"{content_type}; charset=utf-8"))

    def get_text(self, path):
        return self._container.download_blob(_clean(path)).readall().decode("utf-8")

    def delete(self, path):
        try:
            self._container.delete_blob(_clean(path))
            return True
        except self._not_found:
            return False

    def list(self, prefix=""):
        return sorted(b.name for b in self._container.list_blobs(name_starts_with=prefix or None))


def make_blob_store(kind: str | None = None) -> BlobStore:
    kind = (kind or os.getenv("BLOB_STORE", "local")).lower()
    if kind == "local":
        return LocalBlobStore(os.path.join(config.DATA_DIR, "blobs", os.getenv("AZURE_STORAGE_CONTAINER") or DEFAULT_CONTAINER))
    if kind == "azure":
        from common.azure import require

        return AzureBlobStore(require("AZURE_STORAGE_CONNECTION_STRING"), os.getenv("AZURE_STORAGE_CONTAINER") or DEFAULT_CONTAINER)
    raise ValueError(f"unknown BLOB_STORE '{kind}' (expected local or azure)")
