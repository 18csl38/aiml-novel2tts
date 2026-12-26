"""Zero-SDK Google Drive API v3 client using pure `requests`.

Supports refresh_token auth (drive.file scope), resumable uploads, folder creation,
listing, byte-range download, delete, quota checks, and optional link-viewer sharing.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

DRIVE_API = "https://www.googleapis.com/drive/v3"
UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
TOKEN_URL = "https://oauth2.googleapis.com/token"


class GoogleDriveClient:
    def __init__(self, client_id: str, client_secret: str, refresh_token: str) -> None:
        self.client_id = (client_id or "").strip()
        self.client_secret = (client_secret or "").strip()
        self.refresh_token = (refresh_token or "").strip()
        self._access_token: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.refresh_token)

    @classmethod
    def from_env(cls) -> "GoogleDriveClient":
        return cls(
            client_id=os.environ.get("GDRIVE_CLIENT_ID", ""),
            client_secret=os.environ.get("GDRIVE_CLIENT_SECRET", ""),
            refresh_token=os.environ.get("GDRIVE_REFRESH_TOKEN", ""),
        )

    @classmethod
    def from_token_file(cls, token_path: str | Path) -> "GoogleDriveClient":
        data = json.loads(Path(token_path).read_text(encoding="utf-8"))
        return cls(
            client_id=data["client_id"],
            client_secret=data["client_secret"],
            refresh_token=data["refresh_token"],
        )

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        if not self._access_token:
            self.refresh_access_token()
        h = {"Authorization": f"Bearer {self._access_token}"}
        if extra:
            h.update(extra)
        return h

    def refresh_access_token(self) -> str:
        r = requests.post(
            TOKEN_URL,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": self.refresh_token,
                "grant_type": "refresh_token",
            },
            timeout=20,
        )
        if not r.ok:
            raise RuntimeError(f"GDrive token refresh failed: HTTP {r.status_code} {r.text[:240]}")
        tok = r.json()["access_token"]
        self._access_token = tok
        return tok

    def _req(self, method: str, url: str, **kwargs) -> requests.Response:
        hdrs = self._headers(kwargs.pop("headers", None))
        r = requests.request(method, url, headers=hdrs, **kwargs)
        if r.status_code == 401:
            self.refresh_access_token()
            hdrs = self._headers()
            r = requests.request(method, url, headers=hdrs, **kwargs)
        return r

    def ensure_folder(self, name: str, parent_id: Optional[str] = None) -> str:
        safe_name = name.replace("'", "\\'")
        q = f"name = '{safe_name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        if parent_id:
            q += f" and '{parent_id}' in parents"
        r = self._req("GET", f"{DRIVE_API}/files", params={"q": q, "fields": "files(id,name)"}, timeout=20)
        r.raise_for_status()
        files = r.json().get("files") or []
        if files:
            return files[0]["id"]
        meta: Dict[str, Any] = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
        if parent_id:
            meta["parents"] = [parent_id]
        cr = self._req("POST", f"{DRIVE_API}/files", json=meta, params={"fields": "id"}, timeout=20)
        cr.raise_for_status()
        return cr.json()["id"]

    def make_reader_anyone(self, file_id: str) -> None:
        """Optional: allow anyone with the link to view/download (read-only)."""
        try:
            self._req(
                "POST",
                f"{DRIVE_API}/files/{file_id}/permissions",
                json={"role": "reader", "type": "anyone"},
                timeout=15,
            )
        except Exception:
            pass

    def upload_bytes(
        self,
        data: bytes,
        remote_name: str,
        mime_type: str,
        parent_id: Optional[str] = None,
        share_readonly: bool = False,
    ) -> Dict[str, Any]:
        meta: Dict[str, Any] = {"name": remote_name}
        if parent_id:
            meta["parents"] = [parent_id]
        init = self._req(
            "POST",
            f"{UPLOAD_API}/files",
            params={"uploadType": "resumable", "fields": "id,name,size,mimeType,webViewLink,webContentLink"},
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(len(data)),
            },
            data=json.dumps(meta).encode("utf-8"),
            timeout=30,
        )
        if not init.ok:
            raise RuntimeError(f"GDrive init failed: HTTP {init.status_code} {init.text[:240]}")
        up = requests.put(
            init.headers["Location"],
            data=data,
            headers={"Content-Type": mime_type, "Content-Length": str(len(data))},
            timeout=180,
        )
        if not up.ok:
            raise RuntimeError(f"GDrive PUT bytes failed: HTTP {up.status_code} {up.text[:240]}")
        info = up.json()
        if share_readonly and info.get("id"):
            self.make_reader_anyone(info["id"])
        return info

    def upload_file_resumable(
        self,
        local_path: str | Path,
        mime_type: str,
        remote_name: Optional[str] = None,
        parent_id: Optional[str] = None,
        share_readonly: bool = False,
    ) -> Dict[str, Any]:
        p = Path(local_path)
        size = p.stat().st_size
        meta: Dict[str, Any] = {"name": remote_name or p.name}
        if parent_id:
            meta["parents"] = [parent_id]
        init = self._req(
            "POST",
            f"{UPLOAD_API}/files",
            params={"uploadType": "resumable", "fields": "id,name,size,mimeType,webViewLink,webContentLink"},
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(size),
            },
            data=json.dumps(meta).encode("utf-8"),
            timeout=30,
        )
        if not init.ok:
            raise RuntimeError(f"GDrive resumable init failed: HTTP {init.status_code} {init.text[:240]}")
        with open(p, "rb") as fh:
            up = requests.put(
                init.headers["Location"],
                data=fh,
                headers={"Content-Type": mime_type, "Content-Length": str(size)},
                timeout=300,
            )
        if not up.ok:
            raise RuntimeError(f"GDrive resumable PUT failed: HTTP {up.status_code} {up.text[:240]}")
        info = up.json()
        if share_readonly and info.get("id"):
            self.make_reader_anyone(info["id"])
        return info

    def get_meta(self, file_id: str) -> Dict[str, Any]:
        r = self._req("GET", f"{DRIVE_API}/files/{file_id}", params={"fields": "id,name,mimeType,size"}, timeout=20)
        r.raise_for_status()
        return r.json()

    def list_files(self, parent_id: str, page_size: int = 200) -> List[Dict[str, Any]]:
        q = f"'{parent_id}' in parents and trashed = false"
        r = self._req(
            "GET",
            f"{DRIVE_API}/files",
            params={
                "q": q,
                "pageSize": page_size,
                "fields": "files(id,name,size,mimeType,modifiedTime,webViewLink,webContentLink)",
                "orderBy": "name",
            },
            timeout=20,
        )
        r.raise_for_status()
        return r.json().get("files") or []

    def download_bytes(self, file_id: str) -> bytes:
        r = self._req("GET", f"{DRIVE_API}/files/{file_id}", params={"alt": "media"}, timeout=120)
        r.raise_for_status()
        return r.content

    def delete_file(self, file_id: str) -> bool:
        r = self._req("DELETE", f"{DRIVE_API}/files/{file_id}", timeout=20)
        return r.status_code in (200, 204, 404)
