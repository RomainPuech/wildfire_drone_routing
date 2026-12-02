#!/usr/bin/env python3
"""T14.1 - Check that the Data/Code Availability links resolve and that the
Zenodo records match the GitHub public-release branch.

What it does (read-only; nothing is uploaded or modified):
  1. Resolves the two DOIs cited in the manuscript (and the concept DOI used in
     the repo README) through https://doi.org and records the landing URL.
  2. Fetches the Zenodo REST metadata of each record (status, version, access
     right, licence, title, related identifiers, files with size/md5) and the
     list of versions of each concept record.
  3. Queries the GitHub API for the repository visibility and the head commit of
     branch public-release and of tag v1.0.2.
  4. Lists the content of every zip in the data record WITHOUT downloading it,
     by reading only the zip central directory through HTTP range requests.
  5. If --code-zip is given (the Zenodo code archive downloaded once), compares
     its file list and the git blob hash of every file with `git ls-tree -r
     public-release` of the local clone.

Run (from the repo root):
    python scripts/revision/T14_zenodo_check.py \
        --code-zip /path/to/RomainPuech-wildfire_drone_routing-v1.0.2.zip

Outputs (results/revision/T14/):
    zenodo_records.json          metadata of both records + versions
    link_status.csv              one row per link checked
    zenodo_data_contents.csv     file list of every zip in the data record
    code_zip_vs_git.json         comparison of the code archive with public-release
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "revision" / "T14"

DATA_DOI = "10.5281/zenodo.21359921"
CODE_DOI = "10.5281/zenodo.21359445"
README_CONCEPT_DOI = "10.5281/zenodo.21301824"
GITHUB_TREE = "https://github.com/RomainPuech/wildfire_drone_routing/tree/public-release"
GH_API = "https://api.github.com/repos/RomainPuech/wildfire_drone_routing"
UA = {"User-Agent": "python-urllib/T14-link-check"}


def http_get(url: str, headers: dict | None = None) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.geturl(), r.read()


def get_json(url: str):
    return json.loads(http_get(url)[2])


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests (for zipfile)."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0
        self.n_requests = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        _, _, data = http_get(self.url, {"Range": f"bytes={self.pos}-{end}"})
        self.n_requests += 1
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-zip", type=Path, default=None)
    ap.add_argument("--branch", default="public-release")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    links = []
    # 1. DOI resolution
    for doi in (DATA_DOI, CODE_DOI, README_CONCEPT_DOI):
        st, final, _ = http_get(f"https://doi.org/{doi}")
        links.append({"link": f"https://doi.org/{doi}", "http_status": st, "resolves_to": final})
    st, final, _ = http_get(GITHUB_TREE)
    links.append({"link": GITHUB_TREE, "http_status": st, "resolves_to": final})

    # 2. Zenodo metadata + versions
    records = {}
    for doi in (DATA_DOI, CODE_DOI):
        rid = doi.split(".")[-1]
        r = get_json(f"https://zenodo.org/api/records/{rid}")
        m = r["metadata"]
        vers = get_json(f"https://zenodo.org/api/records/{rid}/versions?size=25")
        records[doi] = {
            "id": r["id"], "doi": r.get("doi"), "conceptdoi": r.get("conceptdoi"),
            "status": r.get("status"), "submitted": r.get("submitted"),
            "created": r.get("created"), "title": m.get("title"),
            "version": m.get("version"), "publication_date": m.get("publication_date"),
            "access_right": m.get("access_right"), "license": (m.get("license") or {}).get("id"),
            "resource_type": (m.get("resource_type") or {}).get("type"),
            "related_identifiers": m.get("related_identifiers"),
            "creators": [c.get("name") for c in m.get("creators", [])],
            "description": m.get("description"),
            "files": [{"key": f["key"], "size": f["size"], "checksum": f.get("checksum"),
                       "url": f["links"]["self"]} for f in r.get("files", [])],
            "versions": [{"id": h["id"], "version": h["metadata"].get("version"),
                          "date": h["metadata"].get("publication_date"),
                          "title": h["metadata"].get("title")} for h in vers["hits"]["hits"]],
        }
        links.append({"link": f"https://zenodo.org/api/records/{rid}", "http_status": 200,
                      "resolves_to": f"status={r.get('status')}; access={m.get('access_right')}; version={m.get('version')}"})

    # 3. GitHub
    gh = get_json(GH_API)
    br = get_json(f"{GH_API}/branches/{args.branch}")
    tags = {t["name"]: t["commit"]["sha"] for t in get_json(f"{GH_API}/tags?per_page=100")}
    github = {"visibility": gh.get("visibility"), "private": gh.get("private"),
              "license": (gh.get("license") or {}).get("spdx_id"),
              "branch": args.branch, "branch_head": br["commit"]["sha"],
              "branch_head_date": br["commit"]["commit"]["committer"]["date"], "tags": tags}
    records["github"] = github

    # 4. Data-record zip contents via range requests
    rows = []
    for f in records[DATA_DOI]["files"]:
        hf = HTTPRangeFile(f["url"], f["size"])
        try:
            z = zipfile.ZipFile(io.BufferedReader(hf, buffer_size=1 << 20))
            for zi in z.infolist():
                if zi.is_dir():
                    continue
                rows.append({"archive": f["key"], "path": zi.filename, "size": zi.file_size})
        except zipfile.BadZipFile as e:  # split volume or unreadable
            rows.append({"archive": f["key"], "path": f"<unreadable: {e}>", "size": ""})
    with (OUT / "zenodo_data_contents.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["archive", "path", "size"])
        w.writeheader()
        w.writerows(rows)

    # 5. Code zip vs git tree
    if args.code_zip:
        md5 = hashlib.md5(args.code_zip.read_bytes()).hexdigest()
        z = zipfile.ZipFile(args.code_zip)
        names = [n for n in z.namelist() if not n.endswith("/")]
        prefix = names[0].split("/")[0] + "/"
        zfiles = {n[len(prefix):]: n for n in names}
        ls = subprocess.check_output(["git", "-C", str(REPO), "ls-tree", "-r", args.branch]).decode()
        gt = {}
        for line in ls.splitlines():
            meta, path = line.split("\t", 1)
            _, typ, sha = meta.split()
            gt[path] = (typ, sha)
        mismatch = [p for p in sorted(set(zfiles) & set(gt))
                    if gt[p][0] == "blob" and git_blob_sha(z.read(zfiles[p])) != gt[p][1]]
        cmp = {"zip": str(args.code_zip), "zip_md5": md5, "zip_prefix": prefix,
               "n_zip_files": len(zfiles), "n_git_files": len(gt),
               "only_in_zip": sorted(set(zfiles) - set(gt)),
               "only_in_git": sorted(set(gt) - set(zfiles)),
               "content_mismatches": mismatch,
               "local_branch_head": subprocess.check_output(
                   ["git", "-C", str(REPO), "rev-parse", args.branch]).decode().strip()}
        (OUT / "code_zip_vs_git.json").write_text(json.dumps(cmp, indent=2))
        print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in cmp.items()}, indent=1))

    (OUT / "zenodo_records.json").write_text(json.dumps(records, indent=2))
    with (OUT / "link_status.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["link", "http_status", "resolves_to"])
        w.writeheader()
        w.writerows(links)
    for l in links:
        print(l)
    print("github", {k: v for k, v in github.items() if k != "tags"}, "v1.0.2 ->", tags.get("v1.0.2"))
    print("data-record files listed:", len(rows))


if __name__ == "__main__":
    main()
