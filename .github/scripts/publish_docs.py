"""Follow a native Read the Docs build or trigger one for the current main SHA."""

import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode

HOST = "https://app.readthedocs.org"
PROJECTS = {"pt-br": "autohybts", "en": "autohybts-english"}


def get(url):
    return subprocess.check_output(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "25", url], text=True
    )


def trigger(project, hook):
    # Send the integration token on stdin, never in arguments, logs or a URL.
    hook_id, _, token = hook.partition(":")
    if not re.fullmatch("[0-9]+", hook_id) or not token.strip():
        raise SystemExit(f"Configure the Generic API integration ID:token for {project}.")
    body = urlencode({"branches": "main", "default_branch": "main", "token": token})
    status = subprocess.check_output(
        [
            "curl",
            "-sS",
            "--max-time",
            "30",
            "--data-binary",
            "@-",
            "--output",
            "/dev/null",
            "--write-out",
            "%{http_code}",
            f"{HOST}/api/v2/webhook/{project}/{hook_id}/",
        ],
        input=body,
        text=True,
    )
    if not status.startswith("2"):
        raise SystemExit(f"{project} rejected the build request (HTTP {status}).")


def publish(language, sha, version, hook):
    project = PROJECTS[language]
    api = f"{HOST}/api/v3/projects/{project}"
    site = f"https://autohybts.readthedocs.io/{language}/latest/"
    config = json.loads(get(f"{api}/versions/latest/"))
    if config["identifier"] != "main" or not config["active"]:
        raise SystemExit(f"Activate latest on main in {project}.")
    previous = None
    requested = False
    polls = 60
    for attempt in range(polls):
        if attempt:
            time.sleep(20)
        results = json.loads(get(f"{api}/builds/?version=latest&limit=5"))["results"]
        build = next((b for b in results if b["version"] == "latest"), None)
        current = build and build["commit"] == sha
        pending = build and build["state"]["code"] not in {"finished", "cancelled"}
        if current and build["success"] and not pending:
            title = re.search(r"<title>([^<]*)</title>", get(site))
            if title and title[1].strip().endswith(f"AutoHybTS {version}"):
                print(f"Verified {site} at {sha} (build {build['id']}, {version}).")
                return
            print(f"Waiting for {site} to show {version}.", flush=True)
            continue
        if current and not pending and requested and build["id"] != previous:
            raise SystemExit(f"Build failed: {build['urls']['build']}")
        # Give the GitHub integration a chance to start before requesting a build.
        if not requested and not pending and attempt >= 2:
            if not hook:
                if attempt == 2:
                    print(f"Waiting for the native {project} build at {sha}.", flush=True)
                if attempt < polls - 1:
                    continue
                key = "RTD_PT_HOOK" if language == "pt-br" else "RTD_EN_HOOK"
                raise SystemExit(f"No successful build for {sha}. Check {project} or set {key}.")
            previous = build["id"] if build else None
            trigger(project, hook)
            requested = True
            print(f"Requested latest for {project}.", flush=True)
    raise SystemExit(f"Could not verify {sha} and {version} at {site} within 20 minutes.")


if __name__ == "__main__":
    source = Path("src/autohybts/__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"$', source, re.MULTILINE)
    if not match:
        raise SystemExit("Missing package version.")
    publish(os.environ["LANGUAGE_CODE"], os.environ["GITHUB_SHA"], match[1], os.getenv("RTD_HOOK"))
