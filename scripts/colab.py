"""Move files to and from a Colab runtime over its Jupyter contents API (no notebook cells needed).

  COLAB_URL=https://... COLAB_TOKEN=... python scripts/colab.py put LOCAL_DIR_OR_FILE REMOTE_DIR
  COLAB_URL=https://... COLAB_TOKEN=... python scripts/colab.py get REMOTE_FILE LOCAL_FILE

COLAB_URL and COLAB_TOKEN are the runtime's proxy URL and token (Colab MCP `get_runtime`, or the
runtime's connection info). The token is short-lived (about an hour). Paths on the runtime are
absolute without the leading slash, e.g. content/jax-vs-torchtpu. Run the experiments themselves
in a kernel with subprocess, e.g. subprocess.Popen("bash scripts/run_all.sh", shell=True, cwd=...).
"""
import json
import os
import sys
import urllib.request

SKIP = {"__pycache__", ".git", "results", "archive", "data"}


def _req(method, path, body=None):
    r = urllib.request.Request(f"{os.environ['COLAB_URL']}/{path}", method=method,
                               data=json.dumps(body).encode() if body is not None else None,
                               headers={"X-Colab-Runtime-Proxy-Token": os.environ["COLAB_TOKEN"],
                                        "Content-Type": "application/json"})
    return urllib.request.urlopen(r)


def mkdirs(remote):
    parts = remote.strip("/").split("/")
    for i in range(1, len(parts) + 1):
        try:
            _req("PUT", "api/contents/" + "/".join(parts[:i]), {"type": "directory"})
        except Exception:
            pass


def put(local, remote):
    if os.path.isfile(local):
        mkdirs(remote)
        name = f"{remote.rstrip('/')}/{os.path.basename(local)}"
        _req("PUT", f"api/contents/{name}", {"type": "file", "format": "text", "content": open(local).read()})
        print("put", name)
        return
    for root, dirs, files in os.walk(local):
        dirs[:] = [d for d in dirs if d not in SKIP]
        rel = os.path.relpath(root, local)
        dst = remote if rel == "." else f"{remote.rstrip('/')}/{rel}"
        for f in files:
            if f.endswith((".py", ".sh", ".json", ".md", ".txt", ".toml")):
                put(os.path.join(root, f), dst)


def get(remote, local):
    os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
    with _req("GET", f"files/{remote}") as r, open(local, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    print("got", local, os.path.getsize(local), "bytes")


if __name__ == "__main__":
    {"put": put, "get": get}[sys.argv[1]](sys.argv[2], sys.argv[3])
