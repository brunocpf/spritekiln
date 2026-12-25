#!/usr/bin/env python3
"""Download the models SpriteKiln uses. Windows, Linux and macOS; Python standard library only.

  python scripts/download_models.py --workflow 01            only what workflow 01 needs
  python scripts/download_models.py --workflow 01 06 10      several workflows
  python scripts/download_models.py core anim                whole tiers: core | anim | hq-rotate | parts | styles | hd2d | solstice | all
  python scripts/download_models.py --workflow 01 --list     show files, sizes and what is missing; download nothing

Interrupted downloads resume when you run the command again. The models folder is found automatically
for common ComfyUI locations; otherwise pass --models-dir (or set MODELS_DIR). Uses aria2c when installed.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
API_DIR = os.path.join(ROOT, "workflows", "api")
TIERS = ("core", "anim", "hq-rotate", "parts", "styles", "hd2d", "solstice")
CHUNK = 1 << 20


def load_manifest():
    with open(os.path.join(HERE, "models.json"), encoding="utf-8") as f:
        return json.load(f)


def workflow_ids():
    return sorted(f[:-len(".api.json")] for f in os.listdir(API_DIR) if f.endswith(".api.json"))


def find_workflow(key):
    """'01', '9b' or '01_text_to_pixel_art' -> workflow id"""
    number = key.lower().zfill(3 if key[-1:].isalpha() else 2)
    for wid in workflow_ids():
        if wid == key or wid.split("_")[0] == number:
            return wid
    raise SystemExit("unknown workflow %r; choose from:\n  %s" % (key, "\n  ".join(workflow_ids())))


# node packs that download their own models on the first run: node name prefix -> (pack, size, page)
SELF_DOWNLOADING = {
    "RDFlow64": ("rd-flow-64", "6.8 GB", "https://github.com/Retro-Diffusion/rd-flow-64"),
    "PixelArt": ("comfyui-pixel-art-nodes", "about 0.8 GB", "https://github.com/thalismind/comfyui-pixel-art-nodes"),
}


def pack_for_workflow(wid):
    with open(os.path.join(API_DIR, wid + ".api.json"), encoding="utf-8") as f:
        classes = [node["class_type"] for node in json.load(f).values()]
    return next((pack for prefix, pack in SELF_DOWNLOADING.items() if any(c.startswith(prefix) for c in classes)), None)


def models_for_workflow(wid, manifest):
    with open(os.path.join(API_DIR, wid + ".api.json"), encoding="utf-8") as f:
        used = {v for node in json.load(f).values() for v in node["inputs"].values() if isinstance(v, str)}
    return [m for m in manifest if m["name"] in used]


def default_models_dir():
    if os.environ.get("MODELS_DIR"):
        return os.environ["MODELS_DIR"]
    home = os.path.expanduser("~")
    candidates = []
    if os.environ.get("COMFYUI_DIR"):
        candidates.append(os.path.join(os.environ["COMFYUI_DIR"], "models"))
    # this repo cloned into ComfyUI/custom_nodes/
    if os.path.basename(os.path.dirname(ROOT)) == "custom_nodes":
        candidates.append(os.path.join(os.path.dirname(os.path.dirname(ROOT)), "models"))
    candidates += [os.path.join(home, *p) for p in (
        ("ComfyUI-Shared", "models"), ("ComfyUI", "models"), ("Documents", "ComfyUI", "models"))]
    return next((c for c in candidates if os.path.isdir(c)), None)


def request(url, method="GET", start=0):
    headers = {"User-Agent": "spritekiln-downloader"}
    if start:
        headers["Range"] = "bytes=%d-" % start
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers, method=method), timeout=30)


def remote_size(url):
    try:
        with request(url, "HEAD") as r:
            return int(r.headers.get("Content-Length") or 0)
    except (OSError, ValueError):
        return 0


def gb(n):
    return "%.1f GB" % (n / 1e9) if n >= 1e8 else "%.1f MB" % (n / 1e6)


def is_done(dest):
    """A leftover .part / .aria2 marker next to the final name means an older download was interrupted."""
    return os.path.isfile(dest) and not os.path.exists(dest + ".part") and not os.path.exists(dest + ".aria2")


def fetch(url, dest):
    """Download to dest.part and rename when complete, so a half file never looks like a model."""
    part = dest + ".part"
    if os.path.isfile(dest):  # interrupted by the older download_models.sh, which wrote to the final name
        if not os.path.exists(part) or os.path.getsize(part) == 0:
            os.replace(dest, part)
            if os.path.exists(dest + ".aria2"):
                os.replace(dest + ".aria2", part + ".aria2")
    if shutil.which("aria2c"):
        subprocess.run(["aria2c", "-q", "-c", "-x", "8", "-s", "8", "-k", "16M", "--file-allocation=none",
                        "--max-tries=5", "--retry-wait=3", "--lowest-speed-limit=20K",
                        "-d", os.path.dirname(part), "-o", os.path.basename(part), url], check=True)
        os.replace(part, dest)
        return
    if os.path.exists(part + ".aria2"):  # has holes that only aria2c can fill
        os.remove(part + ".aria2")
        os.remove(part)
    start = os.path.getsize(part) if os.path.exists(part) else 0
    try:
        r = request(url, start=start)
    except urllib.error.HTTPError as e:
        # 416: nothing left to send. Complete only if the size says so, else start over.
        total = (e.headers.get("Content-Range") or "").rpartition("/")[2]
        if e.code != 416:
            raise
        if total != str(start):
            os.remove(part)
            raise OSError("partial file does not match the server's; starting over")
        os.replace(part, dest)
        return
    with r:
        if start and r.status != 206:  # server ignored the Range header
            start = 0
        total = start + int(r.headers.get("Content-Length") or 0)
        done, shown = start, 0.0
        with open(part, "ab" if start else "wb") as f:
            while True:
                block = r.read(CHUNK)
                if not block:
                    break
                f.write(block)
                done += len(block)
                if sys.stdout.isatty() and time.time() - shown > 0.5:
                    shown = time.time()
                    print("\r      %s / %s " % (gb(done), gb(total)), end="", flush=True)
    if sys.stdout.isatty():
        print("\r" + " " * 40 + "\r", end="")
    if total > start and done != total:
        raise OSError("connection closed at %s of %s" % (gb(done), gb(total)))
    os.replace(part, dest)


def download(model, models_dir, tries=10, wait=3):
    label = "%s/%s" % (model["directory"], model["name"])
    dest = os.path.join(models_dir, model["directory"], model["name"])
    if is_done(dest):
        print("ok    " + label)
        return True
    if not model.get("url"):  # the site only gives it to people who are logged in
        print("BY HAND  open %s, log in, and save the file as %s" % (model["page"], dest))
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print("fetch " + label, flush=True)
    for attempt in range(1, tries + 1):
        try:
            fetch(model["url"], dest)
            print("done  " + label)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                print("FAIL  %s: HTTP %d for %s" % (label, e.code, model["url"]))
                return False
            err = e
        except (OSError, subprocess.CalledProcessError) as e:
            err = e
        print("retry %s (attempt %d: %s)" % (label, attempt, err), flush=True)
        time.sleep(wait)
    print("FAIL  %s (%s)" % (label, model["url"]))
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tiers", nargs="*", metavar="tier", help="core anim hq-rotate parts styles hd2d solstice all (default: core anim)")
    ap.add_argument("--workflow", nargs="+", default=[], metavar="NN", help="only the models these workflows need")
    ap.add_argument("--models-dir", help="ComfyUI's models folder")
    ap.add_argument("--list", action="store_true", help="show files and sizes, download nothing")
    a = ap.parse_args(argv)

    manifest = load_manifest()
    tiers = ["anim" if t == "hq-anim" else t for t in a.tiers]
    for t in tiers:
        if t not in TIERS + ("all",):
            ap.error("unknown tier %r (%s, all)" % (t, ", ".join(TIERS)))
    if not tiers and not a.workflow:
        tiers = ["core", "anim"]
    wanted = {m["name"] for m in manifest if m["tier"] in tiers or "all" in tiers}
    for key in a.workflow:
        wid = find_workflow(key)
        names = {m["name"] for m in models_for_workflow(wid, manifest)}
        pack = pack_for_workflow(wid)
        if pack:
            print("%s needs the node pack %s, which downloads its own models (%s) on the first run: %s" % ((wid,) + pack))
        elif not names:
            print("%s needs no models: it runs as is." % wid)
        wanted |= names
    models = [m for m in manifest if m["name"] in wanted]
    if not models:
        return 0

    models_dir = a.models_dir or default_models_dir()
    if not models_dir:
        ap.error("no ComfyUI models folder found; pass --models-dir /path/to/ComfyUI/models")
    models_dir = os.path.abspath(os.path.expanduser(models_dir))
    print("models folder: " + models_dir)
    if any(m["name"].endswith(".gguf") for m in models):
        print("note: these workflows also need the ComfyUI-GGUF node pack (ComfyUI-Manager can install it)")

    missing = [m for m in models if not is_done(os.path.join(models_dir, m["directory"], m["name"]))]
    if a.list:
        total = 0
        for m in models:
            size = remote_size(m["url"]) if m.get("url") else 0
            if m in missing:
                total += size
            print("%-8s %9s  %s/%s" % ("ok" if m not in missing else "missing" if m.get("url") else "by hand", gb(size) if size else "?",
                                       m["directory"], m["name"]))
        print("to download: %s" % gb(total))
        return 0
    failed = [m for m in models if not download(m, models_dir)]
    if failed:
        print("SOME DOWNLOADS FAILED (run again to resume)")
    elif any(not m.get("url") for m in missing):
        print("DONE, except the files marked BY HAND above")
    else:
        print("ALL DOWNLOADS COMPLETE")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
