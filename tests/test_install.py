"""Tests for the ways people install and reach SpriteKiln: loading the repo as a custom node, the model
manifest and downloader, and the web UI's cross-site protection. Needs numpy, scipy, Pillow, torch:
    python tests/test_install.py      (or: -m pytest tests)
"""
import contextlib
import glob
import http.client
import http.server
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path, name, package=False):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    if package:
        sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dl = load("scripts/download_models.py", "sk_download_models")
serve = load("webui/serve.py", "sk_serve")


@contextlib.contextmanager
def running(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------- the repo root is a custom node
def test_repo_root_loads_as_custom_node():
    with tempfile.TemporaryDirectory() as inputs:
        stub = types.ModuleType("folder_paths")
        stub.get_input_directory = lambda: inputs
        stub.get_output_directory = stub.get_temp_directory = lambda: inputs
        before = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = stub
        try:
            # ComfyUI uses the full path, dots replaced, as the module name
            pack = load("__init__.py", os.path.join(ROOT, "x").replace(".", "_x_"), package=True)
        finally:
            sys.modules.pop("folder_paths")
            if before:
                sys.modules["folder_paths"] = before
        nodes = [k for k in pack.NODE_CLASS_MAPPINGS if k.startswith("SK_")]
        assert len(nodes) == 45, len(nodes)
        assert "spritekiln_example_sprite.png" in os.listdir(inputs), "example images reach the input folder"


def test_saved_animation_has_every_frame_once():
    import numpy as np
    import torch
    from PIL import Image
    with tempfile.TemporaryDirectory() as out:
        stub = types.ModuleType("folder_paths")
        stub.get_input_directory = stub.get_output_directory = stub.get_temp_directory = lambda: out
        stub.get_save_image_path = lambda prefix, folder, w, h: (out, prefix, 1, "", prefix)
        before = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = stub
        try:
            pack = load("ComfyUI-SpriteKiln/__init__.py", "sk_save_test", package=True)
            frames = torch.ones(3, 8, 8, 4)
            for i in range(3):
                frames[i, :, :, :3] = torch.tensor([i / 2, 0.5, 0.25])
            for upscale in (1, 4):
                pack.NODE_CLASS_MAPPINGS["SK_SavePixelArt"]().run(frames, "a%d" % upscale, upscale, True, 8.0, 0)
        finally:
            sys.modules.pop("folder_paths")
            if before:
                sys.modules["folder_paths"] = before
        for name, side in (("a1_00001.gif", 8), ("a4_00001.gif", 8), ("a4_00001_x4.gif", 32)):
            with Image.open(os.path.join(out, name)) as im:
                assert (im.n_frames, im.size) == (3, (side, side)), (name, im.n_frames, im.size)
                for i in range(3):
                    im.seek(i)
                    assert im.info["duration"] in (120, 130), (name, i, im.info["duration"])   # 8 fps in 1/100 s
                    want = np.round(np.array([i / 2, 0.5, 0.25]) * 255)
                    assert abs(np.array(im.convert("RGB")).astype(int) - want).max() <= 1, (name, i)


def test_template_folder_holds_only_workflows():
    # ComfyUI lists every workflows/*.json as a template, and serves only the first folder it finds
    for f in glob.glob(os.path.join(ROOT, "workflows", "*.json")):
        with open(f, encoding="utf-8") as fh:
            assert "nodes" in json.load(fh), f
    for clash in ("example_workflows", "example", "examples", "workflow"):
        assert not os.path.exists(os.path.join(ROOT, clash)), clash


# ---------------------------------------------------------------- models
def test_every_model_a_workflow_uses_is_downloadable_and_linked():
    manifest = {m["name"]: m for m in dl.load_manifest()}
    for f in sorted(glob.glob(os.path.join(ROOT, "workflows", "*.json"))):
        with open(f, encoding="utf-8") as fh:
            nodes = json.load(fh)["nodes"]
        for n in nodes:
            for v in n.get("widgets_values") or []:
                if isinstance(v, str) and v.endswith((".safetensors", ".gguf")):
                    assert v in manifest, (f, v)
                    if not manifest[v]["url"]:          # a download by hand: the notes say where from
                        assert manifest[v]["page"] and not any(m["name"] == v for m in n["properties"].get("models", [])), (f, v)
                        continue
                    link = {k: manifest[v][k] for k in ("name", "url", "directory")}
                    assert link in n["properties"].get("models", []), (f, v)


def test_workflow_lookup():
    assert dl.find_workflow("1") == dl.find_workflow("01") == "01_text_to_pixel_art"
    assert dl.find_workflow("9b") == "09b_walk_spritesheet_from_reference"
    assert dl.models_for_workflow("14_pixelize_and_recolor", dl.load_manifest()) == []


class Files(http.server.BaseHTTPRequestHandler):
    data = bytes(range(256)) * 9000
    ranges = []

    def do_GET(self):
        start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
        self.ranges.append(start)
        if start >= len(self.data):
            self.send_response(416)
            self.send_header("Content-Range", "bytes */%d" % len(self.data))
            self.send_header("Content-Length", "0")
            return self.end_headers()
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(self.data) - start))
        self.end_headers()
        self.wfile.write(self.data[start:])

    def log_message(self, *a):
        pass


def test_download_resumes_and_never_leaves_a_half_model():
    which, dl.shutil.which = dl.shutil.which, lambda _: None   # test the built-in downloader, not aria2c
    try:
        with running(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)) as port, \
                tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            model = {"directory": "vae", "name": "a.safetensors", "url": "http://127.0.0.1:%d/a" % port}
            dest = os.path.join(d, "vae", "a.safetensors")
            os.makedirs(os.path.dirname(dest))
            size = len(Files.data)
            # (bytes already in .part, bytes at the final name: how the old shell script left interrupted files)
            for part, final, first in ((None, None, 0), (1000, None, 1000), (0, 5000, 5000), (size, None, size),
                                       (size + 7, None, size + 7)):
                for path, n in ((dest + ".part", part), (dest, final)):
                    if os.path.exists(path):
                        os.remove(path)
                    if n is not None:
                        with open(path, "wb") as f:
                            f.write((Files.data + b"garbage")[:n])
                Files.ranges.clear()
                assert dl.download(model, d, wait=0), (part, final)
                assert Files.ranges[0] == first, (Files.ranges, first)
                with open(dest, "rb") as f:
                    assert f.read() == Files.data, (part, final)
                assert os.listdir(os.path.dirname(dest)) == ["a.safetensors"]
            Files.ranges.clear()
            assert dl.download(model, d) and not Files.ranges, "finished files are skipped"
    finally:
        dl.shutil.which = which


# ---------------------------------------------------------------- web UI
def test_webui_refuses_other_websites():
    server = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    server.verbose, server.allowed_hosts = False, {"localhost"}
    serve.COMFY = "http://127.0.0.1:9"   # nothing there: an allowed request gets 502 from the proxy
    with running(server) as port:
        def status(method, path, **headers):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.request(method, path, body=b"{}" if method == "POST" else None,
                      headers={k.replace("_", "-"): v for k, v in headers.items()})
            return c.getresponse().status

        here = "127.0.0.1:%d" % port
        assert status("GET", "/") == 200
        assert status("GET", "/sk/workflows") == 200
        assert status("POST", "/prompt") == 502, "scripts without an Origin still work"
        assert status("POST", "/prompt", Origin="http://" + here, Sec_Fetch_Site="same-origin") == 502
        assert status("GET", "/", Sec_Fetch_Site="cross-site", Sec_Fetch_Mode="navigate") == 200, "links still work"
        assert status("POST", "/prompt", Origin="https://evil.example") == 403
        assert status("POST", "/prompt", Origin="null") == 403
        assert status("POST", "/prompt", Sec_Fetch_Site="cross-site") == 403
        assert status("GET", "/history", Host="evil.example:%d" % port) == 403, "DNS rebinding"
        assert status("GET", "/ws", Origin="https://evil.example", Upgrade="websocket") == 403


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                failed += 1
                print("FAIL", name, e)
    sys.exit(1 if failed else 0)
