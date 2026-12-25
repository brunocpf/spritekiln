"""Tests for style presets that bring their own LoRA. Needs numpy, scipy, Pillow, torch, but no ComfyUI:
    python tests/test_style_loras.py      (or: -m pytest tests)
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_install import dl, load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE_FILES = ["spritekiln_zimage_pixel_art.safetensors", "styles/own.safetensors"]
CALLS = []


class FakeLoader:
    def load_lora_model_only(self, model, name, strength):
        CALLS.append((name, strength))
        return (model + "+" + name,)


@contextlib.contextmanager
def pack(entries):
    """The node pack with stub ComfyUI modules and the given STYLE_LORAS."""
    paths, nodes = types.ModuleType("folder_paths"), types.ModuleType("nodes")
    paths.get_filename_list = lambda kind: HERE_FILES
    nodes.LoraLoaderModelOnly = FakeLoader
    before = {k: sys.modules.get(k) for k in ("folder_paths", "nodes")}
    sys.modules.update(folder_paths=paths, nodes=nodes)
    try:
        p = load("ComfyUI-SpriteKiln/__init__.py", "sk_lora_test", package=True)
        table = p.style_loras.STYLE_LORAS
        saved = dict(table)
        table.update(entries)
        CALLS.clear()
        try:
            yield p
        finally:        # a failing test must not leak its entries into the next one
            table.clear()
            table.update(saved)
    finally:
        for k, v in before.items():
            sys.modules.pop(k)
            if v:
                sys.modules[k] = v


Z, K = "z_image (pixel LoRA)", "flux2 klein (pixel LoRA)"
OWN = {"8-bit (NES)": {"file": "own.safetensors", "model": Z, "strength": 1.1, "template": "trigword {subject}",
                       "page": "https://example.com/own"}}


def preset(p, style, model=Z):
    return p.nodes_gen.SK_StylePreset().run("a cat", style, model, 0, 0, 0, "auto", 1024, "")


def test_style_with_its_own_lora():
    with pack(OWN) as p:
        out = preset(p, "8-bit (NES)")
        assert out[8:10] == (1.1, "own.safetensors")
        assert out[0].startswith("trigword a cat"), "its own trigger, not the default LoRA's"


def test_other_styles_and_models_keep_the_default():
    with pack(OWN) as p:
        assert preset(p, "default")[8:10] == (0.8, "")
        out = preset(p, "8-bit (NES)", K)      # a Z-Image LoRA cannot load into klein
        assert out[8:10] == (1.0, "") and out[0].startswith("pixel art sprite, 8-bit") and "trigword" not in out[0]


def test_loader_picks_the_file():
    with pack(OWN) as p:
        run = p.style_loras.SK_StyleLora().run
        assert run("m", HERE_FILES[0], 0.8, "") == ("m+" + HERE_FILES[0],)
        assert run("m", HERE_FILES[0], 1.1, "own.safetensors") == ("m+styles/own.safetensors",), "found in a subfolder"
        assert run("m", "", 0.0, "") == ("m",) and len(CALLS) == 2, "no LoRA: model unchanged"


def test_missing_lora_says_what_to_do():
    entries = {"8-bit (NES)": dict(OWN["8-bit (NES)"], file="gone.safetensors")}
    with pack(entries) as p:
        try:
            p.style_loras.SK_StyleLora().run("m", HERE_FILES[0], 1.0, "gone.safetensors")
        except FileNotFoundError as e:
            for part in ("gone.safetensors", "https://example.com/own", "download_models.py styles", "models/loras"):
                assert part in str(e), (part, str(e))
            return
    raise AssertionError("a missing LoRA was ignored")


def test_every_style_lora_is_real_and_downloadable():
    manifest = {m["name"]: m for m in dl.load_manifest()}
    with pack({}) as p:
        styles = set(p.nodes_gen.STYLES) | set(p.nodes_hd.HD_STYLES)
        for style, e in p.style_loras.STYLE_LORAS.items():
            assert style in styles, style
            assert e["model"] is None or e["model"] in p.nodes_gen.TRIGGERS, style
            m = manifest[e["file"]]
            assert "{subject}" in e["template"], style
            assert m["tier"] in ("styles", "hd2d") and (m["directory"], m["page"]) == ("loras", e["page"]), style


def test_small_sprites_are_drawn_as_a_row_only_when_asked():
    with pack({}) as p:
        p.nodes_gen.ROWS["character (front, RPG)"] = (4, "a row of {subject}", 0.7)
        run = p.nodes_gen.SK_StylePreset().run
        args = ("a cat", "character (front, RPG)", "z_image (pixel LoRA)", 0, 0, 0, "auto", 1024, "")
        plain, row = run(*args), run(*args, small_in_row=True)
        assert plain[10] == 0 and "a row of" not in plain[0], "other workflows still get one sprite"
        assert "a row of a cat" in row[0] and row[8] == 0.7
        assert row[10] == plain[2] and row[2] == 4 * plain[2] and row[3] == plain[3]
        big = run("a cat", "character (front, RPG)", "z_image (pixel LoRA)", 96, 96, 0, "auto", 1024, "", small_in_row=True)
        assert big[10] == 0 and big[2] == 96, "large sprites fill the picture on their own"
        scene = run("a cat", "character (front, RPG)", "z_image (pixel LoRA)", 0, 0, 0, "scene", 1024, "", small_in_row=True)
        assert scene[10] == 0, "a scene cannot be cut apart"


def test_split_row_drops_miniature_copies_but_keeps_loose_weapon_tips():
    import numpy as np
    import torch
    im = np.zeros((1, 48, 120, 4), np.float32)
    im[0, 8:46, 5:25] = im[0, 8:46, 60:80] = (1, .5, .2, 1)
    im[0, 30:46, 27:36] = (0, 1, 0, 1)                      # a small copy, two pixels from the first sprite
    for i in range(14):
        im[0, 32 + i, 82 + i // 2] = (0, 0, 1, 1)           # a sword reaching the ground, not joined to the hand
    with pack({}) as p:
        out = p.nodes_sprite.SK_SplitRow().run(torch.from_numpy(im), 40)[0].numpy()
        assert len(out) == 2
        assert not (out[..., 1] == 1).any(), "the small copy stayed"
        assert (out[1][..., 2] == 1).sum() == 14, "the sword was lost"


def test_split_row_separates_sprites_that_touch_or_overlap():
    import numpy as np
    import torch
    im = np.zeros((1, 48, 150, 4), np.float32)
    im[0, 8:46, 5:25] = im[0, 8:46, 35:55] = im[0, 8:46, 80:100] = (1, .5, .2, 1)
    im[0, 12:15, 25:35] = (1, 0, 0, 1)                      # a plume joins the first two
    im[0, 40:42, 58:80] = (0, 0, 1, 1)                      # the third holds a sword out in front
    im[0, 6:46, 106:108] = im[0, 28:30, 100:106] = (0, 1, 0, 1)     # and an upright staff
    im[0, 20:30, 56:59] = (1, 1, 0, 1)                      # the second one's shield, above the sword tip
    with pack({}) as p:
        out = p.nodes_sprite.SK_SplitRow().run(torch.from_numpy(im), 24)[0].numpy()
        assert len(out) == 3
        assert (out[2][..., 1] == 1).sum() == 92, "the staff left its owner"
        assert (out[2][..., 2] == 1).sum() == 44 and (out[1][..., 2] == 1).sum() == 0, "the sword was cut"
        assert out[..., 3].sum() == im[..., 3].sum(), "nothing lost"


def test_a_lora_can_bring_its_own_row():
    own = {"HD-2D character (Octopath-like)": {"file": "own.safetensors", "model": "anima", "strength": 0.9, "page": "https://x",
                                               "template": "trigword {subject}", "row": (4, "trigword four of {subject}")}}
    with pack(own) as p:
        run = p.nodes_gen.SK_StylePreset().run
        args = ("a cat", "HD-2D character (Octopath-like)", "anima", 0, 0, 0, "auto", 1024, "")
        one, row = run(*args), run(*args, small_in_row=True)
        assert one[0].startswith("trigword a cat") and one[10] == 0
        assert row[0].startswith("trigword four of a cat") and row[2] == 4 * one[2] and row[10] == one[2]
        assert one[8:10] == row[8:10] == (0.9, "own.safetensors")


def test_login_only_lora_points_to_its_page():
    with pack({}) as p:
        msg = p.style_loras.missing_message("octopath_traverl.safetensors")
        assert "log in" in msg and "civitai.com/models/1938784" in msg and "download_models.py" not in msg


def test_split_row_gives_equal_cells_with_feet_on_one_line():
    import numpy as np
    import torch
    im = np.zeros((1, 48, 160, 4), np.float32)
    for x, w, top, bottom in ((5, 20, 8, 46), (45, 16, 10, 44), (90, 44, 6, 47)):      # the last is wider than a cell
        im[0, top:bottom, x:x + w] = (1, .5, .2, 1)
    im[0, 20:26, 26:29] = (0, 0, 1, 1)         # a sword tip one pixel from the first sprite: stays with it
    im[0, 2:4, 75:77] = (0, 1, 0, 1)           # a stray crumb: goes
    with pack({}) as p:
        split = p.nodes_sprite.SK_SplitRow().run
        out = split(torch.from_numpy(im), 40)[0].numpy()
        assert out.shape == (3, 48, 44, 4)
        assert {int(np.flatnonzero(f[..., 3].any(1))[-1]) for f in out} == {46}
        assert [int(f[..., 3].sum()) for f in out] == [20 * 38 + 18, 16 * 34, 44 * 41]
        same = torch.from_numpy(im)
        assert split(same, 0)[0] is same


def test_pre_colors_never_limits_a_big_palette():
    import numpy as np
    import torch
    ramp = np.stack(np.meshgrid(np.linspace(0, 1, 16), np.linspace(0, 1, 16), [0.5], indexing="ij"), -1)[:, :, 0]
    image = torch.from_numpy(np.repeat(np.repeat(ramp, 8, 0), 8, 1).astype("float32"))[None]
    with pack({}) as p:
        def count(**kw):
            out = p.nodes_pixel.SK_PixelPerfect().run(image, "fixed_size", 16, 16, 8, "dominant", 48, **kw)[0]
            return len(np.unique((out[0, ..., :3].numpy() * 255).round().reshape(-1, 3), axis=0))
        assert count() <= 48 and count(colors=16) <= 48
        assert count(colors=64) > 64


def test_generated_sprites_keep_pale_parts_without_a_halo():
    import numpy as np
    img = np.full((200, 200, 3), 255, np.uint8)
    img[40:160, 60:140] = (40, 40, 60)          # dark figure
    img[60:100, 80:120] = (238, 232, 224)       # pale face
    img[40:160, 58:60] = img[40:160, 140:142] = (215, 215, 220)     # blurred edge against the backdrop
    with pack({}) as p:
        a = p.nodes_pixel.core.refine_background(img, np.ones((200, 200), np.float32), 0.05, shadow=False) > 0
    assert a[60:100, 80:120].all(), "the face was removed"
    assert not a[60:140, 58:60].any() and not a[60:140, 140:142].any(), "a pale halo was kept"
    assert not a[:30].any()


def test_workflows_built_around_a_lora_list_it_for_download():
    for key, name in (("01b", "spritekiln_klein_base_tiny_treasures.safetensors"),
                      ("01c", "octopath_traverl.safetensors"), ("01d", "anima-turbo-v1.1.safetensors"),
                      ("09c", "spritekiln_qwen_walk_combat_sheet.safetensors"),
                      ("18b", "gear-fit-v1.safetensors"),
                      ("10b", "spritekiln_wan22_pixel_walk_high.safetensors"),
                      ("10b", "spritekiln_wan22_pixel_walk_low.safetensors")):
        models = dl.models_for_workflow(dl.find_workflow(key), dl.load_manifest())
        assert name in {m["name"] for m in models}, key


def test_login_only_file_is_explained_not_failed():
    model = {"directory": "loras", "name": "x.safetensors", "page": "https://example.com/x"}
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(out):
        assert dl.download(model, d)
        assert not os.path.exists(os.path.join(d, "loras", "x.safetensors"))
    assert "https://example.com/x" in out.getvalue() and "log in" in out.getvalue()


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


def _api(name):
    with open(os.path.join(ROOT, "workflows", "api", name + ".api.json"), encoding="utf-8") as f:
        return json.load(f)


def test_solstice_tiles_are_saved_in_wang16_order():
    """Solstice numbers corners clockwise (NW NE SE SW); wang16 goes row by row (NW NE SW SE)."""
    api = _api("30b_solstice_corner_tileset")

    def order(ref):
        n = api[ref[0]]
        if n["class_type"] == "ImageBatch":
            return order(n["inputs"]["image1"]) + order(n["inputs"]["image2"])
        assert n["class_type"] == "ImageFromBatch"
        i = n["inputs"]["batch_index"]
        return list(range(i, i + n["inputs"]["length"]))

    sheet = next(n for n in api.values() if n["class_type"] == "SK_SpriteSheet")
    got = order(sheet["inputs"]["images"])
    want = [(w & 3) | ((w >> 3) & 1) << 2 | ((w >> 2) & 1) << 3 for w in range(16)]
    assert got == want and sheet["inputs"]["columns"] == 4


def test_rd_flow_example_caption_has_the_length_the_model_wants():
    api = _api("29_rd_flow_64_sprites")
    caption = next(n["inputs"]["value"] for n in api.values() if n["class_type"] == "PrimitiveStringMultiline")
    assert 120 <= len(caption.split()) <= 200
    loader = next(n for n in api.values() if n["class_type"] == "RDFlow64Loader")
    assert loader["inputs"]["text_device"] == "cpu"  # on Apple GPUs the reader ignores the caption


def test_gear_fit_uses_its_trained_sentence_and_the_size_that_keeps_the_character_in_place():
    api = _api("18b_equipment_layer_gear_fit")
    texts = [n["inputs"] for n in api.values() if n["class_type"] == "StringConcatenate"]
    assert texts[0]["string_a"] == "Put the item from image 2 on the character in image 1:"
    assert texts[1]["string_b"] == ". Keep the pose, facing and everything else the same."
    # the text encode node scales pictures to 1024x1024: another canvas size moves the character out of line
    canvas = next(n for n in api.values() if n["class_type"] == "SK_ToCanvas")
    assert canvas["inputs"]["long_side"] == 1024
    latent = next(n for n in api.values() if n["class_type"] == "KSampler")["inputs"]["latent_image"][0]
    assert api[api[latent]["inputs"]["pixels"][0]] is canvas
