"""LoRA files that belong to a style preset, and the node that loads them.

A preset without an entry here uses the workflow's own LoRA (or none). To add one, put the file in
scripts/models.json too (tier "styles"), so people can download it."""
import os

CAT = "SpriteKiln/generate"

# style name -> {"file": name in models/loras, "model": SK_StylePreset model it was trained for (None = HD presets),
#                "strength": weight, "template": prompt with the LoRA's trigger words, "page": where it comes from,
#                "login": optional, the version to pick on a page that only lets logged-in people download,
#                "row": optional (sprites, template) for small sprites drawn as a row, see ROWS in nodes_gen.py}
# With another model the style falls back to its plain template and that workflow's own LoRA.
OCTOPATH = {"file": "octopath_traverl.safetensors", "model": "anima", "strength": 1.0, "login": "Anima",
            "page": "https://civitai.com/models/1938784?modelVersionId=2993693"}

STYLE_LORAS = {
    "HD-2D character (Octopath-like)": dict(
        OCTOPATH, template="Octopath Traverl Style, pixel art game sprite of {subject}, chibi proportions, big head, full body, "
                           "standing, front view",
        row=(4, "Octopath Traverl Style, pixel art sprite sheet, one row of four small separate sprites of the same character, "
                "{subject}, front view, three-quarter view, side view and back view, chibi proportions, big head, full body, "
                "all the same size, evenly spaced")),
    "HD-2D scene (Octopath-like)": dict(
        OCTOPATH, template="Octopath Traverl Style, {subject}, wide shot from a high angle, depth of field, tilt shift, "
                           "bloom"),
    "PC-98 (16 colours)": {
        "file": "spritekiln_zimage_pc98.safetensors", "model": "z_image (pixel LoRA)", "strength": 1.0,
        "template": "pc98style pixel-art image of {subject}", "page": "https://civitai.com/models/2182113"},
    "Commodore 64 (16 colours)": {
        "file": "C64style_Z-Image_Turbo.safetensors", "model": "z_image (pixel LoRA)", "strength": 1.0, "login": "ZIT C64",
        "template": "C64style pixel art, {subject}", "page": "https://civitai.com/models/304097?modelVersionId=2453503"},
    "cute item (Tiny Treasures)": {
        "file": "spritekiln_klein_base_tiny_treasures.safetensors", "model": "flux2 klein base", "strength": 1.0,
        "template": "tinytreasure, a cute chubby {subject}",
        "page": "https://huggingface.co/sunnygirl0106/tiny-treasures-pixel-klein4b"},
    "fantasy item (dark, detailed)": {
        "file": "spritekiln_zimage_fantasy_assets.safetensors", "model": None, "strength": 1.0,
        "template": "g4me_ass3t, polished 2D game item icon of {subject}, single object, centered, painterly shading, "
                    "clean outline", "page": "https://civitai.com/models/2376102"},
}


def style_lora(style, model=None):
    """The preset's own LoRA for this model, or None. A LoRA only fits the model it was trained on."""
    entry = STYLE_LORAS.get(style)
    return entry if entry and entry["model"] == model else None


def find_lora(name, available):
    """`name` as ComfyUI lists it: people sort LoRAs into subfolders, so match the file name alone."""
    if name in available:
        return name
    return next((a for a in available if a.replace("\\", "/").rsplit("/", 1)[-1] == name), None)


def missing_message(name):
    entry = next((e for e in STYLE_LORAS.values() if e["file"] == name), {})
    page, version = entry.get("page"), entry.get("login")
    msg = "This style needs the LoRA file %s, which is not in ComfyUI's models/loras folder.\n" % name
    if version:
        msg += "Open %s, log in, download the version called %s and save it there as %s.\n" % (page, version, name)
    elif page:
        msg += ("Get it with:  python scripts/download_models.py styles\nor by hand from %s, saved as %s.\n" % (page, name))
    else:
        msg += "Get it with:  python scripts/download_models.py --workflow <number of this workflow>\n"
    return msg + "Then press R in ComfyUI to refresh the file lists, or pick another style."


class SK_StyleLora:
    """Load the LoRA a style preset asks for; the workflow's own LoRA when the style has none."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": ("STRING", {"default": "", "tooltip": "LoRA for styles that do not bring their own. "
                                                               "Empty = none."}),
            "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
        }, "optional": {
            "style_lora": ("STRING", {"forceInput": True, "tooltip": "From the style preset; replaces lora_name "
                                                                     "unless it is empty."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, model, lora_name, strength_model, style_lora=""):
        name = (style_lora or "").strip() or lora_name.strip()
        if not name or strength_model == 0:
            return (model,)
        import folder_paths
        found = find_lora(os.path.normpath(name), folder_paths.get_filename_list("loras"))
        if found is None:
            raise FileNotFoundError(missing_message(name))
        import nodes
        return nodes.LoraLoaderModelOnly().load_lora_model_only(model, found, strength_model)


NODES = {
    "SK_StyleLora": (SK_StyleLora, "Style LoRA"),
}
