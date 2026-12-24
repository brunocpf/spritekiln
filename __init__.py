"""Lets this repository be used directly as a ComfyUI custom node (git clone into custom_nodes/,
ComfyUI-Manager's "Install via Git URL", or the Comfy Registry). The nodes live in ComfyUI-SpriteKiln/;
the workflows in workflows/ show up in ComfyUI under Templates."""
import importlib
import logging
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def _install_example_inputs():
    """The workflows open with example images selected; LoadImage only sees ComfyUI's input folder."""
    import folder_paths
    src, dest = os.path.join(HERE, "example_inputs"), folder_paths.get_input_directory()
    try:
        os.makedirs(dest, exist_ok=True)
        for name in os.listdir(src):
            if name.endswith(".png") and not os.path.exists(os.path.join(dest, name)):
                shutil.copyfile(os.path.join(src, name), os.path.join(dest, name))
    except OSError as e:  # e.g. a read-only input folder: the nodes still work
        logging.warning("SpriteKiln: could not copy the example images to %s: %s", dest, e)


_pack = importlib.import_module(__name__ + ".ComfyUI-SpriteKiln")
NODE_CLASS_MAPPINGS = _pack.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = _pack.NODE_DISPLAY_NAME_MAPPINGS
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
_install_example_inputs()
