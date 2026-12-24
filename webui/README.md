# SpriteKiln web UI

A browser app for the SpriteKiln workflows: pick a tool, set it up, and look at the result in a proper sprite
viewer. It runs in your browser, talks to your local ComfyUI, and needs nothing beyond Python 3:
no npm, no build step, no extra packages.

## Start it

ComfyUI must already be running (by default at `http://127.0.0.1:8188`). Then, from the project folder (the one holding `webui/` and `workflows/`):

```bash
python3 webui/serve.py
```

and open <http://127.0.0.1:8189>.

Options:

| flag | default | |
|---|---|---|
| `--port` | `8189` | port of the web UI |
| `--host` | `127.0.0.1` | `0.0.0.0` makes it reachable from other devices on your network (no auth, so only on a trusted network) |
| `--comfy` | `http://127.0.0.1:8188` | the ComfyUI server to drive |
| `--workflows` | `../workflows` | folder holding `api/` (`index.json` and `*.api.json`) |
| `--allow-host` | – | extra host name the UI may be opened under. IP addresses, `localhost` and this computer's name always work |
| `-v` | off | log every request |

## How it works

`serve.py` (standard library only) does three things:

1. Serves the page (`index.html`, `app.js`, `viewer.js`, `style.css`, `art/`) from this folder.
2. Reverse-proxies the ComfyUI API, so the browser stays on one origin: `/prompt`, `/queue`,
   `/history/<id>`, `/interrupt`, `/upload/image`, `/view`, `/object_info`, `/system_stats`, plus the
   `/ws` websocket (live step progress and latent previews). It drops the browser's `Origin` header
   so ComfyUI's cross-origin protection does not reject the proxied calls. In exchange it makes that
   check itself: requests coming from other websites get a 403.
3. Lists the workflows from disk on every request, so regenerated workflows show up after a page reload,
   without restarting anything:
   - `GET /sk/workflows`: the entries of `workflows/api/index.json` with an `id` (`SpriteKiln_01_text_to_pixel_art.json`
     → `01_text_to_pixel_art`), plus any `api/*.api.json` that the index does not list.
   - `GET /sk/workflow/<id>`: the API graph `workflows/api/<id>.api.json`.

The page then does what `scripts/sk_run.py` does: upload images, patch the graph, `POST /prompt`, poll
`/queue` + `/history/<prompt_id>`, and show the files from `/view`.

## The screen

- **Tools** (left): all workflows by task, with plain names. The small number is the workflow number used in the main
  README. Names and descriptions are the `TOOLS` constant at the top of `app.js`, the groups are `GROUPS`; a workflow
  that is in neither appears under **Other** with its own title.
- **Settings** (middle): the form for the chosen tool. If ComfyUI is not running, or the tool needs nodes or model files you
  do not have, a notice says what is missing and gives the download command. It clears itself when ComfyUI comes back.
- **Workspace** (right): the sprite, its details, and the history of your runs.

### Workspace

- **Input / Result** switches between the picture the tool starts from and what came out. Drop or paste a picture to
  replace the input.
- In **Change an area**, drag a rectangle on the input. For tools that slice a sheet, the rows and columns are drawn over it.
- **Zoom** is in whole steps, so pixels stay square. *Fit* picks the largest that fits. Ctrl/⌘ + scroll zooms, dragging
  pans, *Grid* draws the pixel grid from 4×. The background can be a checkerboard, dark, light, green or magenta.
- **Animations** play from the native sheet: play/pause, frame by frame, scrub, preview speed, one row (direction) at a
  time, or the whole *Sheet*. The preview speed does not change the saved files.
- **Colours** lists the palette, most used first; *Copy hex* copies it, ready for a Palette section set to `hex`.
- **Next step** hands the sprite to another tool. From an animation it sends the frame on screen, or the whole sheet where
  the tool works on sheets.
- **Download** lists every file the run wrote: native and enlarged PNG, sheet, Aseprite JSON, GIF and APNG.

Keys, with the viewer focused: `+` `-` zoom, `0` fit, `G` grid, `space` play, `,` `.` previous / next frame.

## How the form is built

Nothing is hand-written per workflow. The form is read from the API graph and from ComfyUI's `/object_info`,
which supplies the dropdown options, min/max/step and tooltips:

- **Image**: every `LoadImage`, labelled by its title. Click, drag and drop, or paste. The file is
  uploaded to ComfyUI's input folder as `sk_<hash>_<name>` (`overwrite=true`), so a re-upload of the same picture
  reuses the file. You can also pick a file already in the input folder.
- **Prompt**: `CLIPTextEncode` nodes whose text is typed in rather than wired, and every
  `PrimitiveString` / `PrimitiveStringMultiline` node (labelled by title). Prompts titled "Negative" go
  under Advanced.
- **Main sections**: all typed-in inputs of `SK_StylePreset`, `SK_HDStylePreset`, `SK_AnimationPreset` (incl. its
  `art` pixel / HD switch), `SK_DirectionPrompts`, `SK_PartPrompts` (parts list, character), `SK_RegionMask`,
  `SK_ColorRamp`, `SK_PaletteSwap`, `SK_HueShift`, an `ImageScale` that has its own title (e.g. "Texture size"), and
  `SK_SliceSheet` when it slices your own uploaded image. A few rarely touched preset inputs (model, long side,
  extra, prompt template, background, completion template) are under Advanced as "… — more". Two nodes with the same
  name are told apart by their style ("Style · texture (painted, tileable)") or a number ("Palette (2)").
- **Settings**: every `PrimitiveInt` (labelled by title; "(4n+1)" frame counts are rounded for you), one
  **Seed** with *New* and *Random each run* / *Locked* (applies to every sampler seed:
  `KSampler`, `KSamplerAdvanced`, `RandomNoise`), and **Animation FPS** for animation saves when the FPS
  is a typed-in value.
- **Normal map** (28, 28b): `SK_SpriteNormalMap`'s inflate, radius, detail, detail blur, strength, convention
  and AI weight. The lit preview (light circling the sprite) plays in the workspace.
- **Advanced** (collapsed): `SK_Palette`, `SK_Cleanup`, `SK_BackgroundRemove`, `SK_PixelPerfect`, `SK_ToCanvas`,
  `SK_Tileset`, `SK_Stabilize`, and for the HD / rigging tools `SK_HDCanvas` (width, height, padding %, background),
  `SK_HDCutout` (output long side, margin, soft edges, remove shadow), `SK_PartLayout` (hidden reach %, minimum part
  size, rest layer) and `SK_PartCutout` (expand %, when the workflow sets it). In the no-AI workflows (14, 15, 21) these are the point of the tool, so they are
  shown on the main form instead.

Only inputs that are typed in, not wired from another node, appear; a wired input is driven by something
else in the graph. Your last values per workflow are remembered in this browser. **Reset** restores the
workflow's defaults.

## Presets and looks (reuse settings across tools)

- **Presets ▾** on every tool section (Style, Palette, Pixel grid, Cleanup & outline, Background removal, Model canvas…)
  saves that section's values under a name. Presets are stored per section *type*, so a Palette preset saved in
  14 appears in the Palette sections of 01, 02, 04 and every other tool that has a Palette section. **Apply** sets the
  values; **✕** deletes your own presets.
- **Looks ▾** (under the tool's title) bundles several sections: *Save current* stores every section of the tool, and
  *Apply* sets each matching section of the current tool and says which sections it changed or skipped.
- A preset never changes the **subject**, the **character** or the **model** (that is tied to the AI model a tool loads).
- Reference locks are protected. A palette wired to the original sprite ("Lock to the sprite's palette") keeps its
  source and colour count, and a pixel grid wired to a reference keeps its `match_reference` mode. The status line
  says when something was kept.
- **Built-in presets**:
  - Style: *FFBE-style chibi 96×120 (tested)*, *GBA chibi 32×32*, *FFT-style unit 32×48*, *HD anime JRPG 80×112*
  - Pixel grid: *Detailed (64 colour clusters)*, *Smooth shading (median)*
  - Palette: *Clean, no dither*, *Rich 48 colours*, *PICO-8*, *Game Boy + Bayer*
  - Cleanup: *Keep detail*, *Soft auto outline*, *Dark outline*, *Heavy despeckle*
  - Background removal: *Clear enclosed gaps (global key, tested)*, for edits (04) where gray backdrop is trapped inside a staff ring or between limbs
  - Look: *FFBE-style chibi sprite (tested)*. This is the combination checked end to end in 03 with a style-reference
    sprite: style HD-2D character, 96×120, 40 colours, 64 colour clusters, speck size 2, no outline, no dither.
    Its note gives the subject wording that worked. The other style presets have not been generation-tested.
- Presets and looks live in this browser's `localStorage` (`sk.presets`, `sk.looks`). The built-ins are the
  `BUILTIN_PRESETS` / `BUILTIN_LOOKS` constants in `app.js`.

## Running, progress and cancelling

**Generate** (or ⌘↵ / Ctrl+Enter anywhere) queues the job. **×2, ×4, ×8** queue that many variations, each with its own
seed (a locked seed counts up). ComfyUI runs one job at a time; each one is a tile in the history.

- While it runs you see the current step, the elapsed time and overall progress, also in the browser tab's title. A live
  picture appears only if ComfyUI was started with a preview method (e.g. `--preview-method auto`).
- Results of finished stages show up while the rest is still running (useful for the 40-minute 8-direction sheet).
- Errors show the failing node, the exception and the end of the traceback. If ComfyUI accepted the job but skipped an
  output because of an invalid value, a warning says which one.
- **Cancel** removes a waiting job from the queue, or stops it while it runs.
- You can reload or close the page: jobs are tracked by prompt id and picked up again.
- The last 80 runs are kept in this browser's `localStorage` (only the details; the images stay in ComfyUI's output
  folder). **Reuse these settings** loads a run's values and seed. Removing runs never deletes files.

HD, rigging and AI normal-map tools (22–27, 28b) are not pixel art, so they are drawn smoothly and can be zoomed out below 100%.
Intermediate pictures (raw model output, tiling checks) are the faded tiles in the history. Rig parts (27) list every part with its
full-canvas and cropped layer.

## Files

| file | |
|---|---|
| `serve.py` | static server + ComfyUI proxy + workflow listing |
| `index.html` | page shell |
| `app.js` | form builder, run/poll/websocket, details, history |
| `viewer.js` | the sprite viewer: zoom, grid, playback, area picking |
| `art/` | sprites for the start screen |
| `style.css` | layout and theme (follows the system light/dark setting; the ☾/☀ button overrides it) |

## Names

Node classes were renamed from `PF_*` to `SK_*` (the old IDs stay registered as aliases). The UI treats both as the
same node, so workflows using either prefix get the same form, labels and presets. `serve.py` accepts GUI workflow files
named `SpriteKiln_NN_*.json` or the older `PixelForge_NN_*.json`. Output and example-input names come from the
workflows and ComfyUI's history, not from the UI, so the `spritekiln/` output subfolder needs no setting here.
Data saved by the PixelForge-era UI in this browser (`pf.*` keys: history, forms, presets, looks, theme) is moved to
`sk.*` keys on the first load.

