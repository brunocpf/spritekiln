# SpriteKiln

**Make 2D game art on your own computer, free, with ComfyUI.** Sprites, rotations, animations, spritesheets,
tilesets and normal maps, in pixel art or painted HD. Real 1-pixel-per-pixel PNGs with transparency, not blurry
"pixel-style" pictures.

![A fox ranger in four recolours, and a moss golem and a forge lit by a moving light](docs/hero.gif)

<sub>All made with SpriteKiln on a Mac. The fox (96×96), golem and forge (128×128) are the web app's sample ideas, drawn by
workflow 01; the recolours and the moving light are workflows 21 and 28, which need no AI model.</sub>

It is a node pack plus 40 ready-made workflows, with an optional browser app on top. It covers much of what hosted
tools like Retro Diffusion and PixelLab do, with open-weight models and no credits or subscription. It is not
affiliated with either.

## Try it in five minutes, with nothing to download

Four workflows use no AI model at all: fix fake pixel art (14), sheet to GIF / Aseprite JSON (15), recolour and
upscale (21) and normal maps (28).

1. Put the repository in ComfyUI's `custom_nodes` folder and restart ComfyUI (0.41 or newer):
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/brunocpf/spritekiln
   ```
   You can also paste that address into ComfyUI-Manager under *Install via Git URL*.
2. In ComfyUI, open the template browser, choose **spritekiln** and pick 14, 15, 21 or 28. The example images are already in place.

Or use the browser app. With ComfyUI running, from the `spritekiln` folder:
```bash
python3 webui/serve.py       # then open http://127.0.0.1:8189   (on Windows: python webui\serve.py)
```

![The browser app: tools on the left, settings, and a sprite viewer with zoom, playback, next steps and history](docs/web_ui.png)

It has pixel-exact zoom, an animation player, palette readout, one-click hand-over from one tool to the next, and a
history of your runs. When a tool needs models it lists them and gives you the command.

## Then add the AI workflows you want

Download only what a workflow needs. This works on Windows, Linux and macOS, resumes if interrupted, and `--list`
shows the sizes first:
```bash
python3 scripts/download_models.py --workflow 01          # text to sprite
python3 scripts/download_models.py --workflow 04 05 06    # edit, change an area, rotate
python3 scripts/download_models.py --workflow 10          # animate
```
The animation workflows, 07, 09c, 18b and 18c also need the [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) node pack.

| | |
|---|---|
| ![Chibi adventurer, samurai and a house in a dark forest](docs/generated_sprites.png) | **Text to sprite (01).** 41 style presets from 8-bit to HD-2D, at the exact size and colour count you choose. |
| ![A knight raises his arm and lowers it again](docs/described_animation.gif) | **Animate (10, 11).** Pick an action or write one. This was "moves his right arm up and points to the sky, then returns his arm". |
| ![Painted hero, the same hero with a crown and cape, and a mushroom forest](docs/hd_art.png) | **HD art (22, 23, 26).** Painted characters, text edits ("add a crown and a purple cape") and parallax backgrounds. |

**What to expect.** Everything here was developed and run end to end on one machine, an Apple M5 Pro with 48 GB.
NVIDIA cards are expected to work but are untested, so please [report how it goes](https://github.com/brunocpf/spritekiln/issues).
A sprite takes about 15 s there and an animation 8 to 10 minutes ([timings](#5-measured-performance-apple-m5-pro--48-gb)).
Generated rotations and fast motions often need another seed or a few pixels fixed by hand: watch weapons, which can
detach or switch sides.

---

## 1. What you get

| # | Workflow | Model(s) | Retro Diffusion / PixelLab equivalent |
|---|---|---|---|
| 01 | Text → Pixel Art | Z-Image Turbo + pixel LoRA | RD Fast (styles, size, palette, transparent bg) |
| 01b | Text → cute pixel item | klein base + Tiny Treasures LoRA | item icons |
| 01c | Text → HD-2D character | Anima Turbo + Octopath-style LoRA | small shaded JRPG sprites, several views |
| 01d | Text → HD-2D scene | Anima Turbo + Octopath-style LoRA | lit diorama pictures (not snapped to a pixel grid) |
| 02 | Image → Pixel Art (direct + AI redraw) | Z-Image Turbo img2img | RD img2img / "strength" |
| 03 | Reference images → Pixel Art | FLUX.2 klein 4B + pixel LoRA | RD Plus reference images, PixelLab style reference |
| 04 | Edit pixel art (text + image refs) | FLUX.2 klein 4B | PixelLab "edit", RD Plus edit |
| 05 | Inpaint a region | FLUX.2 klein 4B | PixelLab inpainting |
| 06 | Rotate → 4/8 directions | FLUX.2 klein 4B | PixelLab rotations, RD turnaround |
| 07 | Rotate HQ | Qwen-Image-Edit-2511 + Multiple-Angles LoRA | PixelLab 8-dir (higher consistency) |
| 08 | Object → 4 views (2×2 sheet) | klein base + fal 2×2 LoRA | PixelLab isometric/top-down views |
| 09 / 09b | 4-dir walk spritesheet from text / reference | klein base + 4-walk LoRA | RD "walking" / spritesheet presets |
| 09c | **4-dir walk + attack + hurt sheet** from a reference (24 frames of 32×48) | Qwen-Image-Edit-2511 + walk + combat sheet LoRA | RD spritesheet presets |
| 10 | Animate sprite (35 actions + custom free text) | Wan 2.2 I2V-14B + pixel-animate LoRA | RD Animation, PixelLab text animation |
| 10b | **Walk cycle** from a side-view sprite | Wan 2.2 I2V-14B + pixel walk LoRA | clearer steps than 10's walk preset |
| 11 | Animate, seamless loop / return-to-pose | Wan 2.2 14B first = last frame | RD Animation loops |
| 16 | **8-direction animated spritesheet** | klein rotations + Wan 2.2 14B | PixelLab 8-dir animations |
| 17 | Keyframe in-betweening / combos | Wan 2.2 14B first→last frame | PixelLab keyframe interpolation |
| 18 | **Equipment layer (paper doll)** | FLUX.2 klein 4B per frame + layer diff | swappable weapons/armour on shared animations |
| 18b | **Equipment layer with Gear Fit** | Qwen-Image-Edit-2511 + Gear Fit LoRA | slower than 18, better at things held in the hands; for single frames |
| 18c | **Equipment layer for a whole animation** | Qwen-Image-Edit-2511 + Gear Fit Sheet LoRA | eight frames at once, much faster than 18b |
| 12 | Seamless tile / texture | Z-Image + seamless patch | RD Tile "single tile / variations" |
| 13 | Autotile tileset (wang16 + blob47) | Z-Image + SpriteKiln | RD Tile "tileset" |
| 14 | Unfake / pixelize / palette swap (no AI) | — | RD palette tools, *unfake.js* |
| 15 | Sheet → GIF / APNG / Aseprite JSON (no AI) | — | export tools |
| 19 | **Text → animation / VFX** (no sprite needed) | Z-Image + Wan 2.2 14B | RD Animation from text, effect animations |
| 20 | **Animated seamless tile** (water, lava…) | Z-Image + Wan 2.2 14B + seamless patch | RD animated tiles |
| 21 | Colour ramps, palette swap, hue shift, Scale2x/3x (no AI) | — | RD colour / upscale tools |
| 22 | **HD 2D art from text** (painted / cartoon) | Z-Image Turbo, no pixel LoRA | non-pixel 2D game art |
| 23 | HD edit with text + image refs | FLUX.2 klein 4B | |
| 24 | HD rotate → 4/8 directions | FLUX.2 klein 4B | |
| 25 | HD animate (35 actions + free text) | Wan 2.2 14B, no pixel LoRA | |
| 26 | HD seamless texture + horizontally looping parallax layer | Z-Image + seamless patch | |
| 27 | **Character → rig parts** (cutout animation) | SAM3.1 + FLUX.2 klein completion | Spine / DragonBones / Godot Skeleton2D prep |
| 28 | **Sprite normal maps** (pixel or HD, sprites or whole sheets) | model-free | SpriteIlluminator / Laigter-style 2D lighting |
| 28b | HD normal maps with AI shape | MoGe-2 + sprite normals | HD-2D-style lit sprites |
| 29 | RD Flow 64, native 64×64 sprites (optional node pack) | RD Flow 64 | sprites from a long description |
| 30 | Solstice, native 32×32 sprites (optional node pack) | Solstice 62M | tiny items and characters in seconds |
| 30b | Solstice corner tileset (optional node pack) | Solstice 62M + Tileset LoRA | 16 matching tiles from two material names |

Pixel-art output from the large models goes through the same **pixel-perfect pipeline**: background removal, snapping to a true pixel
grid at the exact art size, palette reduction or palette lock, cleanup and optional outline. You get real
1-pixel-per-pixel PNGs with transparency, not upscaled "fake" pixel art. (Not in 01d, which saves its scenes as drawn,
the HD workflows, or the small models in 29, 30 and 30b, which already draw on the pixel grid.)

### HD painted / cartoon mode (workflows 22–27)
Non-pixel 2D art, e.g. painted cartoon platformers, metroidvania hand-painted, cel-shaded anime, flat vector,
comic ink, storybook watercolour, chibi mobile, painted props, icons, VFX, parallax backgrounds and painted
textures (*SK HD Style Preset*). The HD workflows use the same models with the pixel LoRAs **off** and **no
grid/palette step**. `SK HD Cutout` produces full-resolution transparent PNGs with soft anti-aliased edges. It
uses the BiRefNet mask plus the backdrop key (gaps between limbs, ground shadows), cleans backdrop colour out of
edge pixels, and gives a whole animation one shared crop and size. APNG keeps full colour and soft alpha; the
GIF is a preview.

**Cutout rigs (27).** Many 2D games animate characters as rigged *parts* rather than drawing every frame.
Workflow 27 prepares those parts:
1. You list the parts in back-to-front draw order (`cape, left arm, left leg, right leg, torso, head, right arm,
   sword`).
2. SAM3.1 finds each part from its name.
3. FLUX.2 klein redraws each part alone and *complete*, including areas hidden behind other parts. Visible pixels
   stay exactly as in the original.
4. The result is a folder of full-canvas aligned PNGs (import them as layers in Spine, DragonBones or a Godot
   Skeleton2D), cropped PNGs, `parts.json` (boxes, draw order, pivot guesses) and a composite preview.

Character pixels that no listed part claims (e.g. a belt or bracers) go into a `rest` layer at the back. To
separate them, add them to the list (`belt, left forearm…`). Start from a neutral A- or T-pose with limbs apart. (Qwen-Image-Layered was evaluated for this too. It returned the whole
character as one layer, not body parts, so it is not part of the suite.)

### Normal maps for 2D lighting (workflows 28 / 28b)
HD-2D games light their sprites with the engine's lights using a **normal map** per sprite. `SK Sprite Normal Map`
builds one from two sources: a rounded "pillow" from each sprite's silhouette (`inflate`, `radius`, automatic per
sprite) and relief from the art's shading (`detail`). It is pixel-exact at native resolution, so a 64×64 sprite
gets a 64×64 normal map. Feed it a whole spritesheet and every frame gets normals in the same layout. For HD art,
**28b** blends in **MoGe-2** AI normals (`ai_weight`), which read real 3D form (faces, folds, belts, armour) and
look much more convincing under a moving light. `SK Normal Map Light Preview` renders the sprite under a circling
light, so you can check the result before it goes into the engine.

| Engine | Where the normal map goes | Convention |
|---|---|---|
| Godot 4 | `CanvasTexture.normal_texture` on the Sprite2D / AnimatedSprite2D, plus `PointLight2D` / `DirectionalLight2D` | OpenGL |
| Unity (URP 2D) | Sprite Editor → *Secondary Textures* → `_NormalMap`, plus 2D lights with *Use Normal Map* | OpenGL |
| Unreal (Paper2D) | Normal texture in a lit sprite material | DirectX |

### Resolution and art styles (8-bit → 32-bit → HD-2D)
Art size is free: every preset has a default, and you can set any `art_width/height` (16 px icons up to 256 px+
bosses and backgrounds). The presets cover the eras and looks:
**8-bit (NES)**, **PC-98 (16 colours)**, **16-bit (SNES/Mega Drive)**, **GBA (32-bit handheld)**, **32-bit (PS1/Saturn/arcade)**,
**HD-2D character (Octopath-like)**, **HD-2D scene (Octopath-like)**, **HD-2D portrait**, **high-detail modern (indie)**, **arcade fighter (large
sprite)**, **boss (large)**, plus characters, monsters, items, UI, VFX, textures, isometric, top-down, 1-bit, and more
(41 in total). Each preset also sets the **pixel-LoRA strength**. Strong (1.0) forces chunky, low-res pixels. Weak
(0.35–0.5) lets the model draw fine detail, which the large / high-detail styles use (32-bit, high-detail modern,
arcade fighter, boss). The HD-2D presets use 0.5–0.8 and GBA uses 0.7. HD-2D here means the *sprites*. The 3D
dioramas, tilt-shift and lighting of HD-2D games belong to your engine.

Four presets bring their own LoRA, an optional download (`python3 scripts/download_models.py styles`; Commodore 64
is a download by hand, and the script tells you from where):
**PC-98 (16 colours)** and **Commodore 64 (16 colours)** in 01, **cute item (Tiny Treasures)** in 01b and **fantasy item (dark, detailed)** in 22. If the
file is missing, the workflow stops and tells you where to get it.
The Commodore 64 style also uses the machine's real 16 colours. For any others, set `source` on the *SK Palette* node to
something other than `auto`.

**HD-2D with the Octopath-style LoRA (01c, 01d).** These get much closer to the look than the plain HD-2D preset in 01.
They need Anima Turbo (`python3 scripts/download_models.py --workflow 01c`) and one file you download by hand while logged
in to Civitai: the **Anima** version of [2DHD Pixel Art Octopath Style](https://civitai.com/models/1938784?modelVersionId=2993693),
saved as `models/loras/octopath_traverl.safetensors`. It was trained on screenshots of the game, and its page does not
give permission to sell the pictures you make with it. Use the preset in 01 for a game you plan to sell.

**Small characters are drawn as a row.** Image models draw about 100 art pixels across a picture, so a single 40 px
sprite per picture loses its face. In 01 and 01c the small character styles draw one character several times, and
`SK Split Sprite Row` cuts the row apart: one file per view. Above 56 px, sprites are drawn one per picture.

### Optional small models (workflows 29, 30, 30b)
These models draw straight on the pixel grid, so there is no grid to fix. SpriteKiln does not include them. Each
needs its own node pack in `ComfyUI/custom_nodes`, with the pack's `requirements.txt` installed in ComfyUI's Python, and
downloads its model on the first run.

* **[RD Flow 64](https://github.com/Retro-Diffusion/rd-flow-64)** by Retro Diffusion (29): 64×64 sprites with real
  transparency. It wants captions of 120–200 words
  ([prompting guide](https://github.com/Retro-Diffusion/rd-flow-64/blob/main/PROMPTING.md)). The download is 6.8 GB, and the
  model stays in memory until ComfyUI restarts. On a Mac keep `text_device` on `cpu`, as the workflow does: on the Apple GPU
  the model misreads the caption. **[Licence](https://huggingface.co/Retro-Diffusion/rd-flow-64/blob/main/LICENSE.md):
  the model is for non-commercial use only.** You own the pictures and may sell them, but not use them to train AI models.
* **[Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art)** by ThalisAI, with the
  [Pixel Art Nodes](https://github.com/thalismind/comfyui-pixel-art-nodes) pack (30, 30b): 32×32 sprites, and corner tilesets with
  the [Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora) (`python3 scripts/download_models.py --workflow 30b`).
  About 0.8 GB, Apache-2.0. Its small text encoder comes under the [Gemma terms](https://ai.google.dev/gemma/terms).

### Animation actions (workflows 10 / 11 / 16 / 19)
idle · walk · run · **sword slash** · **attack combo (3 hits)** · thrust/stab · ranged attack · kick · cast spell ·
charge up · **crouch** · crouch idle · block/guard · dodge roll · dash · slide · jump · climb · hurt · death ·
victory/emote, and for non-humanoids: creature idle · slime bounce · wing flap/fly · slither/crawl · monster
bite/claw · roar · fire/torch flicker · sway (trees, grass, banners) · water flow · chest/door opening · coin/item
spin · hover · glow pulse · explode/break · plus custom (free text).

**Non-humanoids.** Nothing is skeleton-based, so monsters, creatures, vehicles, props, effects and environment pieces
work in every workflow (generate, edit, rotate, animate, layer). The one exception is the 4-direction walk-sheet LoRA
(09), which is trained on humanoids. Use the `view` option *keep facing direction* for objects.
Looping actions (idle, walk, run, …) get an automatic **loop finder**. One-shot actions (slash, combo, death, …)
are sampled start-to-end. For longer combos, chain moves with **17 Keyframe in-betweening**. Each move's end pose
becomes the next move's start pose, so the frames line up exactly.

### Text → animation (any motion you can describe)
Set **action = custom** in *SK Animation Preset* and write the motion in `custom_motion`, e.g.
*"moves his right arm up and points to the sky, then returns his arm to the previous position"*.
* **11 (HQ)** pins the first *and* last video frame to your sprite, so "…then returns to the previous position"
  is guaranteed and the clip loops.
* **10** and **16 (all 8 directions)** start from the sprite and run freely.
* **19** needs no sprite at all: text → first frame → animation (characters, creatures, effects).
* **17** goes from one pose to another pose you supply.

The result is the same as for presets: a spritesheet, frames, GIF/APNG and Aseprite JSON. From the command line:
```bash
python3 scripts/sk_run.py 11_animate_sprite_hq_loop --image sprite=hero.png \
  --set "SK_AnimationPreset.action=custom" \
  --set "SK_AnimationPreset.custom_motion=raises his arm and points to the sky, then lowers it again"
```

### Modular equipment / paper-doll layering (workflow 18)
1. Make a **base** character: ideally a plain version without the gear (underwear/undersuit), so gear only *adds* pixels.
2. Animate the base with 10, 11, 16 or 17. You get a sheet with a fixed frame grid.
3. Run **18 Equipment layer** once per item (sword, axe, helmet, plate armour…). Each base frame is re-dressed by
   FLUX.2 klein from a reference picture of the item, using the same seed for every frame. The frame is snapped
   back to the base's exact grid, and only the pixels that differ from the base are kept, as a transparent layer.
4. By default 18 dresses the **first 4 frames** (the *Frames to dress* node) into a one-row sheet, for speed. For a
   full set, set *Frames to dress* to all frames and `sheet_columns` on the save node to the base sheet's column
   count. The layer sheet then has **the same layout as the base sheet**. In the engine, draw `base → armour → weapon`
   for the same frame index. `SK Composite Layers` previews any combination inside ComfyUI.

Limitations: anything the gear hides *behind* the body (a cape behind the legs, a sheathed sword on the back) is
part of the layer only where it is visible. Use separate front/back layers if your engine needs that, by running
18 twice with prompts like "only the cape". AI re-dressing can wobble between frames. Fix single frames by hand
or rerun with another seed, and raise `tolerance` if body pixels leak into the layer.

**18b, the Gear Fit version.** In our tests 18 drew two shields, or a sword floating beside the hand. 18b uses
Qwen-Image-Edit-2511 with the Gear Fit LoRA, which puts one item where you ask ("held in the left hand"). It takes
about 4-5 minutes per frame on a 48 GB Mac and needs most of its memory, so close other big apps first. Now and then
it redraws the character in one frame, and that frame's layer then shows body parts: try another seed for it. The LoRA
is a download by hand, and its licence asks you to credit "Spritely (spritely.studio)" when you publish the results.

**18c, eight frames at once.** The Gear Fit Sheet LoRA dresses eight frames in one picture, in about 3-6 minutes, and
keeps the character in place. Start here for a whole animation. Unusual poses (arms up, a wide run) sometimes miss the
item or get two, and a character who already holds something can too: try another seed, or redo that frame with 18b.
Leave empty space around the character for long items: in our 32 px test, sword tips were cut off at the edge of the
frame. Same licence and credit as 18b.

---

## 2. Install

**Recommended:** clone into `custom_nodes` as shown at the top, then run `scripts/download_models.py` for the
workflows you use. It finds the models folder of common ComfyUI setups; otherwise pass
`--models-dir /path/to/ComfyUI/models`. It uses `aria2c` when installed. To update, `git pull` and restart ComfyUI.

**Whole tiers** instead of single workflows:
```bash
python3 scripts/download_models.py core        # images, edits, rotations, tiles (~37 GB)
python3 scripts/download_models.py anim        # animation (~36 GB)
python3 scripts/download_models.py hq-rotate   # Qwen multi-angle rotations (~31 GB)
python3 scripts/download_models.py parts       # rig parts + AI normal maps (~2.4 GB)
python3 scripts/download_models.py styles      # optional style, sheet and walk LoRAs (~1.2 GB)
```

**`install.sh` (macOS / Linux)** suits a clone kept outside ComfyUI. It copies the node pack, the workflows and the
example images into ComfyUI and installs ComfyUI-GGUF. Add `--models core anim` or `--models --workflow 01` to
download models too. It finds ComfyUI in `~/ComfyUI-Installs/ComfyUI/ComfyUI`, `~/ComfyUI` or `~/Documents/ComfyUI`;
set `COMFYUI_DIR`, `MODELS_DIR` or `INPUT_DIR` for anything else. Use one method, not both, or ComfyUI loads the nodes twice.

Requirements: a recent ComfyUI (0.41+, which has the FLUX.2 klein, Wan 2.2, SAM3, MoGe and background-removal
nodes built in), Python packages that ComfyUI already ships (numpy, scipy, Pillow, torch), and `git`. `aria2c` is
optional and speeds up downloads. Memory: 48 GB unified memory or ~24 GB VRAM is comfortable for every workflow.
The image-only workflows also fit in less.

### Model stack (all open weights)
| Tier | Files | Size | License |
|---|---|---|---|
| core | Z-Image Turbo bf16, Qwen3-4B TE, Flux VAE | 20 GB | Apache-2.0 |
| core | FLUX.2 klein 4B distilled + base (bf16), flux2 VAE | 15.8 GB | Apache-2.0 |
| core | BiRefNet (background removal) | 0.4 GB | MIT |
| core | LoRAs: tarn59 Z-Image pixel art, Limbicnation klein pixel art, svntax 4-walk sheet, fal 2×2 sheet | 0.7 GB | Apache-2.0 |
| anim | Wan 2.2 I2V-14B GGUF Q4_K_M (high + low), UMT5-XXL fp16, Wan 2.1 VAE, styly-agents pixel-animate LoRA, Lightning 4-step LoRAs | 36 GB | Apache-2.0 |
| hq-rotate | Qwen-Image-Edit-2511 GGUF Q4_K_M, Qwen2.5-VL-7B TE (bf16), Qwen-Image VAE, fal Multiple-Angles LoRA, Lightning LoRA | 31 GB | Apache-2.0 |
| parts | SAM3.1 (rig parts), MoGe-2 normals (HD normal maps) | 2.4 GB | Meta SAM license / MIT (MoGe) |
| styles | [Tiny Treasures](https://huggingface.co/sunnygirl0106/tiny-treasures-pixel-klein4b) by sunnygirl0106, [walk + combat sheet](https://huggingface.co/svntax-dev/pixel_spritesheet_4walk_combat_32x48_v1) by svntax-dev | 0.6 GB | Apache-2.0 |
| styles | [Wan 2.2 pixel walk](https://huggingface.co/theamusing/wan2.2_pixel_walk_lora) by theamusing, for 10b | 0.3 GB | MIT |
| styles | [PC-98 Style](https://civitai.com/models/2182113) by kftiger, [Fantasy Game Assets](https://civitai.com/models/2376102) by NadaNadi | 0.3 GB | Civitai permissions: selling images is allowed; see each page for the rest |
| styles (by hand) | [Commodore 64 style](https://civitai.com/models/304097?modelVersionId=2453503) by IntraModel, version *ZIT C64*, saved as `C64style_Z-Image_Turbo.safetensors` | 0.1 GB | Civitai permissions: selling images is allowed |
| styles (by hand) | [Spritely Gear Fit](https://civitai.com/models/3010440?modelVersionId=3416358) by SpritelyStudio, for 18b | 1.2 GB | [Spritely Model License](https://spritely.studio/model-license): selling images is allowed; credit "Spritely (spritely.studio)" when you publish them; do not share the file or offer it as a service |
| styles (by hand) | [Spritely Gear Fit Sheet](https://civitai.com/models/3010440?modelVersionId=3418096) by SpritelyStudio, for 18c | 1.2 GB | [Spritely Model License](https://spritely.studio/model-license): selling images is allowed; credit "Spritely (spritely.studio)" when you publish them; do not share the file or offer it as a service |
| hd2d | [Anima Turbo](https://huggingface.co/circlestone-labs/Anima) by CircleStone Labs, with its text encoder | 5.4 GB | non-commercial model licence; the pictures may be used commercially |
| hd2d (by hand) | [2DHD Pixel Art Octopath Style](https://civitai.com/models/1938784) by Estylon | 0.1 GB | Civitai permissions: no permission to sell images; no modified versions |

**Why these choices on Apple Silicon.** MPS cannot hold fp8 tensors, so ComfyUI would up-cast fp8 checkpoints to
16-bit anyway. The suite therefore uses bf16/fp16 files for the small models and GGUF Q4 for the 14B/20B ones,
which ComfyUI-GGUF de-quantises on the fly. FLUX.2 **klein 4B** was picked over 9B because it is Apache-2.0 and
has the pixel-art LoRA ecosystem. Z-Image Turbo gives the fastest text-to-image (8 steps). **Wan 2.2 TI2V-5B was
tested and rejected.** On MPS it produced colour-corrupted video even at its native 1280×704, and it was slower
(702 s) than Wan 14B Q4 with the 4-step Lightning LoRAs (~450 s), which also has a pixel-art animation LoRA.
If you downloaded it earlier, `wan2.2_ti2v_5B_fp16.safetensors` and `wan2.2_vae.safetensors` (11.4 GB) can be deleted.

---

## 3. Using the workflows

* **Sizes are art pixels.** `art_width/height` is the final sprite size (e.g. 64×64). The model renders at about
  1024 px and SpriteKiln snaps the result to that exact grid.
* **Styles.** `SK Pixel Style Preset` has 41 presets (see *Resolution and art styles*). A preset sets the prompt
  wording, art size, colour count, background and pixel-LoRA strength. Any non-zero override wins.
* **Palettes.** `SK Palette` supports `auto` (k-means in OKLab), 15 built-in presets (PICO-8, Game Boy, C64, CGA,
  Endesga 16/32, Sweetie 16, SLSO8, Nyx8, …), `hex` strings and `palette_image`, which locks the output to the
  colours (up to `colors`) of any image (e.g. your original sprite). Dithering: Bayer 2/4/8 (use this for animations: the pattern
  is fixed, so it does not shimmer) and Floyd–Steinberg (stills; transparent pixels are skipped). Drop Lospec
  `.hex`, Paint.NET `.txt` (AARRGGBB) or GIMP `.gpl` files into `custom_nodes/ComfyUI-SpriteKiln/palettes/`. A
  palette with no readable colours raises an error instead of silently falling back.
* **Cleanup** merges only small clusters (`speck_size`, default ≤ 2 px) whose colour is close to their surroundings
  (`max_contrast`). 1-px eyes, highlights and dither patterns survive. Set `speck_size` to 0 to disable it.
* **Editing round-trips.** 04/05/06/07/10/11/16/17 take a sprite at native size. `SK Sprite → Model Canvas`
  upscales it by an integer factor for the model, and `SK Pixel Perfect (match_reference)` snaps the result back
  to the *same* grid. Edits never drift by half a pixel.
* **Outputs** land in `output/spritekiln/`: `name.png` (native), `name_x8.png` (preview) and, for animations,
  `_fNN.png` frames, `_sheet.png` + `_sheet.json` (Aseprite/Phaser/Godot-compatible frame data with one tag per
  row), GIF and APNG (native and upscaled), plus one upscaled GIF per row for multi-direction sheets. Files are named
  `<prefix>_00001…`, and APNGs end in `.apng.png`.

### Web UI
`python3 webui/serve.py` starts the browser app at http://127.0.0.1:8189. See [webui/README.md](webui/README.md).

### Scripting (local "RD API")
```bash
python3 scripts/sk_run.py 01_text_to_pixel_art --set "SK_StylePreset.subject=a goblin archer" --seed 7
python3 scripts/sk_run.py 10_animate_sprite --image "sprite=hero.png" --set "SK_AnimationPreset.action=sword slash"
python3 scripts/sk_run.py 16_8dir_animated_spritesheet --image sprite=hero.png --set "SK_AnimationPreset.action=walk"
python3 scripts/sk_run.py 06_rotate_8_directions --list      # show editable nodes/inputs
```
`sk_run.py` also takes `--out DIR` (where result files are copied, default `./spritekiln_out`), `--server` and
`--timeout`. API-format graphs are in `workflows/api/`. The node pack in ComfyUI is a *copy*: after you edit
`ComfyUI-SpriteKiln/`, run `./install.sh` again and restart ComfyUI. Regenerate everything from code with `python3 build/build_workflows.py`
(it reads the live `/object_info`, so widget orders always match your ComfyUI version).

---

## 4. SpriteKiln nodes

| Node | Purpose |
|---|---|
| SK Pixel Style Preset | RD-style presets → prompt, art size, model size, colours, transparency |
| SK Style LoRA | loads the LoRA a style preset brings, or the workflow's own |
| SK Split Sprite Row | cuts a row of small sprites into one image per sprite, feet on one line |
| SK Pixel Perfect | fake → real pixel grid: `fixed_size`, `auto_detect` (fractional grid detection), `scale_factor`, `match_reference`; dominant/median/mean/nearest sampling |
| SK Palette | k-means / preset / hex / palette-image, shared across frames, Bayer & Floyd–Steinberg dithering |
| SK Pixel Cleanup + Outline | contrast-aware speck removal (clusters ≤ N px), hard alpha, outer/inner outlines |
| SK Background → Transparent | `mask_and_key` (BiRefNet mask + backdrop key: enclosed gaps, edge defringe, ground-shadow removal), `key_refine` (same, no mask), border flood-fill, global key |
| SK Sprite → Model Canvas / SK Expand Canvas / SK Region Mask / SK Masked Merge | edit & inpaint helpers |
| SK Direction Prompts / SK Assemble Directions | 4/8-direction prompt lists (klein or Qwen multi-angle syntax), west mirroring, animated rows |
| SK Animation Preset | 35 actions + custom (combat, movement, creatures, props/FX) → motion prompt, frame count, fps, loop flag |
| SK Select Animation Frames | loop finder, even sampling, ping-pong |
| SK Stabilize Sprite Frames | removes video drift, anchored on the feet (extended arms/weapons don't drag the body) |
| SK Crop Frames to Content | uniform tight frame size for a whole animation |
| SK Pixel Upscale | Scale2x / Scale3x / Scale4x (EPX family) and nearest |
| SK Colour Ramp / SK Palette Swap / SK Hue Shift | hue-shifted ramps, exact colour swaps, OKLab recolours |
| SK Seamless Tiling + SK Seamless VAE Decode | tileable output from any model incl. DiTs (latent rolling) |
| SK Autotile Tileset | wang16 (2-corner / dual-grid) and blob47 sets + bitmask mapping |
| SK Frames → Spritesheet / Spritesheet → Frames / Image List → Batch / Tile Preview / Scale Nearest | utilities |
| SK Frames → Model Canvas / SK Model Canvas → Frames | several frames in one model picture, and back into frames that line up |
| SK Extract Equipment Layer / SK Composite Layers / SK Batch → Image List | paper-doll gear layers aligned to a base animation |
| SK HD Style Preset / SK HD Cutout / SK HD Art → Model Canvas | HD painted/cartoon presets, soft-edged decontaminated cutouts with shared crop + Lanczos resize, HD canvases for edit/video models |
| SK Rig Part Prompts / SK Rig Part Cutout / SK Save Rig Parts | named parts → SAM3 prompts + completion prompts, aligned part layers, PNG + JSON export |
| SK Sprite Normal Map / SK Normal Map Light Preview / SK Flatten | 2D-lighting normal + height maps (OpenGL/DirectX, optional MoGe blend), moving-light preview, RGBA → RGB |
| SK Save Pixel Art | PNG (+upscaled), sheet, Aseprite JSON (tags named per row, e.g. S/SE/E…), GIF (+ one per row), APNG |

---

## 5. Measured performance (Apple M5 Pro / 48 GB)
Wall-clock times from the test runs (models already on disk; the first run of a model family adds 20–60 s to load it).

| Workflow | Output | Time |
|---|---|---|
| 01 Text → pixel art (Z-Image, 8 steps @1024) | 64×64 sprite | ~15 s (76 s cold) |
| 02 Image → pixel art (direct + redraw) | 2 × 96×96 | 30 s |
| 03 Reference → pixel art (klein, 2 refs) | 64×64 | 74 s |
| 04 Edit (klein, 2 refs) | 64×64 ×2 palettes | 50 s |
| 05 Inpaint | 64×64 | 38 s |
| 06 Rotate 8 directions (5 generated + 3 mirrored) | 8-frame sheet | 138 s |
| 08 Object 2×2 views (klein base, 20 steps CFG 5) | 4 views | 220–275 s |
| 09 / 09b Walk spritesheet (klein base, 24 steps @512) | 128×128 sheet + 4 GIFs | 52 s / 74 s |
| 10 / 11 Animate (Wan 2.2 14B Q4, 4 steps, 33 frames @640²) | 4–12-frame sheet + GIF | 500–640 s |
| 10b Walk cycle (33 frames @640²) | 8-frame sheet + GIF | 550–750 s |
| 12 Seamless tile | 32×32 tile | 10–48 s |
| 13 Autotile tilesets (2 textures + wang16 + blob47) | 2 sheets | 14 s |
| 14 / 15 / 21 no-AI tools | | ~2 s |
| 16 8-direction animated sheet | 8 rows × N frames | ~40 min (5 rotations + 5 animations, 33 frames) |
| 16 with `directions = 4`, 17 video frames | 4 rows × 8 frames | 761 s |
| 17 Keyframe in-between (17 frames) | 6-frame sheet | 265 s |
| 19 Text → animation / VFX | 8-frame sheet | 576 s |
| 20 Animated seamless tile | 8-frame tile + 3×3 check | 496 s |
| 07 Rotate HQ (Qwen 2511 GGUF, 5 views) | 8-frame sheet | 525 s |
| 18 Equipment layer (4 frames) | layer sheet + preview | 178 s |
| 18b Equipment layer with Gear Fit (4 frames) | layer sheet + preview | 939 s |
| 18c Equipment layer, whole animation (8 frames) | layer sheet + preview | 175–340 s |
| 22 HD text → art | 768 px transparent PNG | 50 s |
| 23 HD edit (2 refs) | 768 px | 93 s |
| 24 HD rotate 8 directions | 8-view sheet | 217 s |
| 25 HD animate (33 frames) | 6–12-frame HD sheet + APNG | 534 s |
| 26 HD texture + parallax layer | 512 px tile + 1344×768 layer | 74 s |
| 27 Character → rig parts (8 parts) | aligned layers + JSON | ~5 min |
| 28 Sprite normal map (64×64 knight) | normal + height + lit preview | 10 s |
| 28b HD normal map with MoGe (504×768 hero) | normal + height + lit preview | 22 s |

Memory: every workflow ran within the 48 GB of unified memory. ComfyUI unloads models between stages.

---

## 6. Tips
* Sprites with a plain background key out most reliably. The style presets add one automatically. If a white
  object on a white background loses parts (e.g. a silver blade), set `background` to `gray` or `green`.
* Video models want room to move: keep `padding` at 8+ art pixels for attacks and jumps.
* For the most consistent rotations, generate the front view first, then run 07 (HQ). Use 06 for speed.
* If the Qwen multi-angle LoRA's left/right comes out swapped for your subject, switch `prompt_style` on *Direction
  Prompts* to klein (workflow 06's prompts), or swap the E/W outputs. The *Assemble Directions* order only
  re-sequences frames that are already labelled.
* Grid auto-detect measures the first frame and applies that grid to the whole batch, so frames stay aligned.
* Wan clips: `Video frames` must be 4n+1 (17, 33, 49…). More frames means smoother motion and longer runtime.
* Animation sharpness depends on how many video pixels each art pixel gets. The 14B workflows use a 640×640
  canvas (8 video px per art px for a 64-px sprite + padding). For bigger sprites raise `target_width/height`
  on *Sprite → Model Canvas* (e.g. 960×960). That is cleaner but slower.
* If a walk only shuffles its feet, the 4-step Lightning LoRA on Wan's *high-noise* model may be the cause: other
  pixel-animation projects report that it damps motion. Worth trying in 10 / 11, but not tested here: bypass that one LoRA, set
  the high-noise sampler to CFG 3.5 and raise the total steps to 8 (4 high, 4 low). It is several times slower.
* klein base (08/09) uses CFG 5 with 20–24 steps. The distilled model is 4 steps and is used everywhere else.

## 7. Tests
```bash
python -m pytest tests          # needs numpy, scipy, Pillow, torch, pytest (ComfyUI's Python has all but pytest)
```
`test_core.py` covers the pixel algorithms, `test_builder.py` the workflow generator, and `test_install.py` loading the
repository as a custom node, the model list and the web server's request checks. None of them need a GPU or models.

## 8. Sources & credits
Retro Diffusion (https://github.com/Retro-Diffusion/api-examples), PixelLab (https://www.pixellab.ai/docs),
Astropulse pixeldetector / ComfyUI-PixelArt-Detector, unfake.js / ComfyUI-PixelArt-Unfaker (ideas behind
`auto_detect`), Z-Image (Tongyi-MAI), FLUX.2 klein (Black Forest Labs), Wan 2.2 (Alibaba), Qwen-Image-Edit-2511,
LoRAs by tarn59, Limbicnation, svntax-dev, fal, styly-agents, lightx2v, kftiger, NadaNadi, sunnygirl0106, IntraModel, Estylon, SpritelyStudio and theamusing, Anima (CircleStone Labs), RD Flow 64 (Retro Diffusion), Solstice 62M (ThalisAI), BiRefNet, city96/ComfyUI-GGUF.

## 9. License
SpriteKiln's code (node pack, workflows, scripts, web UI) is licensed under the **GNU GPL v3.0**, the same license as
ComfyUI. See [LICENSE](LICENSE). The **models are not part of this repository**. The downloader fetches them from
their authors, and each has its own license (table in section 2). Check those before using outputs commercially.
The example images in `example_inputs/`, `docs/` and `webui/art/` were made with SpriteKiln.
