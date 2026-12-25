/* SpriteKiln web UI — drives the SpriteKiln ComfyUI workflows through serve.py (same origin). */
"use strict";

// ---- constants -------------------------------------------------------------------------------
const GROUPS = [
  ["Create", ["01", "01b", "01c", "01d", "02", "03", "29", "30"]],
  ["Edit", ["04", "05", "14", "21"]],
  ["Directions", ["06", "07", "08"]],
  ["Animate", ["10", "10b", "11", "19", "16", "09", "09b", "09c", "17", "18", "18b", "18c", "15"]],
  ["Tiles", ["12", "13", "30b", "20"]],
  ["HD 2D art", ["22", "23", "24", "25", "26"]],
  ["Rigging and lighting", ["27", "28", "28b"]],
];
// number -> [name, what it does]; the workflow's own title is used for anything not listed
const TOOLS = {
  "01": ["Text to sprite", "Describe a character, item or scene and get real pixel art at the exact size you ask for."],
  "01b": ["Cute item from text", "Chubby, softly shaded item icons."],
  "01c": ["HD-2D character", "Small, richly shaded JRPG sprites, front, side and back."],
  "01d": ["HD-2D scene", "A lit diorama with small characters."],
  "02": ["Image to pixel art", "Turn any picture into pixel art, by direct conversion or an AI redraw."],
  "03": ["Match a style", "Draw a new subject in the style of a reference sprite."],
  "04": ["Edit a sprite", "Say what to change. A second picture can serve as a reference."],
  "05": ["Change an area", "Redraw one area of a sprite and keep every other pixel."],
  "06": ["Rotate", "Turn a sprite to face 4 or 8 directions."],
  "07": ["Rotate, high quality", "Slower turnarounds with a model trained on camera angles."],
  "08": ["Object, 4 views", "Isometric, side and top-down views of one object."],
  "09": ["Walk cycle from text", "Describe a character and get a 4-direction walking sheet."],
  "09b": ["Walk cycle from image", "Your character as a 4-direction walking sheet."],
  "09c": ["Walk, attack and hurt sheet", "Your character walking, attacking and getting hurt in 4 directions."],
  "10": ["Animate", "Pick an action or describe one, and the sprite performs it."],
  "10b": ["Walk cycle", "Your side-view character walking, with clearer steps than the walk preset."],
  "11": ["Animate, seamless loop", "Animations that end exactly where they began."],
  "12": ["Seamless texture", "Pixel tiles that repeat without a seam."],
  "13": ["Autotile tileset", "Two terrains combined into 16-tile and 47-tile sets."],
  "14": ["Fix fake pixel art", "Snap blurry AI pixel art to a true grid, then reduce or swap colours."],
  "15": ["Sheet to GIF / JSON", "Slice a spritesheet and export GIF, APNG and Aseprite JSON."],
  "16": ["Animate, 8 directions", "One sprite, one action, animated facing every direction."],
  "17": ["Between two poses", "Fill in the frames between a first and a last pose."],
  "18": ["Equipment layer", "Gear for an existing animation, as a transparent layer that lines up."],
  "18b": ["Equipment layer with Gear Fit", "Slower, but better at things held in the hands. For single frames."],
  "18c": ["Equipment for a whole animation", "Adds an item to eight frames at once, as a transparent layer."],
  "19": ["Animation from text", "Describe a character or effect and its motion. No sprite needed."],
  "20": ["Animated tile", "Water, lava or grass that moves and still tiles."],
  "21": ["Recolour and upscale", "Colour ramps, palette swaps, hue shifts and Scale2x."],
  "22": ["HD art from text", "Painted or cartoon 2D art with a clean transparent background."],
  "23": ["Edit HD art", "Change outfits, props, colours or poses."],
  "24": ["Rotate HD art", "Turnarounds of painted characters."],
  "25": ["Animate HD art", "Actions for painted or cartoon characters."],
  "26": ["Textures and parallax", "Painted tiling textures and looping backgrounds."],
  "27": ["Split for rigging", "Cut a character into layered parts for Spine, DragonBones or Godot."],
  "28": ["Normal map", "Lets engine lights shade your sprite."],
  "28b": ["Normal map, AI shape", "Normal maps for painted art, using estimated 3D shape."],
  "29": ["64×64 sprite (RD Flow)", "Native pixel sprites from a long description. Needs an extra node pack."],
  "30": ["32×32 sprite (Solstice)", "Tiny native sprites in seconds. Needs an extra node pack."],
  "30b": ["AI corner tileset (Solstice)", "Two materials, 16 matching tiles. Needs an extra node pack."],
};
const toolName = (id, title) => TOOLS[wfNum(id)]?.[0] || title || id;
const MOD = /Mac|iP(hone|ad)/.test(navigator.platform) ? "⌘" : "Ctrl+";
// smooth (non-pixel) art: no pixelated rendering, no pixel zoom
const HD_TOOLS = new Set(["22", "23", "24", "25", "26", "27", "28b"]);
const isHD = id => HD_TOOLS.has(wfNum(id || ""));
const SAMPLERS = new Set(["KSampler", "KSamplerAdvanced", "SamplerCustomAdvanced",
  "RDFlow64Generate", "PixelArtSampler", "PixelArtTilesetSampler"]);
const NODE_LABELS = {
  SK_StylePreset: "Style", SK_AnimationPreset: "Animation", SK_DirectionPrompts: "Directions",
  SK_Palette: "Palette", SK_Cleanup: "Cleanup & outline", SK_BackgroundRemove: "Background removal",
  SK_PixelPerfect: "Pixel grid", SK_ToCanvas: "Model canvas", SK_ColorRamp: "Colour ramps",
  SK_PaletteSwap: "Palette swap", SK_HueShift: "Hue shift", SK_RegionMask: "Region to change",
  SK_SliceSheet: "Sheet slicing", SK_Tileset: "Tileset", SK_Stabilize: "Stabilize frames",
  ImageFromBatch: "Frame range",
  SK_HDStylePreset: "Style", SK_HDCutout: "Cutout", SK_HDCanvas: "Model canvas", SK_PartPrompts: "Parts",
  SK_PartCutout: "Part cutout", SK_PartLayout: "Part layout", ImageScale: "Size",
  SK_SpriteNormalMap: "Normal map", SK_SplitRow: "Split into sprites",
  RDFlow64Generate: "Sprites", PixelArtTilesetSampler: "Materials",
};
const EDIT_CLASSES = new Set(Object.keys(NODE_LABELS));
// PF nodes whose fields belong on the main form (the rest go under "Advanced" in AI workflows)
const MAIN_CLASSES = new Set(["SK_StylePreset", "SK_AnimationPreset", "SK_DirectionPrompts", "SK_RegionMask",
  "SK_ColorRamp", "SK_PaletteSwap", "SK_HueShift", "SK_HDStylePreset", "SK_PartPrompts", "ImageScale",
  "SK_SpriteNormalMap", "RDFlow64Generate", "PixelArtTilesetSampler"]);
const ADV_INPUTS = {
  SK_StylePreset: ["model", "long_side", "extra"],
  SK_AnimationPreset: ["background"],
  SK_DirectionPrompts: ["prompt_style", "template", "background"],
  SK_HDStylePreset: ["extra"],
  SK_PartPrompts: ["completion_template"],
};
// classes where only some literal inputs are worth a field
const ONLY_INPUTS = {
  SK_HDCutout: ["out_long_side", "margin", "soft_edges", "remove_shadow"],
  SK_HDCanvas: ["width", "height", "padding_percent", "background"],
  SK_PartCutout: ["expand_percent"],
  ImageScale: ["width", "height"],
  SK_SpriteNormalMap: ["inflate", "radius", "detail", "detail_blur", "strength", "convention", "ai_weight"],
  RDFlow64Generate: ["batch_size", "background", "palette"],
  PixelArtTilesetSampler: ["first_material", "second_material", "mode"],
};
const INPUT_LABELS = { small_in_row: "Draw small sprites as a row" };
const PROMPTISH = new Set(["subject", "custom_motion", "template", "extra", "text", "value", "character"]);
const SEED_MAX = 2 ** 31;   // random seeds: a range every model accepts (RD Flow stops at 2^31 - 1)

// ---- small helpers ---------------------------------------------------------------------------
const $ = (s, root = document) => root.querySelector(s);
const PROPS = new Set(["value", "checked", "selected", "disabled", "open", "hidden", "multiple"]);
function el(tag, props, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k === "style" && typeof v === "object") Object.assign(e.style, v);
    else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
    else if (PROPS.has(k)) e[k] = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) if (c != null && c !== false) e.append(c instanceof Node ? c : String(c));
  return e;
}
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* storage full or blocked */ } },
  del(k) { try { localStorage.removeItem(k); } catch { /* blocked */ } },
};
(function migrateStorage() {
  try {
    for (const k of Object.keys(localStorage)) {
      if (!k.startsWith("pf.")) continue;
      const nk = "sk." + k.slice(3);
      if (localStorage.getItem(nk) == null) {
        let v = localStorage.getItem(k);
        if (k === "pf.presets" || k === "pf.looks") v = v.replace(/"PF_/g, '"SK_');
        localStorage.setItem(nk, v);
      }
      localStorage.removeItem(k);
    }
  } catch { /* storage blocked: nothing to migrate */ }
})();
const humanize = s => { s = String(s).replace(/_/g, " ").trim(); return s.charAt(0).toUpperCase() + s.slice(1); };
const wfNum = id => id.split("_")[0];
const fmtTime = ms => {
  const s = Math.max(0, Math.round(ms / 1000));
  return s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`
    : `${Math.floor(s / 3600)}h${String(Math.floor(s / 60) % 60).padStart(2, "0")}`;
};
const fmtDur = ms => ms < 60000 ? `${(ms / 1000).toFixed(1)} s` : fmtTime(ms);
const byNumericId = (a, b) => (parseInt(a, 10) - parseInt(b, 10)) || String(a).localeCompare(String(b));
// node classes were renamed PF_* -> SK_*; the old IDs remain as aliases, so treat both as one
const canon = cls => String(cls).replace(/^PF_/, "SK_");
const isLink = v => Array.isArray(v) && v.length === 2 && typeof v[1] === "number";
const viewUrl = (filename, subfolder = "", type = "output") =>
  "/view?" + new URLSearchParams({ filename, subfolder, type });
function splitPath(p) { const i = p.lastIndexOf("/"); return i < 0 ? ["", p] : [p.slice(0, i), p.slice(i + 1)]; }
const randSeed = () => Math.floor(Math.random() * SEED_MAX);
function sessionId() {
  try {
    let id = sessionStorage.getItem("sk.client");
    if (!id) { id = crypto.randomUUID().replace(/-/g, ""); sessionStorage.setItem("sk.client", id); }
    return id;
  } catch { return Math.random().toString(16).slice(2) + Date.now().toString(16); }
}
const CLIENT_ID = sessionId();

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}
async function postJSON(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  let data = null;
  try { data = await r.json(); } catch { /* empty body */ }
  return { ok: r.ok, status: r.status, data };
}

// ---- app state -------------------------------------------------------------------------------
const state = {
  workflows: [],          // from /sk/workflows
  graphs: {},             // id -> api graph (latest fetched)
  wf: null,               // { id, meta, api, model }
  jobs: store.get("sk.jobs", []),
  sel: null,              // { pid, key } the history item on the stage
  view: "result",         // "input" | "result"
  inputIndex: 0,
  online: undefined,      // is ComfyUI answering
  pendingImage: null,     // { name, layout } for the next workflow's first LoadImage (next steps)
  pendingValues: null,    // { input: value } for the next form (starter ideas)
  queueRemaining: null,
  activeDrop: null,
};
const objInfo = {}, LORA_LIST = "LoraLoaderModelOnly";

async function loadObjInfo(classes, force = []) {
  if (classes.includes("SK_StyleLora")) classes = [...classes, LORA_LIST];
  // null = ComfyUI does not have this node; a failed request is not cached, so it is asked again later
  const fetchInfo = async c => { try { return (await getJSON("/object_info/" + encodeURIComponent(c)))[c] || null; } catch { return undefined; } };
  await Promise.all([...new Set(classes)].filter(c => !(c in objInfo) || force.includes(c)).map(async c => {
    // a server still on the other prefix knows the node under its alias
    let info = await fetchInfo(c);
    if (!info && /^(SK|PF)_/.test(c)) info = await fetchInfo(c.replace(/^(SK|PF)_/, m => (m === "SK_" ? "PF_" : "SK_")));
    if (info === undefined) return;
    objInfo[c] = info;
    if (info) objInfo[canon(c)] = info;
  }));
}
function inputSpec(cls, name) {
  const inp = objInfo[cls]?.input;
  return inp?.required?.[name] || inp?.optional?.[name] || null;
}
function normSpec(spec, value) {
  if (!spec) {
    if (typeof value === "boolean") return { type: "BOOLEAN", opts: {} };
    if (typeof value === "number") return { type: Number.isInteger(value) ? "INT" : "FLOAT", opts: {} };
    return { type: "STRING", opts: { multiline: String(value).length > 60 } };
  }
  const [t, o = {}] = spec;
  if (Array.isArray(t)) return { type: "COMBO", options: t, opts: o };
  if (t === "COMBO") return { type: "COMBO", options: o.options || [], opts: o };
  return { type: t, opts: o };
}

// ---- graph analysis: which inputs become form fields ------------------------------------------
function ancestorClasses(api, nid, seen = new Set()) {
  const out = new Set();
  for (const v of Object.values(api[nid]?.inputs || {})) {
    if (!isLink(v) || seen.has(v[0])) continue;
    seen.add(v[0]);
    const src = api[v[0]];
    if (!src) continue;
    out.add(src.class_type);
    for (const c of ancestorClasses(api, v[0], seen)) out.add(c);
  }
  return out;
}

function nodeLabel(api, nid) {
  const n = api[nid];
  const title = n._meta?.title;
  if (title && title !== n.class_type) return title;
  if (canon(n.class_type) === "SK_SavePixelArt" && typeof n.inputs.filename_prefix === "string")
    return humanize(n.inputs.filename_prefix.split("/").pop());
  if (canon(n.class_type) === "SK_SaveParts" && typeof n.inputs.folder === "string")
    return `Rig parts: ${n.inputs.folder.split("/").pop()}`;
  return NODE_LABELS[canon(n.class_type)] || objInfo[n.class_type]?.display_name || n.class_type;
}

function describe(api) {
  const classes = Object.values(api).map(n => canon(n.class_type));
  const noAI = !classes.some(c => SAMPLERS.has(c));
  const unets = Object.values(api).map(n => String(n.inputs.unet_name || "")).join(" ").toLowerCase();
  const models = [];
  if (unets.includes("z_image")) models.push("Z-Image Turbo");
  if (unets.includes("flux")) models.push("FLUX.2 klein");
  if (unets.includes("qwen")) models.push("Qwen-Image-Edit");
  if (unets.includes("wan")) models.push("Wan 2.2");
  if (unets.includes("anima")) models.push("Anima Turbo");
  if (classes.includes("RDFlow64Generate")) models.push("RD Flow 64");
  if (classes.some(c => c.startsWith("PixelArt"))) models.push("Solstice 62M");
  const video = classes.some(c => c.startsWith("Wan"));
  const eta = noAI ? "~2 s" : video && classes.includes("SK_DirectionPrompts") ? "~40 min"
    : video ? "~7–10 min"
    : classes.includes("SK_FramesToGrid") ? "~3–6 min per 8 frames"
    : unets.includes("qwen") && classes.includes("SK_BatchToList") ? "~4–5 min per frame" : "~15–120 s";
  return { noAI, models, eta };
}

function buildModel(api) {
  const { noAI } = describe(api);
  const ids = Object.keys(api).sort(byNumericId);
  const images = [], prompts = [], settings = [], mainNodes = [], advNodes = [];
  const seeds = [], fps = [];
  const labelCount = {};
  const nodes = {};
  for (const nid of ids) {
    const n = api[nid], cls = canon(n.class_type), title = n._meta?.title || n.class_type;
    const literal = Object.entries(n.inputs).filter(([k, v]) => !isLink(v) && (!ONLY_INPUTS[cls] || ONLY_INPUTS[cls].includes(k)));
    const field = (input, value, extra = {}) => ({ key: `${nid}.${input}`, nid, cls, input, value, ...extra });

    for (const [k, v] of Object.entries(n.inputs))
      if ((k === "seed" || k === "noise_seed") && !cls.startsWith("SK_") && typeof v === "number") seeds.push({ nid, input: k, value: v });

    if (cls === "LoadImage") { images.push(field("image", n.inputs.image, { label: title === "LoadImage" ? "Image" : title, kind: "image" })); continue; }
    if (cls === "CLIPTextEncode" && typeof n.inputs.text === "string") {
      const f = field("text", n.inputs.text, { label: title, kind: "prompt" });
      if (/negative/i.test(title)) advNodes.push({ nid, label: title, cls, fields: [f] });
      else prompts.push(f);
      continue;
    }
    if (cls === "PrimitiveStringMultiline" || cls === "PrimitiveString") {
      if (typeof n.inputs.value === "string") prompts.push(field("value", n.inputs.value, { label: title, kind: cls === "PrimitiveString" ? "line" : "prompt" }));
      continue;
    }
    if (cls === "PrimitiveInt") {
      if (typeof n.inputs.value === "number") settings.push(field("value", n.inputs.value, { label: title }));
      continue;
    }
    if (cls === "SK_SavePixelArt") {
      if (n.inputs.as_animation === true && typeof n.inputs.fps === "number") fps.push({ nid, value: n.inputs.fps });
      continue;
    }
    if (!EDIT_CLASSES.has(cls) || !literal.length) continue;
    const fromUserImage = ancestorClasses(api, nid).has("LoadImage");
    if (cls === "ImageFromBatch" && !(fromUserImage && noAI)) continue;
    if (cls === "ImageScale" && title === n.class_type) continue;
    if (cls === "SK_Stabilize" && !fromUserImage) continue;
    const label = nodeLabel(api, nid);
    labelCount[label] = (labelCount[label] || 0) + 1;
    const node = { nid, cls, label, fields: literal.map(([k, v]) => field(k, v, { label: INPUT_LABELS[k] || humanize(k) })) };
    nodes[nid] = node;
    const isMain = noAI || MAIN_CLASSES.has(cls) || (cls === "SK_SliceSheet" && fromUserImage);
    if (isMain) {
      const adv = ADV_INPUTS[cls] || [];
      const mainFields = node.fields.filter(f => !adv.includes(f.input));
      const advFields = node.fields.filter(f => adv.includes(f.input));
      if (mainFields.length) mainNodes.push({ ...node, fields: mainFields });
      if (advFields.length) advNodes.push({ ...node, fields: advFields, label: node.label + " — more" });
    } else advNodes.push(node);
  }
  // disambiguate identical labels: by the node's style ("Style · texture …") or a number ("Palette (2)")
  const seen = {};
  for (const node of [...mainNodes, ...advNodes]) {
    const more = node.label.endsWith(" — more");
    const base = node.label.replace(/ — more$/, "");
    if (labelCount[base] <= 1) continue;
    const style = api[node.nid].inputs.style;
    if (typeof style === "string") { node.label = `${base} · ${style}${more ? " — more" : ""}`; continue; }
    if (more) continue;
    seen[base] = (seen[base] || 0) + 1;
    if (seen[base] > 1) node.label = `${base} (${seen[base]})`;
  }
  return { images, prompts, settings, mainNodes, advNodes, seeds, fps, noAI };
}

// ---- field widgets ---------------------------------------------------------------------------
const HEX_RE = /#[0-9a-f]{6}\b/gi;

function fieldWidget(f, onChange) {
  const spec = normSpec(inputSpec(f.cls, f.input), f.value);
  const o = spec.opts || {};
  const id = `f-${f.nid}-${f.input}`;
  const tip = o.tooltip ? el("span", { class: "tip", title: o.tooltip, text: "ⓘ" }) : null;
  const label = el("label", { for: id, title: o.tooltip || null }, el("span", { text: f.label }), tip);
  let input, get, set, wide = false, extra = null;

  if (spec.type === "COMBO") {
    const opts = spec.options.slice();
    wide = opts.some(v => String(v).length > 18);
    if (!opts.includes(f.value)) opts.unshift(f.value);
    input = el("select", { id }, opts.map(v => el("option", { value: String(v), text: String(v) + (spec.options.includes(v) ? "" : " (not installed)") })));
    get = () => { const v = input.value; return spec.options.find(x => String(x) === v) ?? v; };
    set = v => { if ([...input.options].some(o => o.value === String(v))) input.value = String(v); };
  } else if (spec.type === "BOOLEAN") {
    input = el("input", { id, type: "checkbox" });
    const lab = el("label", { class: "switch", for: id }, input, el("span", { text: f.label }), tip);
    get = () => input.checked;
    set = v => { input.checked = !!v; };
    set(f.value);
    input.addEventListener("change", onChange);
    return { elem: el("div", { class: "field" }, lab), get, set, wide: false };
  } else if (spec.type === "INT" || spec.type === "FLOAT") {
    const isInt = spec.type === "INT";
    const min = Number.isFinite(o.min) && Math.abs(o.min) < 1e15 ? o.min : null;
    const max = Number.isFinite(o.max) && Math.abs(o.max) < 1e15 ? o.max : null;
    const step = o.step ?? (isInt ? 1 : 0.01);
    const snap4 = /4n\s*\+\s*1/.test(f.label);
    const norm = v => {
      let x = Number(v);
      if (!Number.isFinite(x)) x = f.value;
      if (isInt) x = Math.round(x);
      if (snap4) x = Math.max(1, Math.round((x - 1) / 4) * 4 + 1);
      if (min != null) x = Math.max(min, x);
      if (max != null) x = Math.min(max, x);
      return isInt ? x : Math.round(x * 1e6) / 1e6;
    };
    const num = el("input", { id, type: "number", step: "any", inputmode: isInt ? "numeric" : "decimal" });
    if (min != null) num.min = min;
    if (max != null) num.max = max;
    if (min != null && max != null && max - min <= 4096 && !snap4) {
      const range = el("input", { type: "range", min, max, step, "aria-label": f.label });
      range.addEventListener("input", () => { num.value = range.value; onChange(); });
      num.classList.add("num-sm");
      num.addEventListener("change", () => { num.value = norm(num.value); range.value = num.value; onChange(); });
      input = el("div", { class: "row" }, range, num);
      set = v => { num.value = norm(v); range.value = num.value; };
    } else {
      num.addEventListener("change", () => { num.value = norm(num.value); onChange(); });
      input = num;
      set = v => { num.value = norm(v); };
    }
    get = () => norm(num.value);
    if (snap4) extra = el("div", { class: "hint", text: "Rounded to 4n+1 (e.g. 17, 33, 49, 81)." });
    set(f.value);
    return { elem: el("div", { class: "field" }, label, input, extra), get, set, wide: false };
  } else {
    // STRING
    const multiline = o.multiline || f.kind === "prompt" || String(f.value).length > 60 || String(f.value).includes("\n");
    const isColor = /colou?r$/.test(f.input) && /^#[0-9a-f]{6}$/i.test(String(f.value));
    const isHexList = /colou?rs$/.test(f.input);
    if (isColor) {
      const txt = el("input", { id, type: "text", spellcheck: "false" });
      const pick = el("input", { type: "color", "aria-label": f.label + " picker" });
      pick.addEventListener("input", () => { txt.value = pick.value; onChange(); });
      txt.addEventListener("input", () => { if (/^#[0-9a-f]{6}$/i.test(txt.value)) pick.value = txt.value; onChange(); });
      input = el("div", { class: "row" }, pick, txt);
      get = () => txt.value;
      set = v => { txt.value = v; if (/^#[0-9a-f]{6}$/i.test(v)) pick.value = v; };
    } else {
      input = multiline
        ? el("textarea", { id, rows: f.kind === "prompt" || PROMPTISH.has(f.input) ? 4 : 2, class: f.kind === "prompt" || f.input === "subject" ? "prompt" : null, spellcheck: "true" })
        : el("input", { id, type: "text", spellcheck: isHexList ? "false" : "true" });
      wide = true;
      get = () => input.value;
      set = v => { input.value = v; };
      if (isHexList) {
        const sw = el("div", { class: "swatches" });
        const paint = () => sw.replaceChildren(...(input.value.match(HEX_RE) || []).map(c => el("span", { style: { background: c }, title: c })));
        input.addEventListener("input", paint);
        extra = sw;
        set = v => { input.value = v; paint(); };
      }
    }
    if (isColor) wide = false;
    input.addEventListener("input", onChange);
  }
  if (spec.type === "COMBO") input.addEventListener("change", onChange);
  set(f.value);
  return { elem: el("div", { class: "field" + (wide ? " wide" : "") }, label, input, extra), get, set, wide };
}

function imageWidget(f, onChange) {
  let value = f.value, pending = null;
  const thumb = el("img", { alt: "", draggable: "false" });
  const name = el("b");
  const status = el("span");
  const picker = el("select", { "aria-label": `Pick an existing input for ${f.label}` });
  const file = el("input", { type: "file", accept: "image/*", hidden: true });
  const fillPicker = () => {
    const opts = (inputSpec("LoadImage", "image")?.[0] || []).slice();
    if (Array.isArray(opts) && !opts.includes(value)) opts.unshift(value);
    picker.replaceChildren(el("option", { value: "", text: "…or pick an uploaded image" }),
      ...(Array.isArray(opts) ? opts : []).map(o => el("option", { value: o, text: o })));
    picker.value = value;
  };
  const show = () => {
    const [sub, fn] = splitPath(value);
    thumb.src = viewUrl(fn, sub, "input");
    name.textContent = fn;
    fillPicker();
  };
  const drop = el("div", { class: "drop", tabindex: "0", role: "button", "aria-label": `${f.label}: click, drop or paste an image` },
    el("div", { class: "thumb" }, thumb),
    el("div", { class: "meta" }, name, el("span", { text: "Click, drop or paste an image" }), " ", status, picker),
    file);
  thumb.addEventListener("load", () => { status.textContent = `· ${thumb.naturalWidth}×${thumb.naturalHeight}`; });
  thumb.addEventListener("error", () => { status.textContent = "· not found in ComfyUI's input folder"; });
  const accept = blob => {
    if (!blob || !/^image\//.test(blob.type)) return;
    drop.classList.add("uploading");
    status.textContent = "· uploading…";
    pending = uploadBlob(blob, blob.name || "pasted.png").then(n => {
      value = n; show(); onChange();
      loadObjInfo(["LoadImage"], ["LoadImage"]).then(fillPicker);
    }).catch(e => { status.textContent = "· " + e.message; }).finally(() => { drop.classList.remove("uploading"); pending = null; });
  };
  drop.addEventListener("click", e => { if (e.target !== picker && !picker.contains(e.target)) file.click(); });
  drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
  drop.addEventListener("focus", () => { state.activeDrop = accept; });
  drop.addEventListener("pointerenter", () => { state.activeDrop = accept; });
  drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); accept(e.dataTransfer.files[0]); });
  file.addEventListener("change", () => { accept(file.files[0]); file.value = ""; });
  picker.addEventListener("change", () => { if (picker.value) { value = picker.value; show(); onChange(); } });
  show();
  return {
    elem: el("div", { class: "field wide" }, el("div", { class: "label", text: f.label }), drop),
    get: () => value, set: v => { value = v; show(); },
    accept, wait: () => pending, wide: true,
  };
}

async function uploadBlob(blob, name) {
  const buf = await blob.arrayBuffer();
  let tag;
  try {
    const d = new Uint8Array(await crypto.subtle.digest("SHA-1", buf));
    tag = [...d.slice(0, 4)].map(b => b.toString(16).padStart(2, "0")).join("");
  } catch { tag = Date.now().toString(36); }
  const ext = ((name.match(/\.(png|jpe?g|webp|gif|bmp)$/i) || [".png"])[0]).toLowerCase();
  const base = name.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9_-]+/g, "_").slice(0, 40) || "image";
  const fname = `sk_${tag}_${base}${ext}`;
  const fd = new FormData();
  fd.append("image", new File([buf], fname, { type: blob.type || "image/png" }));
  fd.append("overwrite", "true");
  const r = await fetch("/upload/image", { method: "POST", body: fd });
  if (!r.ok) throw new Error(`upload failed (HTTP ${r.status})`);
  const j = await r.json();
  return j.subfolder ? `${j.subfolder}/${j.name}` : j.name;
}

// ---- sidebar ---------------------------------------------------------------------------------
function renderNav() {
  const q = $("#wf-search").value.trim().toLowerCase();
  const byNum = Object.fromEntries(state.workflows.map(w => [wfNum(w.id), w]));
  const used = new Set();
  const groups = GROUPS.map(([name, nums]) => [name, nums.map(n => byNum[n]).filter(Boolean)]);
  groups.forEach(([, ws]) => ws.forEach(w => used.add(w.id)));
  const rest = state.workflows.filter(w => !used.has(w.id));
  if (rest.length) groups.push(["Other", rest]);
  const busy = new Set(state.jobs.filter(j => j.status === "queued" || j.status === "running").map(j => j.wf));
  const nav = $("#wf-nav");
  nav.replaceChildren(...groups.map(([name, ws]) => {
    const items = ws.filter(w => !q || `${wfNum(w.id)} ${(TOOLS[wfNum(w.id)] || []).join(" ")} ${w.title} ${w.description} ${name}`.toLowerCase().includes(q));
    if (!items.length) return null;
    return el("div", { class: "nav-group" }, el("h3", { text: name }), items.map(w => el("button", {
      type: "button", class: "nav-item", title: `${wfNum(w.id)} · ${w.title}`, "aria-current": state.wf?.id === w.id ? "true" : null,
      onclick: () => { location.hash = "#/" + w.id; toggleTools(false); },
    }, el("span", { class: "t", text: toolName(w.id, w.title) }),
    busy.has(w.id) ? el("span", { class: "busy", title: "Running" }) : el("span", { class: "num", text: wfNum(w.id) }))));
  }).filter(Boolean));
}

// ---- workflow form ---------------------------------------------------------------------------
let saveTimer = null;
function formState() { return store.get("sk.form." + state.wf.id, {}); }
function saveForm() {
  state.wf?.onSaved?.();
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    const w = state.wf;
    if (!w) return;
    const values = {};
    for (const f of w.widgets) values[f.key] = f.get();
    store.set("sk.form." + w.id, { values, seed: w.seed.get(), seedRandom: w.seed.random(), fps: w.fps?.get() });
  }, 300);
}

async function selectWorkflow(id, overrides = null) {
  const meta = state.workflows.find(w => w.id === id) || state.workflows[0];
  if (!meta) return;
  let api;
  try { api = await getJSON("/sk/workflow/" + encodeURIComponent(meta.id)); }
  catch (e) { $("#wf-fields").replaceChildren(el("p", { class: "run-status err", text: "Could not load workflow: " + e.message })); return; }
  state.graphs[meta.id] = api;
  await loadObjInfo([...Object.values(api).map(n => n.class_type), "LoadImage"]);
  const model = buildModel(api);
  state.wf = { id: meta.id, meta, api, model, widgets: [] };
  renderNav();
  renderForm(overrides);
  $(".editor").scrollTop = 0;
  // a tool that starts from a picture shows that picture; the others keep the last result in view
  state.inputIndex = 0;
  state.view = inputWidgets().length ? "input" : "result";
  shown = "";
  refreshStage();
}

function renderForm(overrides) {
  const w = state.wf, m = w.model, d = describe(w.api);
  const saved = overrides || formState();
  const vals = saved.values || {};
  w.widgets = [];
  const add = (f, widget) => {
    if (f.key in vals) { try { widget.set(vals[f.key]); } catch { /* stale value */ } }
    w.widgets.push(Object.assign(widget, { key: f.key, nid: f.nid, input: f.input, field: f }));
    return widget.elem;
  };
  const onChange = () => { saveForm(); formChanged(); };
  const fieldsGrid = fields => {
    const grid = el("div", { class: "grid2" });
    for (const f of fields) {
      if (f.input === "art_width") grid.append(sizeChips(f.nid, onChange));
      grid.append(add(f, fieldWidget(f, onChange)));
    }
    return grid;
  };

  $("#wf-head").replaceChildren(
    el("h2", { text: toolName(w.id, w.meta.title) }),
    el("p", { text: TOOLS[wfNum(w.id)]?.[1] || w.meta.description || "" }),
    el("div", { class: "chips" },
      el("span", { class: "chip" + (d.noAI ? "" : " ai"), text: d.noAI ? "No models needed" : d.models.join(" + ") || "AI" }),
      etaChip(w.id, d.eta),
      el("span", { class: "chip", title: `Workflow file: ${w.id}`, text: `Workflow ${wfNum(w.id)}` })));
  const need = requirements(w.api);
  if (need) $("#wf-head").append(need);
  const looks = lookPresets([...m.mainNodes, ...m.advNodes]);
  if (looks.btn) $("#wf-head").append(el("div", { class: "preset-head look-head" }, looks.btn), looks.panel);

  const parts = [];
  if (m.images.length) parts.push(el("fieldset", {}, el("legend", { text: m.images.length > 1 ? "Images" : "Image" }),
    m.images.map((f, i) => add(f, imageWidget(f, () => { saveForm(); state.view = "input"; state.inputIndex = i; refreshStage(); })))));
  if (m.prompts.length) parts.push(el("fieldset", {}, el("legend", { text: "Prompt" }), fieldsGrid(m.prompts)));
  // one preset menu per node (a node split into "X" and "X — more" gets it on its first section)
  const withPresets = new Set();
  const presetUI = node => {
    if (withPresets.has(node.nid)) return { btn: null, panel: null };
    withPresets.add(node.nid);
    return sectionPresets(node);
  };
  for (const node of m.mainNodes) {
    const ui = presetUI(node);
    parts.push(el("fieldset", {}, el("legend", {}, el("span", { text: node.label }), ui.btn), ui.panel, fieldsGrid(node.fields)));
  }

  // settings: primitive ints, seed, fps
  const settings = el("fieldset", {}, el("legend", { text: "Settings" }));
  if (m.settings.length) settings.append(fieldsGrid(m.settings));
  w.seed = seedWidget(m, saved, onChange);
  if (w.seed.elem) settings.append(w.seed.elem);
  w.fps = null;
  if (m.fps.length) {
    const f = { key: "__fps", nid: m.fps[0].nid, cls: "SK_SavePixelArt", input: "fps", value: m.fps[0].value, label: "Animation FPS" };
    w.fps = fieldWidget(f, onChange);
    if (saved.fps != null) w.fps.set(saved.fps);
    (m.noAI ? settings : null)?.append(w.fps.elem);
  }
  if (settings.children.length > 1) parts.push(settings);

  const advNodes = m.advNodes.slice();
  if (m.advNodes.length || (w.fps && !m.noAI)) {
    const body = el("div", { class: "adv-body" });
    if (w.fps && !m.noAI) body.append(el("details", { class: "node" }, el("summary", { text: "Output" }), w.fps.elem));
    for (const node of advNodes) {
      const ui = presetUI(node);
      body.append(el("details", { class: "node" },
        el("summary", {}, node.label, el("span", { class: "cls", text: objInfo[node.cls]?.display_name || node.cls })),
        ui.btn ? el("div", { class: "preset-head" }, ui.btn) : null, ui.panel,
        fieldsGrid(node.fields)));
    }
    const count = advNodes.reduce((a, n) => a + n.fields.length, 0) + (w.fps && !m.noAI ? 1 : 0);
    parts.push(el("details", { class: "adv" }, el("summary", { text: `Advanced settings (${count})` }), body));
  }
  if (!parts.length) parts.push(el("p", { class: "hint", text: "This workflow has no editable inputs." }));
  $("#wf-fields").replaceChildren(...parts);
  $("#wf-fields").classList.toggle("hd", isHD(w.id));
  $("#run-label").textContent = d.noAI ? "Run" : "Generate";
  $("#count-wrap").hidden = !m.seeds.length;
  setStatus("");

  if (state.pendingImage) {
    const img = w.widgets.find(x => x.field.kind === "image"), { name, layout } = state.pendingImage;
    if (img) img.set(name);
    for (const x of w.widgets) if (layout && x.field.cls === "SK_SliceSheet" && x.input in layout) x.set(layout[x.input]);
    state.pendingImage = null;
    saveForm();
  }
  if (state.pendingValues) {
    for (const x of w.widgets) if (x.input in state.pendingValues) x.set(state.pendingValues[x.input]);
    state.pendingValues = null;
    saveForm();
  }
}

/** Common sprite sizes as one click; the width and height fields below stay for anything else. */
function sizeChips(nid, onChange) {
  const field = n => state.wf.widgets.find(x => x.nid === nid && x.input === n);
  const box = el("div", { class: "field wide size-chips", role: "group", "aria-label": "Sprite size" });
  const paint = () => {
    const w = field("art_width")?.get(), h = field("art_height")?.get();
    for (const b of box.children) b.setAttribute("aria-pressed", String(w === h && w === Number(b.value)));
  };
  box.append(...[0, 16, 32, 48, 64, 96, 128].map(v => el("button", {
    type: "button", class: "small", value: v, title: v ? `${v}×${v} pixels` : "The size that suits the chosen style", text: v || "Auto",
    onclick: () => { field("art_width")?.set(v); field("art_height")?.set(v); onChange(); },
  })));
  state.wf.onSaved = paint;
  queueMicrotask(paint);
  return box;
}

/** Your own average once there is one, the README's measurements until then. */
function etaChip(id, eta) {
  const mine = state.jobs.filter(j => j.wf === id && j.status === "success" && j.started && j.finished).slice(0, 5);
  if (!mine.length) return el("span", { class: "chip", title: "Measured on an Apple M5 Pro; yours will differ", text: eta });
  const ms = mine.reduce((a, j) => a + j.finished - j.started, 0) / mine.length;
  return el("span", { class: "chip", title: `Average of your last ${plural(mine.length, "run")}`, text: `about ${ms < 1000 ? "1 s" : fmtTime(ms)}` });
}

// ---- presets: section settings reusable in every tool that has the same section type -------------
// Stored per node class ("sk.presets"), and "looks" that bundle several sections ("sk.looks").
// not part of a preset: the character itself, and the model a tool is built around
const PRESET_SKIP = new Set(["subject", "character", "model"]);
// inputs a preset leaves alone while the graph wires the node to a reference (palette locks, edit round-trips)
const KEEP_WHEN_LINKED = { SK_Palette: ["palette_image", ["source", "colors"]], SK_PixelPerfect: ["reference", ["mode"]] };
const SUBJECT_TIP = "Subject wording that worked: ask for the character from image 1 drawn exactly like the sprite in image 2, "
  + "with the same small size, super-deformed proportions (big head about one third of the body height, short legs), "
  + "thick dark outlines, saturated cel shading and pixel density, then list the outfit details to keep.";
const BUILTIN_PRESETS = {
  SK_StylePreset: [
    { name: "FFBE-style chibi 96×120 (tested)", values: { style: "HD-2D character (Octopath-like)", art_width: 96, art_height: 120, colors: 40, background: "auto" },
      note: "Tested in 03 with a style reference sprite. " + SUBJECT_TIP },
    { name: "GBA chibi 32×32", values: { style: "character (front, RPG)", art_width: 32, art_height: 32, colors: 15, background: "auto",
      extra: "Game Boy Advance era JRPG sprite, vibrant saturated colors, clean dark outlines, soft cel shading" } },
    { name: "FFT-style unit 32×48", values: { style: "HD-2D character (Octopath-like)", art_width: 32, art_height: 48, colors: 15, background: "auto",
      extra: "tactics RPG unit sprite, isometric three-quarter view, muted earthy desaturated palette, soft painterly shading, thin dark brown outlines" } },
    { name: "HD anime JRPG 80×112", values: { style: "high-detail modern (indie)", art_width: 80, art_height: 112, colors: 48, background: "white",
      extra: "anime JRPG tactics unit sprite, full body, three-quarter front view, about 4 heads tall, crisp dark outlines, cel shading with soft highlights, battle-ready stance, centered" } },
  ],
  SK_PixelPerfect: [
    { name: "Detailed (64 colour clusters)", values: { method: "dominant", pre_colors: 64 } },
    { name: "Smooth shading (median)", values: { method: "median", pre_colors: 48 } },
  ],
  SK_Palette: [
    { name: "Clean, no dither", values: { dither: "none", shared_palette: true } },
    { name: "Rich 48 colours", values: { source: "auto", colors: 48, dither: "none" } },
    { name: "PICO-8", values: { source: "preset", preset: "PICO-8", colors: 16, dither: "none" } },
    { name: "Game Boy + Bayer", values: { source: "preset", preset: "Game Boy (DMG)", colors: 4, dither: "bayer-4", dither_strength: 0.4 } },
  ],
  SK_BackgroundRemove: [
    { name: "Clear enclosed gaps (global key, tested)", values: { mode: "global_key", tolerance: 0.06 },
      note: "Tested in 04: removes backdrop pockets (inside a staff ring, between arm and body) and keeps the outlines. "
        + "Anything painted in exactly the backdrop colour is removed too." },
  ],
  SK_Cleanup: [
    { name: "Keep detail", values: { speck_size: 2, max_contrast: 0.12, outline: "none" } },
    { name: "Soft auto outline", values: { outline: "outer_auto", outline_diagonal: false, darken: 0.45 } },
    { name: "Dark outline", values: { outline: "outer_color", outline_color: "#140c1c", outline_diagonal: false } },
    { name: "Heavy despeckle", values: { speck_size: 4, max_contrast: 0.2 } },
  ],
};
const BUILTIN_LOOKS = [
  { name: "FFBE-style chibi sprite (tested)", note: "Style 96×120, 40 colours, 64 colour clusters, speck size 2, no outline, no dither. " + SUBJECT_TIP,
    sections: { SK_StylePreset: BUILTIN_PRESETS.SK_StylePreset[0].values, SK_PixelPerfect: { method: "dominant", pre_colors: 64 },
      SK_Cleanup: { speck_size: 2, max_contrast: 0.12, outline: "none" }, SK_Palette: { dither: "none" } } },
];

const sectionName = node => node.label.replace(/ — more$/, "");
const typeName = cls => NODE_LABELS[cls] || objInfo[cls]?.display_name || cls;
function nodeValues(nid) {
  const v = {};
  for (const x of state.wf.widgets) if (x.nid === nid && !PRESET_SKIP.has(x.input)) v[x.input] = x.get();
  return v;
}
function applyToNode(nid, values) {
  const n = state.wf.api[nid];
  const [link, guarded] = KEEP_WHEN_LINKED[canon(n.class_type)] || [null, []];
  const locked = !!link && isLink(n.inputs[link]);
  let applied = 0, kept = 0;
  for (const x of state.wf.widgets) {
    if (x.nid !== nid || PRESET_SKIP.has(x.input) || !(x.input in values)) continue;
    if (locked && guarded.includes(x.input)) { kept++; continue; }
    x.set(values[x.input]);
    applied++;
  }
  return { applied, kept };
}
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;

function presetPanel(opts) {
  const panel = el("div", { class: "preset-panel", hidden: true });
  const btn = el("button", { type: "button", class: "small ghost preset-btn", "aria-expanded": "false" });
  const paint = () => {
    const items = opts.items();
    btn.textContent = `${opts.label} (${items.length}) ▾`;
    if (panel.hidden) return;
    const nameIn = el("input", { type: "text", placeholder: "Name for the current settings", "aria-label": `${opts.label} name`, maxlength: 60 });
    const save = () => {
      const name = nameIn.value.trim();
      if (!name) { nameIn.focus(); return; }
      opts.save(name);
      paint();
    };
    nameIn.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); save(); } });
    panel.replaceChildren(...[
      items.length ? el("ul", { class: "preset-list" }, items.map(it => el("li", { title: it.note || "" },
        el("span", { class: "pname" }, it.name, it.builtin ? el("span", { class: "tag", text: "built-in" }) : null,
          it.note ? el("span", { class: "pnote", text: it.note }) : null),
        el("button", { type: "button", class: "small", text: "Apply", onclick: () => opts.apply(it) }),
        it.builtin ? null : el("button", {
          type: "button", class: "small ghost", text: "✕", title: "Delete", "aria-label": `Delete ${it.name}`,
          onclick: () => { opts.remove(it.name); paint(); },
        })))) : null,
      el("p", { class: "hint", text: opts.hint }),
      el("div", { class: "row" }, nameIn, el("button", { type: "button", class: "small", text: "Save current", onclick: save })),
    ].filter(Boolean));
  };
  btn.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    btn.setAttribute("aria-expanded", String(!panel.hidden));
    paint();
  });
  paint();
  return { btn, panel };
}

function sectionPresets(node) {
  const cls = node.cls, label = sectionName(node);
  return presetPanel({
    label: "Presets",
    hint: `Saves this section (not the subject or model). Use it in any tool with a ${typeName(cls)} section.`,
    items: () => [...(BUILTIN_PRESETS[cls] || []).map(p => ({ ...p, builtin: true })),
      ...Object.entries(store.get("sk.presets", {})[cls] || {}).sort(([a], [b]) => a.localeCompare(b))
        .map(([name, p]) => ({ name, values: p.values, note: p.from ? `saved in ${p.from}` : "" }))],
    apply: it => {
      const r = applyToNode(node.nid, it.values);
      saveForm();
      setStatus(`Applied "${it.name}" to ${label}: ${plural(r.applied, "setting")}`
        + (r.kept ? `, kept ${plural(r.kept, "setting")} that this tool wires to its reference image` : "") + ".");
    },
    save: name => {
      const all = store.get("sk.presets", {});
      (all[cls] ??= {})[name] = { values: nodeValues(node.nid), from: state.wf.id, saved: Date.now() };
      store.set("sk.presets", all);
      setStatus(`Saved preset "${name}" for ${typeName(cls)} sections.`);
    },
    remove: name => {
      const all = store.get("sk.presets", {});
      if (all[cls]) { delete all[cls][name]; if (!Object.keys(all[cls]).length) delete all[cls]; }
      store.set("sk.presets", all);
    },
  });
}

function lookPresets(nodes) {
  const byNid = new Map(nodes.map(n => [n.nid, n]));
  if (!byNid.size) return { btn: null, panel: null };
  return presetPanel({
    label: "Looks",
    hint: "A look applies several sections at once (style, pixel grid, palette, cleanup…) to every matching section of this tool.",
    items: () => [...BUILTIN_LOOKS.map(l => ({ ...l, builtin: true })),
      ...Object.entries(store.get("sk.looks", {})).sort(([a], [b]) => a.localeCompare(b))
        .map(([name, l]) => ({ name, sections: l.sections, note: l.from ? `saved in ${l.from}` : "" }))],
    apply: it => {
      const done = [], kept = [];
      for (const node of byNid.values()) {
        const values = it.sections[node.cls];
        if (!values) continue;
        const r = applyToNode(node.nid, values);
        if (r.applied) done.push(sectionName(node));
        if (r.kept) kept.push(sectionName(node));
      }
      saveForm();
      const missing = Object.keys(it.sections).filter(c => ![...byNid.values()].some(n => n.cls === c)).map(typeName);
      setStatus(done.length ? `Applied look "${it.name}" to ${done.join(", ")}.`
        + (kept.length ? ` Kept the reference lock in ${kept.join(", ")}.` : "")
        + (missing.length ? ` This tool has no ${missing.join(" / ")} section.` : "")
        : `This tool has none of the sections in "${it.name}".`);
    },
    save: name => {
      const sections = {};
      for (const node of byNid.values()) {
        const v = nodeValues(node.nid);
        if (Object.keys(v).length) sections[node.cls] = { ...(sections[node.cls] || {}), ...v };
      }
      const all = store.get("sk.looks", {});
      all[name] = { sections, from: state.wf.id, saved: Date.now() };
      store.set("sk.looks", all);
      setStatus(`Saved look "${name}" (${Object.keys(sections).map(typeName).join(", ")}).`);
    },
    remove: name => { const all = store.get("sk.looks", {}); delete all[name]; store.set("sk.looks", all); },
  });
}

function seedWidget(m, saved, onChange) {
  if (!m.seeds.length) return { elem: null, get: () => null, random: () => false, set() {} };
  let random = saved.seedRandom ?? true;
  const num = el("input", { id: "f-seed", type: "number", min: 0, step: 1, value: saved.seed ?? m.seeds[0].value });
  const dice = el("button", { type: "button", title: "New random seed", text: "New", onclick: () => { num.value = randSeed(); onChange(); } });
  const lock = el("button", { type: "button", class: "toggle-btn", "aria-pressed": String(!random) });
  const paint = () => {
    lock.setAttribute("aria-pressed", String(!random));
    lock.textContent = random ? "Random each run" : "Locked";
    lock.title = random ? "A new seed is drawn for every run (click to keep this seed)" : "This seed is reused (click to randomize every run)";
  };
  lock.addEventListener("click", () => { random = !random; paint(); onChange(); });
  num.addEventListener("change", onChange);
  paint();
  const elem = el("div", { class: "field" }, el("label", { for: "f-seed", text: "Seed" }),
    el("div", { class: "row seed-row" }, num, dice, lock),
    el("div", { class: "hint", text: `Applied to ${m.seeds.length} sampler seed${m.seeds.length > 1 ? "s" : ""}.` }));
  return {
    elem, random: () => random,
    get: () => Math.max(0, Math.min(2 ** 64, Math.round(Number(num.value) || 0))),
    set: v => { num.value = v; },
    setRandom: r => { random = r; paint(); },
  };
}

function setStatus(text, err = false) {
  const s = $("#run-status");
  s.textContent = text;
  s.classList.toggle("err", err);
}

// ---- running ---------------------------------------------------------------------------------
function promptError(d, graph) {
  if (!d) return "ComfyUI rejected the workflow.";
  const err = d.error || {};
  const lines = [typeof err === "string" ? err : err.message || "ComfyUI rejected the workflow."];
  if (err.details) lines.push(err.details);
  for (const [nid, ne] of Object.entries(d.node_errors || {})) {
    const t = graph[nid]?._meta?.title || ne.class_type || nid;
    for (const e of ne.errors || []) lines.push(`• ${t} (#${nid}): ${e.message}${e.details ? " — " + e.details : ""}`);
  }
  return lines.join("\n");
}

function summarize(model, values) {
  for (const f of [...model.prompts, ...model.mainNodes.flatMap(n => n.fields)]) {
    const v = values[f.key];
    if (typeof v === "string" && v.trim() && PROMPTISH.has(f.input)) return v.trim().slice(0, 160);
  }
  const img = model.images[0];
  return img ? splitPath(String(values[img.key]))[1] : "";
}

let submitting = false;
async function submit(ev) {
  ev?.preventDefault();
  const w = state.wf;
  if (!w || submitting) return;
  submitting = true;
  const btn = $("#run-btn");
  btn.disabled = true;
  const count = w.model.seeds.length ? Number($("#count").value) : 1;
  try {
    setStatus("Preparing…");
    await Promise.all(w.widgets.map(x => x.wait?.()));
    let first = null;
    for (let i = 0; i < count; i++) {
      const job = await queueOne(w, i);
      first ??= job;
      state.jobs.unshift(job);
      saveJobs();
    }
    state.sel = { pid: first.pid, key: null };
    state.view = "result";
    renderFeed();
    renderNav();
    setStatus(count > 1 ? `Queued ${count} variations.` : "Queued.");
    if (matchMedia("(max-width: 1000px)").matches) $("#workspace").scrollIntoView({ block: "start" });
    poll();
  } catch (e) {
    const need = missingFor(w.api);
    setStatus(state.online === false ? "ComfyUI is not running. Start it and try again."
      : need.nodes.length || need.models.length ? "This tool still needs the downloads listed at the top." : e.message, true);
    renderFeed();
  } finally {
    submitting = false;
    btn.disabled = false;
  }
}

async function queueOne(w, i) {
  const graph = structuredClone(w.api);
  const values = {};
  for (const x of w.widgets) { const v = x.get(); graph[x.nid].inputs[x.input] = v; values[x.key] = v; }
  let seed = null;
  if (w.model.seeds.length) {
    if (w.seed.random()) w.seed.set(randSeed());
    seed = w.seed.get() + (w.seed.random() ? 0 : i);   // locked seed: count up from it
    for (const s of w.model.seeds) graph[s.nid].inputs[s.input] = seed;
  }
  if (w.fps) { const f = w.fps.get(); for (const s of w.model.fps) graph[s.nid].inputs.fps = f; }
  saveForm();
  const res = await postJSON("/prompt", { prompt: graph, client_id: CLIENT_ID });
  if (!res.ok || !res.data?.prompt_id) throw new Error(promptError(res.data, graph));
  // ComfyUI can accept a prompt but skip the outputs behind an invalid value: say so
  const skipped = Object.keys(res.data.node_errors || {}).length ? "Some outputs were skipped." + promptError({ error: " ", node_errors: res.data.node_errors }, graph).trimEnd() : null;
  const titles = {};
  for (const nid of Object.keys(graph)) titles[nid] = nodeLabel(graph, nid);
  return {
    pid: res.data.prompt_id, wf: w.id, wfTitle: w.meta.title, created: Date.now(), status: "queued",
    seed, values, fps: w.fps?.get(), seedRandom: w.seed.random(), summary: summarize(w.model, values), titles,
    total: Object.keys(graph).length, outputs: [], texts: skipped ? [{ nid: "0", label: "Warning", text: skipped }] : [], skipped,
  };
}

async function cancelJob(job) {
  try {
    const q = await getJSON("/queue");
    if (q.queue_running.some(x => x[1] === job.pid)) await postJSON("/interrupt", { prompt_id: job.pid });
    else if (q.queue_pending.some(x => x[1] === job.pid)) {
      await postJSON("/queue", { delete: [job.pid] });
      Object.assign(job, { status: "cancelled", finished: Date.now() });
    }
  } catch (e) { job.error = "Cancel failed: " + e.message; }
  saveJobs();
  renderJob(job);
  renderNav();
  setTimeout(poll, 500);
}

// ---- job tracking (queue/history polling + websocket progress) ---------------------------------
const active = j => j.status === "queued" || j.status === "running";
const PERSIST = ["pid", "wf", "wfTitle", "created", "started", "finished", "status", "error", "seed", "values", "fps",
  "seedRandom", "summary", "titles", "total", "outputs", "texts", "skipped"];
function saveJobs() {
  state.jobs = state.jobs.slice(0, 80);
  store.set("sk.jobs", state.jobs.map(j => Object.fromEntries(PERSIST.filter(k => k in j).map(k => [k, j[k]]))));
}

let polling = false;
async function poll() {
  if (polling) return;
  const live = state.jobs.filter(active);
  if (!live.length) return;
  polling = true;
  try {
    const q = await getJSON("/queue");
    const running = new Set(q.queue_running.map(x => x[1]));
    const pending = q.queue_pending.map(x => ({ n: x[0], id: x[1] })).sort((a, b) => a.n - b.n);
    state.queueRemaining = q.queue_running.length + q.queue_pending.length;
    paintQueue();
    for (const j of live) {
      if (running.has(j.pid)) {
        if (j.status !== "running") { j.status = "running"; j.started ??= Date.now(); }
        j.missing = 0;
      } else {
        const i = pending.findIndex(p => p.id === j.pid);
        if (i >= 0) { j.status = "queued"; j.ahead = i + q.queue_running.length; j.missing = 0; }
        else await checkHistory(j);
      }
      renderJob(j);
    }
    saveJobs();
    renderNav();
  } catch { /* ComfyUI down: the status pill says so; retry next tick */ }
  polling = false;
}

async function checkHistory(j) {
  const h = await getJSON("/history/" + encodeURIComponent(j.pid));
  const entry = h[j.pid];
  if (!entry) {
    j.missing = (j.missing || 0) + 1;
    if (j.missing > 4) Object.assign(j, { status: "error", error: "The job is no longer in ComfyUI's queue or history (server restarted?).", finished: Date.now() });
    return;
  }
  finishJob(j, entry);
}

function finishJob(j, entry) {
  const st = entry.status || {};
  const msgs = st.messages || [];
  const msg = t => msgs.find(m => m[0] === t)?.[1];
  const start = msg("execution_start"), err = msg("execution_error"), intr = msg("execution_interrupted");
  const end = msg("execution_success") || err || intr;
  collectOutputs(j, entry.outputs || {});
  if (start?.timestamp) j.started = start.timestamp;
  j.finished = end?.timestamp || Date.now();
  if (err) {
    j.status = "error";
    const t = j.titles?.[err.node_id] || err.node_type;
    const tb = (err.traceback || []).join("").trim().split("\n").slice(-3).join("\n");
    j.error = `${t} (#${err.node_id}, ${err.node_type}): ${err.exception_type ? err.exception_type + ": " : ""}${err.exception_message}`.trim()
      + (tb ? "\n\n" + tb : "");
  } else if (intr) j.status = "cancelled";
  else j.status = "success";
  if (j.preview) URL.revokeObjectURL(j.preview);
  delete j.node; delete j.step; delete j.max; delete j.preview;
  if (state.sel?.pid === j.pid) setStatus(j.status === "success" ? `Finished in ${fmtDur(j.finished - (j.started || j.created))}.` : j.status === "error" ? "The run failed." : "Cancelled.", j.status === "error");
}

function collectOutputs(j, outputs) {
  const imgs = [], texts = j.skipped ? [{ nid: "0", label: "Warning", text: j.skipped }] : [];
  for (const nid of Object.keys(outputs).sort(byNumericId)) {
    const o = outputs[nid], label = j.titles?.[nid] || nid;
    for (const im of [...(o.images || []), ...(o.gifs || [])])
      if (im?.filename) imgs.push({ nid, label, filename: im.filename, subfolder: im.subfolder || "", type: im.type || "output" });
    if (o.text) texts.push({ nid, label, text: [].concat(o.text).join("\n") });
  }
  j.outputs = imgs;
  j.texts = texts;
}

let ws = null, wsJob = null;
function connectWS() {
  try { ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?clientId=${CLIENT_ID}`); }
  catch { return; }
  ws.binaryType = "arraybuffer";
  ws.onmessage = ev => {
    if (typeof ev.data !== "string") return onPreview(ev.data);
    let m;
    try { m = JSON.parse(ev.data); } catch { return; }
    const d = m.data || {};
    if (m.type === "status") { state.queueRemaining = d.status?.exec_info?.queue_remaining ?? state.queueRemaining; paintQueue(); return; }
    const j = d.prompt_id && state.jobs.find(x => x.pid === d.prompt_id);
    if (!j) return;
    j.done ??= new Set();
    switch (m.type) {
      case "execution_start": j.status = "running"; j.started = d.timestamp || Date.now(); wsJob = j; break;
      case "execution_cached": (d.nodes || []).forEach(n => j.done.add(n)); break;
      case "executing":
        if (d.node == null) { setTimeout(poll, 200); break; }
        if (j.node && j.node !== d.node) j.done.add(j.node);
        j.node = d.node; j.step = j.max = null; wsJob = j; j.status = "running";
        break;
      case "progress": j.step = d.value; j.max = d.max; if (d.node) j.node = d.node; break;
      case "executed":
        j.done.add(d.node);
        if (d.output) {
          const partial = {};
          for (const o of j.outputs || []) (partial[o.nid] ??= { images: [] }).images.push(o);
          for (const t of j.texts || []) (partial[t.nid] ??= {}).text = t.text;
          partial[d.node] = d.output;
          collectOutputs(j, partial);
        }
        break;
      case "execution_error": case "execution_interrupted": case "execution_success": setTimeout(poll, 200); break;
      default: return;
    }
    renderJob(j);
  };
  ws.onclose = () => { ws = null; setTimeout(connectWS, 3000); };
}

function onPreview(buf) {
  if (!wsJob || !active(wsJob)) return;
  const dv = new DataView(buf);
  const kind = dv.getUint32(0);
  let off = 8, mime = dv.getUint32(4) === 2 ? "image/png" : "image/jpeg";
  if (kind === 4) {  // preview with metadata
    const len = dv.getUint32(4);
    try {
      const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, len)));
      const j = state.jobs.find(x => x.pid === meta.prompt_id);
      if (j) wsJob = j;
      mime = meta.image_type || "image/jpeg";
    } catch { /* ignore */ }
    off = 8 + len;
  } else if (kind !== 1) return;
  if (wsJob.preview) URL.revokeObjectURL(wsJob.preview);
  wsJob.preview = URL.createObjectURL(new Blob([new Uint8Array(buf, off)], { type: mime }));
  renderJob(wsJob);
}

// ---- workspace: what the stage shows, details, next steps, history strip -----------------------------
const NEXT_STEPS = {   // kind -> [tool number, button text, send the whole sheet instead of the current frame]
  pixel: [["04", "Edit"], ["05", "Change an area"], ["06", "Rotate"], ["10", "Animate"], ["21", "Recolour"], ["28", "Normal map"]],
  anim: [["28", "Normal map", true], ["18", "Add equipment", true], ["04", "Edit this frame"], ["06", "Rotate this frame"], ["10", "Animate this frame"]],
  hd: [["23", "Edit"], ["24", "Rotate"], ["25", "Animate"], ["27", "Split for rigging"], ["28b", "Normal map"]],
  hdanim: [["28", "Normal map", true], ["23", "Edit this frame"], ["25", "Animate this frame"]],
};
const jobOf = pid => state.jobs.find(j => j.pid === pid);
const selJob = () => jobOf(state.sel?.pid);
function selItem() {
  const j = selJob();
  if (!j) return null;
  const items = itemsOf(j);
  return items.find(i => i.key === state.sel.key) || items[0] || null;
}
const inputWidgets = () => (state.wf?.widgets || []).filter(x => x.field.kind === "image");

function select(pid, key = null) {
  state.sel = pid ? { pid, key } : null;
  state.view = "result";
  refreshStage();
  renderStrip();
}

let shown = "";   // what the stage currently holds, so progress events don't reload it
function refreshStage(force = false) {
  const inputs = inputWidgets(), j = selJob(), it = selItem();
  if (state.view === "input" && !inputs.length) state.view = "result";
  const input = state.view === "input";
  $("#view-seg").hidden = !inputs.length;
  for (const b of $("#view-seg").children) b.setAttribute("aria-pressed", String(b.dataset.view === state.view));
  paintRun(j);
  const w = inputs[Math.min(state.inputIndex, inputs.length - 1)];
  const id = input ? `in:${state.wf.id}:${state.inputIndex}:${w.get()}` : it ? `out:${j.pid}:${it.key}` : j ? `job:${j.pid}:${j.status}` : "welcome";
  $("#welcome").hidden = id !== "welcome";
  if (id === shown && !force) return;
  shown = id;
  if (input) {
    $("#ws-title").textContent = inputs.length > 1 ? w.field.label : "";
    const [sub, fn] = splitPath(w.get());
    Stage.showInput(viewUrl(fn, sub, "input"), { region: regionPicker(state.inputIndex), slice: sliceGrid(state.inputIndex), smooth: isHD(state.wf.id) });
    return;
  }
  $("#ws-title").textContent = j ? toolName(j.wf, j.wfTitle) + (it ? ` · ${it.label}` : "") : "";
  if (it) { Stage.showItem(it); return; }
  Stage.clear();
  const msg = $("#stage-msg");
  msg.hidden = !j || active(j);
  msg.textContent = !j ? "" : j.status === "error" ? "This run failed. The error is shown with its details."
    : j.status === "cancelled" ? "This run was cancelled." : "This run saved no images.";
  if (!j) renderWelcome();
  renderInfo(null);
}

/** The "Region to change" rectangle of the current tool, editable on the picture. */
function regionPicker(index) {
  const all = index === 0 ? state.wf.widgets.filter(x => x.field.cls === "SK_RegionMask") : [];
  const f = n => all.find(x => x.input === n);
  if (!f("x") || !f("width")) return null;
  return {
    get: () => ({ x: f("x").get(), y: f("y").get(), w: f("width").get(), h: f("height").get() }),
    set: r => { f("x").set(r.x); f("y").set(r.y); f("width").set(r.w); f("height").set(r.h); saveForm(); },
  };
}
function sliceGrid(index) {
  const all = index === 0 ? state.wf.widgets.filter(x => x.field.cls === "SK_SliceSheet") : [];
  const r = all.find(x => x.input === "rows"), c = all.find(x => x.input === "columns");
  return r && c && r.get() * c.get() > 1 ? { rows: r.get(), columns: c.get() } : null;
}
function formChanged() {   // keep the area / slicing overlay in step with the numbers in the form
  if (state.view !== "input" || !Stage.src) return;
  if (Stage.slice || sliceGrid(state.inputIndex)) Stage.slice = sliceGrid(state.inputIndex);
  Stage.layout();
  refreshStage();
}

function copyBtn(label, getText) {
  const b = el("button", { type: "button", class: "small", text: label });
  b.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(getText()); b.textContent = "Copied"; } catch { b.textContent = "Copy blocked"; }
    setTimeout(() => { b.textContent = label; }, 1500);
  });
  return b;
}

let infoToken = 0;
async function renderInfo(src) {
  const box = $("#info"), token = ++infoToken;
  const input = state.view === "input", j = selJob(), it = input ? null : selItem();
  const parts = [];
  if (input) {
    const inputs = inputWidgets();
    if (inputs.length > 1) parts.push(el("div", { class: "seg wrap" }, inputs.map((w, i) => el("button", {
      type: "button", text: w.field.label, "aria-pressed": String(i === state.inputIndex), onclick: () => { state.inputIndex = i; refreshStage(); },
    }))));
    if (Stage.region) parts.push(el("p", { class: "callout", text: "Drag on the picture to choose the area to change. Everything outside it stays exactly the same." }));
    if (Stage.slice && src) {
      const cw = src.w / Stage.slice.columns, ch = src.h / Stage.slice.rows, ok = Number.isInteger(cw) && Number.isInteger(ch);
      parts.push(el("p", { class: "callout" + (ok ? "" : " bad"), text: ok ? `Each frame is ${cw}×${ch} px.`
        : `${src.w}×${src.h} does not divide evenly into ${Stage.slice.columns}×${Stage.slice.rows} cells. Check rows and columns.` }));
    }
  }
  if (src) {
    const n = src.frames.length;
    parts.push(el("dl", { class: "facts" },
      el("dt", { text: "Size" }), el("dd", { text: `${src.w}×${src.h} px` }),
      n > 1 ? [el("dt", { text: "Frames" }), el("dd", { text: src.tags.length > 1 ? `${n} in ${src.tags.length} rows` : n })] : null,
      j && !input && j.seed != null ? [el("dt", { text: "Seed" }), el("dd", { text: j.seed })] : null,
      j && !input && j.finished && j.started ? [el("dt", { text: "Took" }), el("dd", { text: fmtDur(j.finished - j.started) })] : null));
    const pal = Stage.colors();
    if (pal?.list?.length) parts.push(el("section", {}, el("h3", {}, `${pal.count} colours`, copyBtn("Copy hex", () => pal.list.join(" "))),
      el("div", { class: "swatches" }, pal.list.map(c => el("span", { style: { background: c }, title: c })))));
    else if (pal && !input) parts.push(el("p", { class: "hint", text: `${pal.count} colours` }));
  }
  if (it && src) {
    parts.push(el("section", {}, el("h3", { text: "Next step" }), nextSteps(it)));
    const dl = el("div", { class: "dl" });
    parts.push(el("section", {}, el("h3", { text: "Download" }), dl));
    itemFiles(it).then(fs => { if (token === infoToken) dl.replaceChildren(...fs.map(f => el("a", { href: f.url, download: f.name, text: f.text, title: f.name }))); });
    if (it.kind === "parts") { const p = el("div", { class: "parts" }); parts.push(p); addParts(p, it); }
  }
  if (j && !input) {
    if (j.error) parts.unshift(el("div", { class: "job-error", text: j.error }));
    for (const t of j.texts || []) parts.push(el("details", { class: "out-text", open: t.label === "Warning" }, el("summary", { text: t.label }), t.text));
    parts.push(el("section", { class: "run-actions" }, j.summary ? el("p", { class: "hint", text: j.summary }) : null,
      el("button", { type: "button", class: "small", text: "Reuse these settings", onclick: () => reuse(j) }),
      active(j) ? null : el("button", { type: "button", class: "small ghost", text: "Remove from history", title: "Files stay on disk", onclick: () => {
        state.jobs = state.jobs.filter(x => x !== j); saveJobs(); state.sel = null; select(state.jobs[0]?.pid);
      } })));
  }
  box.replaceChildren(...parts);
}

function nextSteps(it) {
  const list = NEXT_STEPS[(it.hd ? "hd" : it.kind === "anim" ? "" : "pixel") + (it.kind === "anim" ? "anim" : "")] || [];
  const known = list.map(([num, text, whole]) => ({ w: state.workflows.find(w => wfNum(w.id) === num), text, whole })).filter(x => x.w && !(x.text === "Normal map" && x.w.id === selJob()?.wf));
  const targets = state.workflows.filter(w => Object.values(state.graphs[w.id] || {}).some(n => n.class_type === "LoadImage"));
  const sel = el("select", { "aria-label": "Use in another tool" }, el("option", { value: "", text: "Another tool…" }),
    targets.map(w => el("option", { value: w.id, text: toolName(w.id, w.title) })));
  sel.addEventListener("change", () => { if (sel.value) sendTo(sel.value, false); });
  return el("div", { class: "next" }, known.map(x => el("button", { type: "button", class: "small", text: x.text, title: toolName(x.w.id, x.w.title), onclick: () => sendTo(x.w.id, x.whole) })), sel);
}
async function sendTo(id, whole) {
  try {
    const it = selItem();
    // an untouched single sprite goes over as the file itself (keeps soft alpha exact)
    const blob = it.kind === "still" && it.factor === 1 ? await (await fetch(viewUrl(it.out.filename, it.subfolder, it.type))).blob() : await Stage.blob(whole);
    if (!blob) throw new Error("this file cannot be sent; download it instead");
    const name = `${(it.base || "image").split("/").pop()}${it.kind === "anim" ? whole ? "_sheet" : `_f${Stage.frame}` : ""}.png`;
    // slicing a sheet needs its layout: hand it over with the picture
    const s = Stage.src, layout = whole && s.frames.length > 1 ? { columns: Math.round(s.img.naturalWidth / s.w), rows: Math.round(s.img.naturalHeight / s.h) } : null;
    state.pendingImage = { name: await uploadBlob(new File([blob], name, { type: "image/png" }), name), layout };
    if (location.hash === "#/" + id) await selectWorkflow(id); else location.hash = "#/" + id;
  } catch (e) { setStatus("Could not send the image: " + e.message, true); }
}

// SK_SaveParts: <folder>_NNN/ with composite.png, parts.json, NN_<part>.png and cropped/NN_<part>.png
async function addParts(box, it) {
  let meta;
  try { meta = await getJSON(viewUrl("parts.json", it.subfolder)); } catch { return; }
  box.append(...(meta.parts || []).map(p => {
    const full = viewUrl(p.file, it.subfolder), crop = viewUrl(p.file, it.subfolder + "/cropped");
    return el("figure", { title: `${p.name} · ${p.w}×${p.h} at ${p.x},${p.y} · z ${p.z}` },
      el("img", { src: crop, alt: p.name, loading: "lazy" }),
      el("figcaption", {}, el("span", { text: p.name }), el("a", { href: full, download: p.file, text: "layer" }), el("a", { href: crop, download: p.file, text: "cropped" })));
  }));
}

// ---- the running job, on top of the stage ----
function paintRun(j) {
  const box = $("#run-panel");
  const live = j && active(j) && state.view === "result" && !state.sel.key;   // a finished stage was picked: show that
  box.hidden = !live;
  if (!live) return;
  if (box._pid !== j.pid) {
    box._pid = j.pid;
    box.replaceChildren(el("img", { class: "live-preview", alt: "Live preview", hidden: true }), el("div", { class: "run-row" },
      el("span", { class: "run-text", id: "run-text" }), el("button", { type: "button", class: "small danger", text: "Cancel", onclick: () => cancelJob(j) })),
    el("progress", { "aria-labelledby": "run-text" }));
  }
  const now = Date.now(), bar = $("progress", box), img = $("img", box);
  let text;
  if (j.status === "queued") text = `Waiting${j.ahead ? `, ${j.ahead} job${j.ahead > 1 ? "s" : ""} ahead` : " in the queue"} · ${fmtTime(now - j.created)}`;
  else text = [j.node ? j.titles?.[j.node] || j.node : "Starting", j.max > 1 ? `step ${j.step} of ${j.max}` : null, fmtTime(now - (j.started || j.created))].filter(Boolean).join(" · ");
  $(".run-text", box).textContent = text;
  const f = progressOf(j);
  if (f == null) bar.removeAttribute("value"); else bar.value = f;
  img.hidden = !j.preview;
  if (j.preview && img.getAttribute("src") !== j.preview) img.src = j.preview;
}
/** 0…1 over all nodes, counting the sampler step inside the current one; null while unknown. */
function progressOf(j) {
  if (j.status !== "running" || !j.total) return null;
  return Math.min(0.99, ((j.done?.size || 0) + (j.max ? j.step / j.max : 0)) / j.total);
}
function paintTitle() {
  const j = state.jobs.find(x => x.status === "running"), f = j && progressOf(j);
  document.title = (f != null ? `${Math.round(f * 100)}% · ` : "") + "SpriteKiln";
}

// ---- history strip ----
function renderStrip() {
  const strip = $("#strip");
  $("#clear-history").hidden = !state.jobs.some(j => !active(j));
  if (!state.jobs.length) { strip.replaceChildren(el("p", { class: "hint", text: "Finished sprites collect here." })); return; }
  strip.replaceChildren(...state.jobs.map(j => {
    const g = el("div", { class: "strip-job", id: "job-" + j.pid });
    fillStrip(g, j);
    return g;
  }));
}
function fillStrip(g, j) {
  const items = itemsOf(j), cur = state.sel?.pid === j.pid ? selItem()?.key : null;
  const sig = JSON.stringify([j.status, items.map(i => i.key), cur, state.sel?.pid === j.pid]);
  if (g._sig === sig) return;
  g._sig = sig;
  const finals = items.filter(i => !i.temp), list = finals.length ? items : items.slice(0, 1);
  const name = toolName(j.wf, j.wfTitle), when = new Date(j.created).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  const words = { queued: "Queued", running: "Running", success: "No image", error: "Failed", cancelled: "Cancelled" };
  const tiles = list.map(it => {
    const img = el("img", { src: viewUrl(it.kind === "anim" && !it.hd ? `${it.base}.gif` : it.out.filename, it.subfolder, it.type), alt: "", loading: "lazy", class: it.hd || it.temp ? "smooth" : null });
    img.addEventListener("error", () => { if (it.kind === "anim" && !img._retried) { img._retried = true; img.src = viewUrl(it.out.filename, it.subfolder, it.type); } });
    return el("button", { type: "button", class: "tile" + (it.temp ? " temp" : ""), title: it.label + (it.temp ? " (intermediate)" : ""), "aria-label": `${name}: ${it.label}`, "aria-pressed": String(cur === it.key), onclick: () => select(j.pid, it.key) }, img);
  });
  if (!tiles.length || active(j)) tiles.unshift(el("button", { type: "button", class: "tile state " + j.status, "aria-pressed": String(state.sel?.pid === j.pid && !cur), onclick: () => select(j.pid) }, words[j.status]));
  g.replaceChildren(el("div", { class: "tiles" }, tiles), el("div", { class: "cap", title: [name, j.summary, when].filter(Boolean).join("\n"), text: name }));
}

function renderFeed() { renderStrip(); refreshStage(); paintTitle(); }
function renderJob(j) {
  const g = document.getElementById("job-" + j.pid);
  if (g) fillStrip(g, j); else renderStrip();
  if (state.sel?.pid === j.pid) refreshStage();
  paintTitle();
}

// ---- first screen ----
const STARTERS = [
  ["fox.png", "Fox ranger", { subject: "a fox ranger adventurer in a green hooded cloak holding a wooden bow", style: "character (front, RPG)", art_width: 96, art_height: 96, colors: 24 }],
  ["golem.png", "Moss golem", { subject: "a moss-covered stone golem with glowing blue eyes and heavy fists", style: "boss (large)", art_width: 128, art_height: 128, colors: 32 }],
  ["items.png", "Dungeon loot", { subject: "a sheet of fantasy items: potion, sword, shield, key, scroll, ring", style: "item sheet", art_width: 128, art_height: 128, colors: 32 }],
  ["forge.png", "Blacksmith forge", { subject: "a small stone blacksmith forge building with a glowing furnace and chimney", style: "isometric asset", art_width: 128, art_height: 128, colors: 32 }],
];
const NO_MODEL = [["14", "Fix fake pixel art"], ["21", "Recolour a sprite"], ["15", "Sheet to GIF"], ["28", "Normal map"]];
function renderWelcome() {
  const by = n => state.workflows.find(w => wfNum(w.id) === n);
  if (!by("01")) return;
  $("#welcome").replaceChildren(
    el("h2", { text: "Start with an idea" }),
    el("div", { class: "starters" }, STARTERS.map(([img, name, values]) => el("button", {
      type: "button", class: "starter", onclick: () => { state.pendingValues = values; const id = by("01").id; if (state.wf?.id === id) selectWorkflow(id); else location.hash = "#/" + id; },
    }, el("img", { src: "art/" + img, alt: "", decoding: "sync" }), el("span", { text: name })))),
    el("h2", { text: "Or try it now, no models to download" }),
    el("div", { class: "quick" }, NO_MODEL.filter(([n]) => by(n)).map(([n, text]) => el("button", { type: "button", text, onclick: () => { location.hash = "#/" + by(n).id; } }))));
}

function reuse(j) {
  const target = { values: j.values || {}, seed: j.seed, seedRandom: false, fps: j.fps };
  store.set("sk.form." + j.wf, target);
  if (location.hash === "#/" + j.wf) selectWorkflow(j.wf, target);
  else location.hash = "#/" + j.wf;
}

// ---- what a tool still needs -----------------------------------------------------------------
const MODEL_FILE = /\.(safetensors|gguf|sft|ckpt|pth?|bin)$/i;
function missingFor(api) {
  const nodes = new Set(), models = new Set();
  for (const n of Object.values(api)) {
    if (objInfo[n.class_type] === null) { nodes.add(n.class_type); continue; }
    for (const [k, v] of Object.entries(n.inputs)) {
      if (typeof v !== "string" || !MODEL_FILE.test(v)) continue;
      if (canon(n.class_type) === "SK_StyleLora") {      // a text field; the node finds the file in any subfolder
        const loras = normSpec(inputSpec(LORA_LIST, "lora_name"), v).options;
        if (loras && !loras.some(o => String(o).split(/[\\/]/).pop() === v)) models.add(v);
        continue;
      }
      const spec = normSpec(inputSpec(n.class_type, k), v);
      if (spec.type === "COMBO" && !spec.options.some(o => String(o).replaceAll("\\", "/") === v)) models.add(v);
    }
  }
  return { nodes: [...nodes], models: [...models] };
}
function requirements(api) {
  if (state.online === false) return el("div", { class: "banner", role: "note" }, el("b", { text: "ComfyUI is not running" }),
    el("p", { text: "Start ComfyUI and this page reconnects by itself. If it runs on another port, start this server with --comfy http://127.0.0.1:PORT." }));
  const { nodes, models } = missingFor(api);
  if (!nodes.length && !models.length) return null;
  const recheck = el("button", { type: "button", class: "small", text: "Check again", onclick: () => refreshObjInfo() });
  const kids = [];
  if (nodes.length) {
    const sk = nodes.some(n => n.startsWith("SK_")), gguf = nodes.includes("UnetLoaderGGUF"), rd = nodes.some(n => n.startsWith("RDFlow64")), sol = nodes.some(n => n.startsWith("PixelArt")),
      other = nodes.filter(n => !/^(SK_|RDFlow64|PixelArt)/.test(n) && n !== "UnetLoaderGGUF");
    kids.push(el("b", { text: "Missing ComfyUI nodes" }),
      sk ? el("p", { text: "The SpriteKiln nodes are not loaded. Put this repository in ComfyUI/custom_nodes and restart ComfyUI." }) : null,
      gguf ? el("p", { text: "This tool needs the ComfyUI-GGUF node pack (install it with ComfyUI-Manager), then a ComfyUI restart." }) : null,
      rd ? el("p", { text: "This tool needs the rd-flow-64 node pack: github.com/Retro-Diffusion/rd-flow-64. Put it in ComfyUI/custom_nodes, install its requirements.txt with ComfyUI's Python and restart ComfyUI." }) : null,
      sol ? el("p", { text: "This tool needs the comfyui-pixel-art-nodes pack: github.com/thalismind/comfyui-pixel-art-nodes. Put it in ComfyUI/custom_nodes, install its requirements.txt with ComfyUI's Python and restart ComfyUI." }) : null,
      other.length ? el("p", { text: `Update ComfyUI: ${other.join(", ")} not available in this version.` }) : null);
  }
  if (models.length) {
    const cmd = `${/Win/.test(navigator.platform) ? "python" : "python3"} scripts/download_models.py --workflow ${wfNum(state.wf.id)}`;
    kids.push(el("b", { text: `${plural(models.length, "model file")} to download first` }),
      el("ul", {}, models.map(m => el("li", { text: m }))),
      el("p", { text: "Run this in the SpriteKiln folder. It shows sizes with --list." }),
      el("div", { class: "cmd" }, el("code", { text: cmd }), copyBtn("Copy", () => cmd)));
  }
  return el("div", { class: "banner", role: "note" }, kids, recheck);
}
async function refreshObjInfo() {
  const w = state.wf;
  if (!w) return;
  const classes = [...new Set([...Object.values(w.api).map(n => n.class_type), "LoadImage"])];
  await loadObjInfo(classes, [...classes, LORA_LIST]);
  const values = {};
  for (const x of w.widgets) values[x.key] = x.get();
  renderForm({ values, seed: w.seed.get(), seedRandom: w.seed.random(), fps: w.fps?.get() });
  shown = "";
  refreshStage();
}

// ---- header status ---------------------------------------------------------------------------
async function pingComfy() {
  const pill = $("#comfy-status"), was = state.online;
  try {
    const s = await getJSON("/system_stats");
    state.online = true;
    pill.className = "status-pill ok";
    pill.textContent = "ComfyUI " + (s.system?.comfyui_version || "");
  } catch {
    state.online = false;
    pill.className = "status-pill down";
    pill.textContent = "ComfyUI offline";
  }
  if (was !== undefined && was !== state.online) refreshObjInfo();
}
function paintQueue() {
  const n = state.queueRemaining;
  $("#queue-status").textContent = n == null ? "" : n ? `Queue: ${n}` : "Queue idle";
}

// ---- theme -----------------------------------------------------------------------------------
function initTheme() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const mq = matchMedia("(prefers-color-scheme: dark)");
  $("#theme-toggle").addEventListener("click", () => {
    const rendered = meta.content === "light dark" ? (mq.matches ? "dark" : "light") : meta.content;
    const target = rendered === "dark" ? "light" : "dark";
    // stored raw (not JSON) because the inline script in <head> reads it before first paint
    try {
      if (target === (mq.matches ? "dark" : "light")) localStorage.removeItem("sk.color-scheme");
      else localStorage.setItem("sk.color-scheme", target);
    } catch { /* not persisted, still applied */ }
    meta.content = target === (mq.matches ? "dark" : "light") ? "light dark" : target;
  });
  addEventListener("storage", e => { if (e.key === "sk.color-scheme") meta.content = e.newValue ?? "light dark"; });
}

function toggleTools(open = !document.body.classList.contains("tools-open")) {
  document.body.classList.toggle("tools-open", open);
  $("#tools-toggle").setAttribute("aria-expanded", String(open));
}

// ---- boot ------------------------------------------------------------------------------------
async function boot() {
  initTheme();

  $("#wf-form").noValidate = true;
  $("#wf-form").addEventListener("submit", submit);
  $("#reset-btn").addEventListener("click", () => { if (!state.wf) return; store.del("sk.form." + state.wf.id); selectWorkflow(state.wf.id); });
  $("#wf-search").addEventListener("input", renderNav);
  document.addEventListener("keydown", e => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); submit(); }
  });
  document.addEventListener("paste", e => {
    const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith("image/"));
    if (!item) return;
    const accept = state.activeDrop || state.wf?.widgets.find(x => x.accept)?.accept;
    if (!accept) return;
    e.preventDefault();
    accept(item.getAsFile());
  });
  $("#run-kbd").textContent = MOD + (MOD === "⌘" ? "↵" : "Enter");
  $("#tools-toggle").addEventListener("click", () => toggleTools());
  $("#view-seg").addEventListener("click", e => {
    const v = e.target.closest("[data-view]")?.dataset.view;
    if (v) { state.view = v; refreshStage(); }
  });
  $("#clear-history").addEventListener("click", () => { state.jobs = state.jobs.filter(active); saveJobs(); select(state.jobs[0]?.pid); });
  const stage = $("#stage");   // a picture dropped on the stage replaces the current input
  stage.addEventListener("dragover", e => { if (inputWidgets().length) { e.preventDefault(); stage.classList.add("over"); } });
  stage.addEventListener("dragleave", () => stage.classList.remove("over"));
  stage.addEventListener("drop", e => { const w = inputWidgets()[state.inputIndex]; stage.classList.remove("over"); if (w) { e.preventDefault(); w.accept(e.dataTransfer.files[0]); } });
  Stage.onChange = renderInfo;
  Stage.init();
  const last = state.jobs.find(j => itemsOf(j).length);
  if (last) state.sel = { pid: last.pid, key: null };

  await pingComfy();
  setInterval(pingComfy, 5000);
  connectWS();
  renderFeed();

  try { state.workflows = await getJSON("/sk/workflows"); }
  catch (e) { $("#wf-fields").replaceChildren(el("p", { class: "run-status err", text: "Could not list workflows: " + e.message })); return; }
  renderNav();
  const fromHash = () => decodeURIComponent(location.hash.replace(/^#\/?/, ""));
  addEventListener("hashchange", () => selectWorkflow(fromHash()));
  await selectWorkflow(fromHash() || state.workflows[0]?.id);
  // learn which workflows take images (for the "Another tool…" menu)
  await Promise.all(state.workflows.filter(w => !state.graphs[w.id]).map(async w => {
    try { state.graphs[w.id] = await getJSON("/sk/workflow/" + encodeURIComponent(w.id)); } catch { /* skip */ }
  }));
  if (Stage.src) renderInfo(Stage.src);

  setInterval(poll, 2000);
  setInterval(() => { paintRun(selJob()); }, 1000);
  poll();
}

boot();
