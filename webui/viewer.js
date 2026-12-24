/* SpriteKiln web UI — the sprite stage: zoom, pixel grid, backgrounds, animation playback, region picking.
   Loaded before app.js; uses its helpers ($, el, store, getJSON, viewUrl…) at call time only. */
"use strict";

// ---- job outputs -> items --------------------------------------------------------------------
// SK_SavePixelArt lists its enlarged previews and writes the native files next to them. An item is one saved
// thing (a sprite, an animation, a set of rig parts) with all of its files behind it.
const SHEET_RE = /^(.*_\d{5})_sheet(?:_x(\d+))?\.png$/i;
const GIF_RE = /^(.*_\d{5})(?:_[A-Za-z0-9-]+?)??(?:_x(\d+))?\.gif$/i;
const STILL_RE = /^(.*_\d{5}(?:_\d{2})?)(?:_x(\d+))?\.png$/i;

function itemsOf(job) {
  const items = [], byBase = new Map();
  const hd = isHD(job.wf);
  for (const o of job.outputs || []) {
    const temp = o.type !== "output";
    const common = { label: o.label, out: o, subfolder: o.subfolder, type: o.type, hd, temp, factor: 1 };
    if (!temp) {
      if (o.filename === "composite.png") { items.push({ ...common, kind: "parts", key: `${o.subfolder}/parts` }); continue; }
      const sheet = o.filename.match(SHEET_RE), gif = !sheet && o.filename.match(GIF_RE);
      if (sheet || gif) {
        const base = (sheet || gif)[1], id = `${o.subfolder}/${base}`;
        if (byBase.has(id)) continue;                      // per-direction GIFs: the player covers them
        const it = { ...common, kind: "anim", base, scale: Number((sheet || gif)[2] || 1), key: id };
        byBase.set(id, it);
        items.push(it);
        continue;
      }
      const still = o.filename.match(STILL_RE);
      if (still) { items.push({ ...common, kind: "still", base: still[1], factor: Number(still[2] || 1), key: `${o.subfolder}/${still[1]}` }); continue; }
    }
    items.push({ ...common, kind: /\.(webp|gif)$/i.test(o.filename) ? "file" : "still", key: `${o.type}/${o.subfolder}/${o.filename}` });
  }
  // number the ones that share a label (a batch saved by one node)
  const count = {}, seen = {};
  for (const it of items) count[it.label] = (count[it.label] || 0) + 1;
  for (const it of items) if (count[it.label] > 1) it.label += ` ${seen[it.label] = (seen[it.label] || 0) + 1}`;
  return items.sort((a, b) => a.temp - b.temp);
}

const nativeName = it => it.kind === "anim" ? `${it.base}_sheet.png` : it.base ? `${it.base}.png` : it.out.filename;

/** Every file on disk for an item, smallest first: [{ url, name, text }] */
async function itemFiles(it) {
  const names = [];
  if (it.kind === "anim") {
    const s = it.scale;
    names.push([`${it.base}_sheet.png`, "Sheet"], [`${it.base}_sheet.json`, "Aseprite JSON"], [`${it.base}.gif`, "GIF"], [`${it.base}.apng.png`, "APNG"]);
    if (s > 1) names.push([`${it.base}_sheet_x${s}.png`, `Sheet ${s}×`], [`${it.base}_x${s}.gif`, `GIF ${s}×`], [`${it.base}_x${s}.apng.png`, `APNG ${s}×`]);
  } else if (it.kind === "still" && it.base) {
    names.push([`${it.base}.png`, "PNG"]);
    if (it.factor > 1) names.push([`${it.base}_x${it.factor}.png`, `PNG ${it.factor}×`]);
  } else names.push([it.out.filename, it.out.filename.split(".").pop().toUpperCase()]);
  if (it.kind === "parts") names.push(["parts.json", "parts.json"]);
  const found = await Promise.all(names.map(async ([name, text]) => {
    const url = viewUrl(name, it.subfolder, it.type);
    return name === it.out.filename || await fileExists(url) ? { url, name, text } : null;
  }));
  return found.filter(Boolean);
}

const existsCache = new Map();
function fileExists(url) {
  if (!existsCache.has(url)) existsCache.set(url, fetch(url, { method: "HEAD" }).then(r => r.ok).catch(() => { existsCache.delete(url); return false; }));
  return existsCache.get(url);
}

function loadImage(url) {
  return new Promise((ok, fail) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = () => fail(new Error("Could not load the image (deleted or moved?)"));
    img.src = url;
  });
}

// ---- the stage -------------------------------------------------------------------------------
const PIXEL_ZOOMS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32];
const HD_ZOOMS = [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4];

const Stage = {
  src: null,        // { img, frames: [{x,y,w,h,dur}], tags, w, h, factor, smooth }
  zoom: 0,          // 0 = fit
  frame: 0, playing: false, sheet: false, tag: 0, fps: 8,
  token: 0, raf: 0, last: 0, acc: 0,
  region: null,     // { get(), set(rect) } while the area picker is active
  slice: null,      // { rows, columns } drawn over an input sheet
  onChange: null,   // app hook: called after a source was loaded

  init() {
    this.box = $("#stage"); this.wrap = $("#sprite"); this.canvas = $("#sprite canvas"); this.file = $("#sprite img");
    this.ctx = this.canvas.getContext("2d");
    new ResizeObserver(() => { if (this.src && !this.zoom) this.layout(); }).observe(this.box);

    $("#zoom-in").addEventListener("click", () => this.stepZoom(1));
    $("#zoom-out").addEventListener("click", () => this.stepZoom(-1));
    $("#zoom-fit").addEventListener("click", () => { this.zoom = 0; this.layout(); });
    this.grid = store.get("sk.grid", false);
    const grid = $("#grid-btn");
    const paintGrid = () => { grid.setAttribute("aria-pressed", String(this.grid)); this.layout(); };
    this.toggleGrid = () => { this.grid = !this.grid; store.set("sk.grid", this.grid); paintGrid(); };
    grid.addEventListener("click", () => this.toggleGrid());
    paintGrid();

    const bg = store.get("sk.bg", "checker");
    for (const r of document.querySelectorAll('input[name="stage-bg"]')) {
      r.checked = r.value === bg;
      r.addEventListener("change", () => { this.box.dataset.bg = r.value; store.set("sk.bg", r.value); });
    }
    this.box.dataset.bg = bg;

    this.box.addEventListener("wheel", e => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      this.wheel = (this.wheel || 0) + e.deltaY;
      if (Math.abs(this.wheel) > 30) { this.stepZoom(this.wheel < 0 ? 1 : -1); this.wheel = 0; }
    }, { passive: false });
    this.initPointer();
    this.initPlayer();
    this.box.addEventListener("keydown", e => this.key(e));
  },

  key(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || !this.src) return;
    const anim = this.src.frames.length > 1;
    const act = {
      "+": () => this.stepZoom(1), "=": () => this.stepZoom(1), "-": () => this.stepZoom(-1),
      "0": () => { this.zoom = 0; this.layout(); }, g: () => this.toggleGrid(),
      " ": anim && (() => this.play(!this.playing)), ",": anim && (() => this.step(-1)), ".": anim && (() => this.step(1)),
    }[e.key];
    if (act) { e.preventDefault(); act(); }
  },

  clear() {
    this.token++;
    this.play(false);
    this.src = null; this.region = null; this.slice = null;
    this.wrap.hidden = true;
    $("#player").hidden = true;
  },

  /** Show an item from a finished run. */
  async showItem(it) {
    const token = ++this.token;
    this.region = null; this.slice = null;
    const native = viewUrl(nativeName(it), it.subfolder, it.type), listed = viewUrl(it.out.filename, it.subfolder, it.type);
    try {
      if (it.kind === "anim") {
        let meta = null;
        try { meta = await getJSON(viewUrl(`${it.base}_sheet.json`, it.subfolder)); } catch { /* older run: show the sheet */ }
        const sheet = await loadImage(native).catch(() => null);
        if (token !== this.token) return;
        if (meta && sheet) {
          const frames = Object.values(meta.frames).map(f => ({ ...f.frame, dur: f.duration }));
          return this.use({ img: sheet, frames, tags: meta.meta?.frameTags || [], w: frames[0].w, h: frames[0].h, factor: 1, smooth: it.hd });
        }
      }
      if (it.kind === "file" || it.kind === "anim") return this.useFile(await loadImage(listed), listed, it, token);
      let img, factor = 1;
      try { img = await loadImage(native); } catch (e) { if (native === listed) throw e; img = await loadImage(listed); factor = it.factor; }
      if (token !== this.token) return;
      this.useStill(img, factor, it.hd);
    } catch (e) { if (token === this.token) this.fail(e.message); }
  },

  /** Show an input image; opts: { region, slice, smooth }. */
  async showInput(url, opts = {}) {
    const token = ++this.token;
    try {
      const img = await loadImage(url);
      if (token !== this.token) return;
      this.region = opts.region || null; this.slice = opts.slice || null;
      this.useStill(img, 1, opts.smooth);
    } catch { if (token === this.token) this.fail("This image is not in ComfyUI's input folder."); }
  },

  useStill(img, factor, smooth) {
    const w = Math.round(img.naturalWidth / factor), h = Math.round(img.naturalHeight / factor);
    this.use({ img, frames: [{ x: 0, y: 0, w, h, dur: 0 }], tags: [], w, h, factor, smooth: smooth || w > 512 || h > 512 });
  },

  useFile(img, url, it, token) {   // animated WebP / GIF without a sheet: the browser plays it
    if (token !== this.token) return;
    this.file.src = url;
    this.use({ img, file: true, frames: [{ x: 0, y: 0, w: img.naturalWidth, h: img.naturalHeight, dur: 0 }], tags: [], w: img.naturalWidth, h: img.naturalHeight, factor: 1, smooth: true });
  },

  use(src) {
    const same = this.src && this.src.w === src.w && this.src.h === src.h;
    this.src = src;
    if (!same) this.zoom = 0;
    this.frame = 0; this.tag = 0; this.acc = 0;
    $("#stage-msg").hidden = true;
    this.wrap.hidden = false;
    const anim = src.frames.length > 1;
    $("#player").hidden = !anim;
    if (anim) this.setupPlayer(); else this.sheet = false;
    this.draw(); this.layout();
    this.play(anim && !matchMedia("(prefers-reduced-motion: reduce)").matches);
    this.onChange?.(src);
  },

  fail(text) {
    this.clear();
    const m = $("#stage-msg");
    m.textContent = text; m.hidden = false;
    this.onChange?.(null);
  },

  range() {
    const t = this.src.tags[this.tag - 1];
    return t ? [t.from, t.to] : [0, this.src.frames.length - 1];
  },

  size() { const s = this.src; return this.sheet ? [Math.round(s.img.naturalWidth / s.factor), Math.round(s.img.naturalHeight / s.factor)] : [s.w, s.h]; },

  draw() {
    const s = this.src;
    if (!s) return;
    this.canvas.hidden = !!s.file; this.file.hidden = !s.file;
    if (s.file) return;
    const [w, h] = this.size();
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.ctx.imageSmoothingEnabled = false;
    this.ctx.clearRect(0, 0, w, h);
    const f = this.sheet ? { x: 0, y: 0, w, h } : s.frames[this.frame], k = s.factor;
    this.ctx.drawImage(s.img, f.x * k, f.y * k, f.w * k, f.h * k, 0, 0, w, h);
    this.paintPlayer();
  },

  fit() {
    const [w, h] = this.size(), z = Math.min((this.box.clientWidth - 40) / w, (this.box.clientHeight - 40) / h);
    if (this.src.smooth) return Math.max(0.02, Math.min(1, z));
    return z >= 1 ? Math.min(32, Math.floor(z)) : Math.max(0.05, z);
  },
  scale() { return this.zoom || this.fit(); },
  stepZoom(d) {
    if (!this.src) return;
    const steps = this.src.smooth ? HD_ZOOMS : PIXEL_ZOOMS, now = this.scale();
    const next = d > 0 ? steps.find(z => z > now + 1e-6) : steps.findLast(z => z < now - 1e-6);
    if (next) { this.zoom = next; this.layout(); }
  },

  layout() {
    const s = this.src;
    if (!s) return;
    const z = this.scale(), [w, h] = this.size(), st = this.wrap.style;
    // keep the middle of the view where it is while zooming
    const b = this.box, cx = (b.scrollLeft + b.clientWidth / 2) / b.scrollWidth, cy = (b.scrollTop + b.clientHeight / 2) / b.scrollHeight;
    st.width = `${w * z}px`; st.height = `${h * z}px`;
    st.setProperty("--px", `${z}px`);
    b.scrollLeft = cx * b.scrollWidth - b.clientWidth / 2; b.scrollTop = cy * b.scrollHeight - b.clientHeight / 2;
    this.wrap.classList.toggle("smooth", !!s.smooth);
    this.wrap.classList.toggle("gridded", this.grid && !s.smooth && z >= 4);
    const cells = $("#cells");
    const cut = this.sheet ? { columns: w / s.w, rows: h / s.h } : this.slice;
    cells.hidden = !cut;
    if (cut) { cells.style.setProperty("--cw", `${w * z / cut.columns}px`); cells.style.setProperty("--ch", `${h * z / cut.rows}px`); }
    $("#zoom-val").textContent = z >= 1 && Number.isInteger(z) ? `${z}×` : `${Math.round(z * 100)}%`;
    $("#zoom-fit").setAttribute("aria-pressed", String(!this.zoom));
    this.paintRegion();
  },

  // ---- region picking and drag-to-pan ----
  paintRegion() {
    const box = $("#region"), r = this.region?.get();
    this.box.classList.toggle("picking", !!this.region);
    box.hidden = !r || !r.w || !r.h;
    if (box.hidden) return;
    const z = this.scale();
    Object.assign(box.style, { left: `${r.x * z}px`, top: `${r.y * z}px`, width: `${r.w * z}px`, height: `${r.h * z}px` });
    box.dataset.size = `${r.w}×${r.h}`;
  },
  initPointer() {
    let start = null;
    const pixel = e => {
      const r = this.wrap.getBoundingClientRect(), z = this.scale();
      return [Math.max(0, Math.min(this.src.w - 1, Math.floor((e.clientX - r.left) / z))), Math.max(0, Math.min(this.src.h - 1, Math.floor((e.clientY - r.top) / z)))];
    };
    this.box.addEventListener("pointerdown", e => {
      if (!this.src || e.button !== 0) return;
      if (this.region) {
        if (!this.wrap.contains(e.target)) return;
        e.preventDefault();
        start = { pick: pixel(e) };
      } else if (e.pointerType === "mouse") start = { x: e.clientX, y: e.clientY, l: this.box.scrollLeft, t: this.box.scrollTop };
      else return;                                           // touch scrolls natively
      this.box.setPointerCapture(e.pointerId);
      this.box.focus({ preventScroll: true });
    });
    this.box.addEventListener("pointermove", e => {
      if (!start) return;
      if (start.pick && this.region) {
        const [x0, y0] = start.pick, [x1, y1] = pixel(e);
        this.region.set({ x: Math.min(x0, x1), y: Math.min(y0, y1), w: Math.abs(x1 - x0) + 1, h: Math.abs(y1 - y0) + 1 });
        this.paintRegion();
      } else if (!start.pick) { this.box.scrollLeft = start.l - (e.clientX - start.x); this.box.scrollTop = start.t - (e.clientY - start.y); }
    });
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) this.box.addEventListener(t, () => { start = null; });
  },

  // ---- playback ----
  initPlayer() {
    $("#play").addEventListener("click", () => this.play(!this.playing));
    $("#prev").addEventListener("click", () => this.step(-1));
    $("#next").addEventListener("click", () => this.step(1));
    $("#scrub").addEventListener("input", e => { this.play(false); this.sheetView(false); this.frame = this.range()[0] + Number(e.target.value); this.draw(); });
    $("#fps").addEventListener("change", e => { this.fps = Math.max(1, Math.min(60, Number(e.target.value) || 8)); e.target.value = this.fps; });
    $("#tag").addEventListener("change", e => { this.tag = Number(e.target.value); this.frame = this.range()[0]; this.setScrub(); this.sheetView(false); this.draw(); });
    $("#sheet-btn").addEventListener("click", () => this.sheetView(!this.sheet));
  },
  setupPlayer() {
    const s = this.src;
    this.fps = Math.round(1000 / (s.frames[0].dur || 125) * 10) / 10;
    $("#fps").value = this.fps;
    $("#tag").replaceChildren(...["All rows", ...s.tags.map(t => humanize(t.name))].map((t, i) => el("option", { value: i, text: t })));
    $("#tag-wrap").hidden = s.tags.length < 2;
    if (s.tags.length > 1) { this.tag = 1; $("#tag").value = 1; }
    this.setScrub();
    this.sheetView(false);
  },
  setScrub() { const [a, b] = this.range(); $("#scrub").max = b - a; },
  sheetView(on) {
    if (this.sheet === on) { this.paintPlayer(); return; }
    this.sheet = on; this.zoom = 0;
    if (on) this.play(false);
    this.draw(); this.layout();
  },
  paintPlayer() {
    if (!this.src || this.src.frames.length < 2) return;
    const [a, b] = this.range(), i = this.frame - a, text = `${i + 1} / ${b - a + 1}`;
    $("#scrub").value = i;
    $("#scrub").setAttribute("aria-valuetext", `Frame ${text}`);
    $("#frame-no").textContent = text;
    $("#sheet-btn").setAttribute("aria-pressed", String(this.sheet));
  },
  step(d) {
    this.play(false); this.sheetView(false);
    const [a, b] = this.range(), n = b - a + 1;
    this.frame = a + (this.frame - a + d + n) % n;
    this.draw();
  },
  play(on) {
    cancelAnimationFrame(this.raf);
    this.playing = on;
    const btn = $("#play");
    btn.textContent = on ? "❚❚" : "▶";
    btn.setAttribute("aria-label", on ? "Pause" : "Play");
    if (!on) return;
    this.sheetView(false);
    this.last = performance.now(); this.acc = 0;
    const tick = now => {
      if (!this.playing) return;
      this.acc += Math.max(0, Math.min(now - this.last, 1000));   // a frame can be stamped before play() ran
      this.last = now;
      const ms = 1000 / this.fps, n = Math.floor(this.acc / ms);
      if (n) {
        this.acc -= n * ms;
        const [a, b] = this.range(), len = b - a + 1;
        this.frame = a + (this.frame - a + n) % len;
        this.draw();
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  },

  /** Colours of the whole source (all frames), most used first; null when there are too many to be pixel art. */
  colors(limit = 128) {
    const s = this.src;
    if (!s || s.file || s.smooth) return null;
    const w = Math.round(s.img.naturalWidth / s.factor), h = Math.round(s.img.naturalHeight / s.factor);
    if (w * h > 4e6) return null;
    const c = new OffscreenCanvas(w, h).getContext("2d");
    c.imageSmoothingEnabled = false;
    c.drawImage(s.img, 0, 0, w, h);
    const d = new Uint32Array(c.getImageData(0, 0, w, h).data.buffer), n = new Map();
    for (const v of d) if (v >>> 24 > 127) n.set(v & 0xffffff, (n.get(v & 0xffffff) || 0) + 1);
    if (n.size > limit) return { count: n.size, list: null };
    const hex = v => "#" + [v & 255, v >> 8 & 255, v >> 16 & 255].map(x => x.toString(16).padStart(2, "0")).join("");
    return { count: n.size, list: [...n].sort((a, b) => b[1] - a[1]).map(([v]) => hex(v)) };
  },

  /** What "use in another tool" sends: the frame on screen, or the whole image / sheet. */
  async blob(whole) {
    const s = this.src;
    if (!s || s.file) return null;
    const c = document.createElement("canvas"), g = c.getContext("2d"), k = s.factor;
    const f = whole ? { x: 0, y: 0, w: s.img.naturalWidth / k, h: s.img.naturalHeight / k } : s.frames[this.frame];
    c.width = f.w; c.height = f.h;
    g.imageSmoothingEnabled = false;
    g.drawImage(s.img, f.x * k, f.y * k, f.w * k, f.h * k, 0, 0, f.w, f.h);
    return new Promise(ok => c.toBlob(ok, "image/png"));
  },
};
