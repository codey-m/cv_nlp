// aid-scene v1: the shared layer for AID+D Three.js widgets (D-105 to D-109, WP-18 to WP-20).
// Source: AID_MM/guardrails/tools/aid-scene/aid-scene-v1/. Hosts vendor a pinned copy next to three-r186 as
// lib/aid-scene-v1/; never edit a vendored copy. Lesson content (models, scenes, page text, fallback content) stays in
// each widget. This module holds only what every widget repeats.
//
// The page needs an import map that maps "three" to its host's three-r186/three.module.min.js, as every widget has.

/** Load Three.js and OrbitControls, then build. Any failure, or a lost WebGL context later, runs the fallback,
 *  so a missing library never leaves a blank panel (WP-20). */
export async function start({lib, build, fallback, canvases = []}) {
  let fellBack = false;
  const fall = e => { if (fellBack) return; fellBack = true; if (e) console.error(e); fallback(); };
  try {
    const THREE = await import("three");
    // lib is relative to the page, not to this module, so resolve it against the page's URL.
    const {OrbitControls} = await import(new URL(lib + "OrbitControls.js", document.baseURI).href);
    await build({THREE, OrbitControls});
    for (const c of canvases) c.addEventListener("webglcontextlost", ev => { ev.preventDefault(); fall(); });
  } catch (e) {
    fall(e);
  }
  return !fellBack;
}

/** Orbit with drag, the arrow keys, and Home or a double-click to return to the start view. The current camera
 *  position is published as data-view on <body>, so a move script can assert that a move turned the view or that
 *  Home restored it. zoom: true keeps the scroll-wheel zoom (perspective cameras use the distance range). home() replaces the fixed start
 *  view when the framing follows a control. */
export function orbit(THREE, OrbitControls, cam, element, opts = {}) {
  const {target = [0, 0, 0], position, up = [0, 1, 0], polar = [0.05, Math.PI - 0.05], distance, zoom = false,
         step = Math.PI / 12, onChange = () => {}, onEnd = () => {}, keyElement = element, home = null} = opts;
  const controls = new OrbitControls(cam, element);
  element.style.touchAction = "pan-y";               // horizontal drags turn the scene; vertical drags scroll the page
  controls.enablePan = false;
  controls.enableZoom = !!zoom;
  if (zoom && zoom.min != null) { controls.minZoom = zoom.min; controls.maxZoom = zoom.max; }
  if (distance) { controls.minDistance = distance[0]; controls.maxDistance = distance[1]; }
  [controls.minPolarAngle, controls.maxPolarAngle] = polar;
  const startPos = position ? new THREE.Vector3(...position) : cam.position.clone();
  const publish = () => { document.body.dataset.view = cam.position.toArray().map(v => v.toFixed(3)).join(",") + "|" + (cam.zoom ?? 1).toFixed(3); };
  const changed = () => { publish(); onChange(); };
  const startTarget = new THREE.Vector3(...target);
  // home(), when given, replaces the fixed start view: for widgets whose framing follows a control (dolly zoom).
  const reset = () => {
    if (home) { home(); controls.update(); changed(); onEnd(); return; }
    cam.up.set(...up); cam.position.copy(startPos); if (cam.isOrthographicCamera) { cam.zoom = 1; cam.updateProjectionMatrix(); }
    controls.target.copy(startTarget); cam.lookAt(startTarget); controls.update(); changed(); onEnd();
  };
  const turn = (dh, dv) => {
    const off = cam.position.clone().sub(controls.target), sph = new THREE.Spherical().setFromVector3(off);
    sph.theta += dh * step;
    sph.phi = Math.min(controls.maxPolarAngle, Math.max(controls.minPolarAngle, sph.phi + dv * step));
    cam.position.copy(controls.target).add(new THREE.Vector3().setFromSpherical(sph)); cam.lookAt(controls.target);
    controls.update(); changed(); onEnd();
  };
  keyElement.addEventListener("keydown", e => {
    if (e.key === "Home") { e.preventDefault(); reset(); return; }
    const dh = {ArrowLeft: -1, ArrowRight: 1}[e.key], dv = {ArrowUp: -1, ArrowDown: 1}[e.key];
    if (dh == null && dv == null) return;
    e.preventDefault(); turn(dh || 0, dv || 0);
  });
  element.addEventListener("dblclick", reset);
  controls.addEventListener("change", changed);
  controls.addEventListener("end", onEnd);
  cam.up.set(...up); cam.position.copy(startPos); controls.target.copy(startTarget); cam.lookAt(startTarget); controls.update();
  publish();
  // publish() lets a widget that moves the camera itself (re-framing) keep @view current.
  return {controls, reset, turn, publish};
}

const SIZES = {s: 0.45, m: 0.8, l: 1.2};
/** A text sprite. size is "s", "m", "l" or a number (world width). "f|Y|(y)" draws Y as a subscript. */
export function label(THREE, text, color, size = "m", halo = "#f4f6f3") {
  const w = typeof size === "number" ? size : SIZES[size];
  const c = document.createElement("canvas"); c.width = 512; c.height = 128;
  const g = c.getContext("2d");
  g.textBaseline = "middle"; g.lineWidth = 12; g.strokeStyle = halo; g.fillStyle = color;
  const big = "700 60px system-ui, sans-serif", small = "700 40px system-ui, sans-serif";
  const parts = text.split("|");
  if (parts.length === 3) {
    g.font = big; const w0 = g.measureText(parts[0]).width, w2 = g.measureText(parts[2]).width;
    g.font = small; const w1 = g.measureText(parts[1]).width;
    let x = 256 - (w0 + w1 + w2) / 2; g.textAlign = "left";
    for (const [t, f, dy, ww] of [[parts[0], big, 0, w0], [parts[1], small, 16, w1], [parts[2], big, 0, w2]]) {
      g.font = f; g.strokeText(t, x, 66 + dy); g.fillText(t, x, 66 + dy); x += ww;
    }
  } else {
    g.font = big; g.textAlign = "center"; g.strokeText(text, 256, 66); g.fillText(text, 256, 66);
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: t, depthTest: false, transparent: true}));
  s.scale.set(w, w / 4, 1); s.renderOrder = 10;
  return s;
}

/** In-page checks. Each writes data-check-<name> on <body>; data-checks is "ok" only when every check passed, and
 *  otherwise names the failures. The shared harness reads data-checks. */
const results = {};
export function check(name, ok, detail = "") {
  results[name] = ok;
  document.body.dataset["check" + name[0].toUpperCase() + name.slice(1)] = ok ? "ok" : ("FAIL " + detail).trim();
  const bad = Object.keys(results).filter(k => !results[k]);
  document.body.dataset.checks = bad.length ? "FAIL " + bad.join(" ") : "ok";
}

/** Text alternatives and the status line (WP-11). set() updates every target; announce adds the status line,
 *  which should change on drag end or slider release, never every frame. Gating what is described until the learner
 *  has reached it (D-107) is the widget's call: pass the text that fits the current state. */
export function describer({targets = [], status}) {
  return {
    set(text, announce = false) {
      for (const el of targets) if (el) el.textContent = text;
      if (announce && status) status.textContent = text;
    }
  };
}

/** Best and worst records that freeze at the reveal (D-109). better(a, b) is true when a beats b. */
export function records(better = (a, b) => a > b) {
  let best = null, worst = null, frozen = false;
  return {
    offer(value, state) {
      if (frozen) return false;
      let changed = false;
      if (!best || better(value, best.value)) { best = {value, state}; changed = true; }
      if (!worst || better(worst.value, value)) { worst = {value, state}; changed = true; }
      return changed;
    },
    freeze() { frozen = true; },
    clear() { best = worst = null; },
    get best() { return best; }, get worst() { return worst; }, get frozen() { return frozen; },
  };
}
