import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const mm = (value) => value.toFixed(2).replace(".", ",");
const place = (point) => point.map((x, i) => `${"XYZ"[i]} ${x.toFixed(1).replace(".", ",")}`).join("   ");
const colorOf = (name) => {
  // Il canvas risolve light-dark() e le variabili nel colore effettivo.
  const probe = document.createElement("i");
  probe.style.color = `var(--${name})`;
  document.body.append(probe);
  const color = getComputedStyle(probe).color;
  probe.remove();
  return new THREE.Color(color);
};

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 1000);
camera.up.set(0, 0, 1);
const renderer = new THREE.WebGLRenderer({ canvas: $("canvas"), antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const controls = new OrbitControls(camera, renderer.domElement);
controls.zoomToCursor = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f98, 1.6));
const lamp = new THREE.DirectionalLight(0xffffff, 2.2);
scene.add(camera, lamp, lamp.target);

// La zona a piena risoluzione sostituisce il modello leggero dentro una sfera.
const zone = { center: { value: new THREE.Vector3() }, radius: { value: 0 } };
function surface(inside) {
  const material = new THREE.MeshLambertMaterial({ color: 0xb9bec6, side: THREE.DoubleSide });
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, { zoneCenter: zone.center, zoneRadius: zone.radius });
    shader.vertexShader = "varying vec3 vPlace;\n" + shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nvPlace = position;");
    shader.fragmentShader = "varying vec3 vPlace; uniform vec3 zoneCenter; uniform float zoneRadius;\n" + shader.fragmentShader.replace(
      "#include <color_fragment>",
      `#include <color_fragment>
      if (distance(vPlace, zoneCenter) ${inside ? ">=" : "<"} zoneRadius) discard;
      if (!gl_FrontFacing) diffuseColor.rgb = vec3(0.80, 0.42, 0.16);`,
    );
  };
  material.customProgramCacheKey = () => String(inside);
  return material;
}
const lightMaterial = surface(false), patchMaterial = surface(true);
const wireMaterial = new THREE.LineBasicMaterial({ color: 0x30343a, transparent: true, opacity: 0.55 });
const cutPlane = new THREE.Plane();
const markers = new THREE.Group(), loops = new THREE.Group();
scene.add(markers, loops);

let data, view, lightMesh, patchMesh, wires;
let selected = null;      // { kind: "hole" | "closed" | "zones" | "fixed" | "spots" | "bent" | "thin" | "point", index, center, radius }
let request = 0;          // per scartare le risposte arrivate tardi
let flight = null;
let size = 1;

// Colori delle mappe: gli stessi delle legende in style.css.
const NEUTRAL = new THREE.Color(0xe1e1e1), ADDED = new THREE.Color(0xc42020), REMOVED = new THREE.Color(0x2048c8);
const ENOUGH = new THREE.Color(0xf2b134), MISSING = new THREE.Color(0xb3123f);
const fullColor = () => view.flattening.limit_mm / 2;
const shiftColor = (color, value) => color.lerpColors(NEUTRAL, value > 0 ? ADDED : REMOVED, Math.min(1, Math.abs(value) / fullColor()));
// Appena sotto il minimo si vede già: il colore parte dal giallo, non dal grigio.
const thinColor = (color, value) => (value > 0 ? color.lerpColors(ENOUGH, MISSING, Math.min(1, value)) : color.copy(NEUTRAL));
const isMap = () => Boolean(view.flattening || view.thickness);
function paint(geometry, values) {
  const colors = new Float32Array(values.length * 3), color = new THREE.Color(), pick = view.thickness ? thinColor : shiftColor;
  values.forEach((value, i) => pick(color, value).toArray(colors, i * 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
}

function readGeometry(buffer) {
  const [n, faces] = new Uint32Array(buffer, 0, 2);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffer, 8, n * 3), 3));
  geometry.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(buffer, 8 + n * 12, n * 3), 3));
  geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, 8 + n * 24, faces * 3), 1));
  const end = 8 + n * 24 + faces * 12;
  if (buffer.byteLength > end) paint(geometry, new Float32Array(buffer, end, n));
  return geometry;
}

async function fetchOk(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`risposta ${response.status}`);
  return response;
}

function swap(old, geometry, material) {
  if (old) {
    scene.remove(old);
    old.geometry.dispose();
  }
  if (!geometry) return null;
  const mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);
  return mesh;
}

// I lati dei quad: i triangoli i e i + Q formano il quad i, e la diagonale in comune non si disegna.
function quadLines(geometry) {
  const corners = geometry.index.array, half = corners.length / 2, lines = new Uint32Array(half / 3 * 8);
  for (let i = 0, k = 0; i < half; i += 3, k += 8) {
    const [a, b, c, d] = [corners[i], corners[i + 1], corners[i + 2], corners[half + i + 2]];
    lines.set([a, b, b, c, c, d, d, a], k);
  }
  const drawn = new THREE.BufferGeometry();
  drawn.setAttribute("position", geometry.getAttribute("position"));
  drawn.setIndex(new THREE.BufferAttribute(lines, 1));
  return new THREE.LineSegments(drawn, wireMaterial);
}

const say = (text) => {
  $("message").textContent = text;
  $("message").hidden = !text;
};
const lost = () => say("Il programma non risponde più. Riapri la pagina dal prompt.");

// --- vista -------------------------------------------------------------------------------

async function openView(name) {
  const mine = ++request;
  say("Carico il modello…");
  const buffer = await (await fetchOk(`/light?view=${name}`)).arrayBuffer();
  if (mine !== request) return;
  view = data.views.find((item) => item.name === name);
  const geometry = readGeometry(buffer);
  for (const material of [lightMaterial, patchMaterial]) {
    material.vertexColors = isMap();
    material.color.set(isMap() ? 0xffffff : 0xb9bec6);
    // Con i lati disegnati sopra, la superficie arretra di un soffio per non coprirli.
    Object.assign(material, { polygonOffset: Boolean(view.base), polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
    material.needsUpdate = true;
  }
  $("legend").hidden = !isMap();
  $("legend").classList.toggle("thin", Boolean(view.thickness));
  if (view.thickness) [$("less").textContent, $("more").textContent] = [`${mm(view.thickness.limit_mm)} mm`, "0"];
  if (view.flattening) [$("less").textContent, $("more").textContent] = ["−", "+"].map((sign) => `${sign}${mm(fullColor())} mm`);
  selected = null;
  setCut(false);
  zone.radius.value = 0;
  patchMesh = swap(patchMesh);
  if (wires) {
    scene.remove(wires);
    wires.geometry.dispose();
  }
  // Una base enorme arriva alleggerita: non ha più i suoi quad.
  wires = view.base?.quads * 6 === geometry.index.count ? quadLines(geometry) : null;
  if (wires) scene.add(wires);
  lightMesh = swap(lightMesh, geometry, lightMaterial);
  size = Math.hypot(...view.high_mm.map((x, i) => x - view.low_mm[i]));
  say("");
  for (const button of $("views").children) button.setAttribute("aria-pressed", button.dataset.name === name);
  draw();
  showWhole();
}

function showWhole() {
  const center = new THREE.Vector3(...view.low_mm).add(new THREE.Vector3(...view.high_mm)).divideScalar(2);
  fly(center, new THREE.Vector3(0.55, -1, 0.3), size * 1.75);
}

function fly(target, direction, distance) {
  const offset = camera.position.clone().sub(controls.target);
  flight = {
    start: performance.now(),
    from: { target: controls.target.clone(), direction: offset.lengthSq() ? offset.clone().normalize() : direction.clone().normalize(), distance: offset.length() || distance },
    to: { target, direction: direction.clone().normalize(), distance },
    time: matchMedia("(prefers-reduced-motion: reduce)").matches ? 1 : 700,
  };
}

function advance(now) {
  const { from, to } = flight;
  const step = Math.min(1, (now - flight.start) / flight.time), ease = step * step * (3 - 2 * step);
  const turn = new THREE.Quaternion().slerp(new THREE.Quaternion().setFromUnitVectors(from.direction, to.direction), ease);
  const distance = from.distance * (to.distance / from.distance) ** ease;
  // Avvicinandosi il bersaglio si centra prima, così il foro non esce dallo schermo.
  controls.target.lerpVectors(from.target, to.target, to.distance < from.distance ? 1 - (1 - ease) ** 3 : ease);
  camera.position.copy(from.direction).applyQuaternion(turn).multiplyScalar(distance).add(controls.target);
  if (step === 1) flight = null;
}

// Il lato da cui si vede il foro: lungo il suo asse, dove c'è più spazio libero.
function bestSide(center, axis, filled) {
  const ray = new THREE.Raycaster();
  let best = null;
  for (const sign of [1, -1]) {
    const direction = axis.clone().multiplyScalar(sign);
    ray.set(center, direction);
    const hits = ray.intersectObject(lightMesh);
    // Dentro il materiale si sceglie il lato con meno spessore da attraversare.
    const free = filled ? -(hits[0]?.distance ?? 0) : hits[0]?.distance ?? Infinity;
    if (!best || free > best.free) best = { direction, free };
  }
  return best;
}

// Il lato da cui si vede un punto della superficie: fuori, o dall'altra faccia se la parete è sottile.
function outerSide(center, axis, wall) {
  const ray = new THREE.Raycaster(), gap = 0.05;
  const starts = [[axis, gap]];
  if (wall) starts.push([axis.clone().negate(), wall + gap]);
  return starts.map(([direction, distance]) => {
    ray.set(center.clone().addScaledVector(direction, distance), direction);
    return { direction: direction.clone(), free: ray.intersectObject(lightMesh)[0]?.distance ?? Infinity };
  }).reduce((best, side) => (side.free > best.free ? side : best));
}

// Appena di lato: guardando dritto non si percepisce la profondità.
function tilt(direction) {
  const aside = new THREE.Vector3(0, 0, 1).cross(direction);
  if (aside.lengthSq() < 1e-6) aside.set(1, 0, 0);
  return direction.addScaledVector(aside.normalize(), 0.25);
}

async function select(kind, index, center, reach, axis, wall) {
  const mine = ++request;
  const radius = Math.min(15, Math.max(1.5, reach * 3));
  const point = new THREE.Vector3(...center);
  selected = { kind, index, center, radius };
  $("depth").value = 0;
  draw();
  const distance = Math.max(radius * 2.6, reach * 5);
  const straight = axis && new THREE.Vector3(...axis);
  const side = axis && (kind in OUTWARD ? outerSide(point, straight, wall) : bestSide(point, straight, kind === "closed"));
  // Se il materiale copre la vista, la sezione lo toglie: altrimenti si guarderebbe da dentro il solido.
  if (side) setCut(kind !== "closed" && side.free < distance);
  fly(point, side ? tilt(side.direction) : camera.position.clone().sub(controls.target), distance);
  try {
    const query = new URLSearchParams({ view: view.name, x: center[0], y: center[1], z: center[2], r: radius });
    const response = await fetchOk(`/patch?${query}`);
    const buffer = await response.arrayBuffer();
    if (mine !== request) return;
    const geometry = readGeometry(buffer);
    patchMesh = swap(patchMesh, geometry, patchMaterial);
    zone.center.value.copy(point);
    zone.radius.value = Number(response.headers.get("X-Radius"));
  } catch {
    lost();
  }
}

const selectHole = (index) => {
  const hole = view.holes[index];
  return select("hole", index, hole.center_mm, hole.diameter_mm / 2, hole.axis);
};
const OUTWARD = { spots: true, bent: true, thin: true, zones: true, fixed: true };  // axis è già il verso esterno
const selectSpot = (key, index) => {
  const spot = view[key][index];
  return select(key, index, spot.center_mm, Math.min(spot.radius_mm, key === "zones" ? MAX_ZONE_REACH : Infinity), spot.axis, spot.wall_mm);
};
const MAX_ZONE_REACH = 6;  // mm: una zona lunga si guarda da vicino attorno al suo centro

// --- elenco e segni ----------------------------------------------------------------------

const kindOf = (hole) => (hole.failed ? "close" : "new" in hole ? (hole.new ? "new" : "keep") : hole.defect ? "close" : "keep");

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

function holeRow(hole, index) {
  const wall = hole.wall_mm === null ? "" : `materiale ${mm(hole.wall_mm)} mm`;
  const go = element("button", { type: "button", className: "go", onclick: () => selectHole(index) },
    element("span", { className: "dot" }), element("strong", { textContent: `${mm(hole.diameter_mm)} mm` }), element("small", { textContent: wall }));
  const row = element("div", { className: `row ${kindOf(hole)}` }, go);
  row.dataset.key = `hole${index}`;
  if ("new" in hole) {
    row.append(element("span", { className: "tag", textContent: hole.failed ? "non chiuso" : hole.new ? "nuovo" : "già nell'originale" }));
  } else {
    const button = (text, defect) => {
      const node = element("button", { type: "button", textContent: text, onclick: () => choose(index, defect) });
      node.setAttribute("aria-pressed", hole.defect === defect);
      return node;
    };
    const choice = element("div", { className: "choice" }, button("Chiudi", true), button("Tieni", false));
    choice.setAttribute("role", "group");
    choice.setAttribute("aria-label", `Foro da ${mm(hole.diameter_mm)} mm`);
    row.append(choice);
  }
  return row;
}

const CHOICES = { auto: "Automatica", keep: "Lascia così", join: "Unisci", split: "Separa" };
const toCheck = (zone) => zone.choice === "auto" && !zone.sure;
const count = (n, one, many) => `${n} ${n === 1 ? one : many}`;

function zoneRow(zone, index) {
  const about = count(zone.holes, "foro attorno", "fori attorno");
  const go = element("button", { type: "button", className: "go", onclick: () => selectSpot("zones", index) },
    element("span", { className: "dot" }), element("strong", { textContent: `Zona ${zone.number}` }), element("small", { textContent: about }));
  const options = Object.entries(CHOICES).map(([value, textContent]) => element("option", { value, textContent, selected: value === zone.choice }));
  const choice = element("select", { className: zone.choice === "auto" ? "" : "chosen", onchange: (event) => chooseZone(index, event.target.value) }, ...options);
  choice.setAttribute("aria-label", `Che cosa fare nella zona ${zone.number}`);
  const row = element("div", { className: "row seam" }, go, choice);
  row.dataset.key = `zones${index}`;
  return row;
}

function draw() {
  const list = $("list"), scroll = list.scrollTop;
  list.replaceChildren();
  const limit = view.limit_mm?.toString().replace(".", ",");
  const groups = [[`Fino a ${limit} mm`, true], [`Più larghi di ${limit} mm`, false]];
  for (const [title, small] of groups) {
    const rows = view.holes.map((hole, index) => [hole, index]).filter(([hole]) => hole.small === small);
    if (rows.length) list.append(element("h2", { textContent: `${title}: ${rows.length}` }), ...rows.map(([hole, index]) => holeRow(hole, index)));
  }
  // Le cartelle delle versioni precedenti non hanno le zone.
  const zones = (view.zones ?? []).map((zone, index) => [zone, index]);
  for (const [title, wanted] of [["Superfici che si toccano a tratti, da guardare", true], ["Superfici che si toccano a tratti", false]]) {
    const rows = zones.filter(([zone]) => toCheck(zone) === wanted);
    if (rows.length) list.append(element("h2", { textContent: `${title}: ${rows.length}` }), ...rows.map(([zone, index]) => zoneRow(zone, index)));
  }
  if (view.closed.length) {
    list.append(element("h2", { textContent: `Chiusi: ${view.closed.length}` }));
    view.closed.forEach((hole, index) => {
      const go = () => select("closed", index, hole.center_mm, hole.diameter_mm / 2, hole.axis);
      const row = element("div", { className: "row" }, element("button", { type: "button", className: "go plain", textContent: `${mm(hole.diameter_mm)} mm`, onclick: go }));
      row.dataset.key = `closed${index}`;
      list.append(row);
    });
  }
  const extra = [["fixed", "Superfici corrette dove si toccavano a tratti"], ["spots", view.flattening ? "Da guardare" : "Altri punti da guardare"], ["bent", "Quasi piane, lasciate com'erano"], ["thin", "Zone sottili, dalla più ampia"]];
  for (const [key, title] of extra) {
    if (!view[key]?.length) continue;
    list.append(element("h2", { textContent: title }));
    view[key].forEach((spot, index) => {
      const row = element("div", { className: "row" }, element("button", { type: "button", className: "go plain", textContent: spot.label, onclick: () => selectSpot(key, index) }));
      row.dataset.key = `${key}${index}`;
      list.append(row);
    });
  }
  list.scrollTop = scroll;
  const current = selected && list.querySelector(`[data-key="${selected.kind}${selected.index}"]`);
  if (current) {
    current.classList.add("selected");
    current.scrollIntoView({ block: "nearest" });
  }
  $("summary").textContent = view.flattening ? aboutFlattening(view.flattening) : view.thickness ? aboutThickness(view.thickness) : view.base ? aboutBase(view.base) : aboutHoles();
  drawFocus();
  drawMarks();
}

function aboutFlattening({ limit_mm, curves, planes, planes_area_ratio, mean_mm }) {
  return `Quanto si è spostata la superficie, al massimo ${mm(limit_mm)} mm: in rosso il materiale aggiunto, in blu quello tolto. `
    + `Spianate ${planes} zone piane, il ${Math.round(planes_area_ratio * 100)}% della superficie${curves ? ", e lisciate quelle curve" : ""}. `
    + `Spostamento medio ${mean_mm.toFixed(3).replace(".", ",")} mm. Le facce sono ancora quelle di prima della riduzione.`;
}

function aboutThickness({ limit_mm, thin_area_ratio, zones }) {
  const share = (thin_area_ratio * 100).toFixed(2).replace(".", ",");
  return `Le pareti più sottili di ${mm(limit_mm)} mm: ${zones === 1 ? "1 zona" : `${zones} zone`}, il ${share}% della superficie. Possono rompersi o mancare in stampa. `
    + "Punte e spigoli non sono segnati, perché lì lo spessore va sempre a zero. Il programma non ispessisce nulla da solo.";
}

function aboutBase({ quads, side_mm, side_range_mm: [small, large] = [side_mm, side_mm], regular_vertices_ratio, bent_ratio }) {
  const share = (ratio) => (ratio * 100).toFixed(1).replace(".", ",");
  return `La base su cui scolpire: ${quads.toLocaleString("it")} quad con il lato tra ${mm(small)} e ${mm(large)} mm, il ${share(regular_vertices_ratio)}% dei vertici è regolare. `
    // Le cartelle delle versioni precedenti non hanno questo dato.
    + (bent_ratio === undefined ? "" : `Spigoli e rilievi sono smussati sul ${share(bent_ratio)}% della superficie: il file _detailed.obj li riporta quasi tutti.`);
}

function aboutHoles() {
  const counted = (kind) => view.holes.filter((hole) => kindOf(hole) === kind).length;
  const parts = [];
  if (view.through_holes === null) parts.push("I fori passanti si possono contare solo su una superficie chiusa e senza spigoli non-manifold.");
  else if (!view.through_holes) parts.push("Nessun foro passante.");
  else if (view.name === "original") parts.push(`${view.through_holes} fori passanti: ${counted("close")} da chiudere, ${counted("keep")} da tenere.`);
  else {
    parts.push(`${view.through_holes} fori passanti: ${counted("keep")} già nell'originale`);
    if (counted("new")) parts.push(`, ${counted("new")} creati dal voxel`);
    if (counted("close")) parts.push(`, ${counted("close")} che non si riescono a chiudere`);
    parts.push(". Per cambiare le scelte torna all'originale.");
  }
  if (view.zones?.length) {
    const wanted = view.zones.filter(toCheck).length;
    parts.push(`In ${count(view.zones.length, "zona", "zone")} due superfici si toccano a tratti: il programma unisce dove sono quasi a contatto e separa dove si allontanano${wanted ? `, ${wanted} da guardare` : ""}.`);
  }
  if (view.unmeasured) parts.push(`${view.unmeasured} non sono stati misurati e mancano dall'elenco.`);
  if (!view.reliable) parts.push("L'elenco può contenere errori: in qualche punto la superficie si sfiora o attraversa sé stessa.");
  return parts.join(" ").replaceAll(" ,", ",").replaceAll(" .", ".");
}

function drawFocus() {
  const box = $("focus");
  box.hidden = !selected;
  if (!selected) return;
  const text = [`${place(selected.center)}   (mm)`];
  if ($("cut").getAttribute("aria-pressed") === "true") text.push("In arancione: l'interno del materiale, tagliato davanti al punto");
  if (selected.kind === "hole") {
    const hole = view.holes[selected.index];
    text.unshift(`Diametro ${mm(hole.diameter_mm)} mm, larghezza ${mm(hole.width_mm)} mm`);
  }
  if (selected.kind === "zones") {
    const zone = view.zones[selected.index];
    text.unshift(`Zona ${zone.number}: ${count(zone.holes, "foro attorno", "fori attorno")}, superfici vicine per ${mm(zone.area_mm2)} mm²`);
    if (zone.held && zone.choice === "auto") text.push(`Per separarle si taglierebbero ${mm(zone.split_mm2)} mm² di attacchi: il programma non lo fa da solo`);
  }
  box.replaceChildren(...text.map((line) => element("div", { textContent: line })));
}

const [disc, ring] = [true, false].map((full) => {
  const canvas = element("canvas", { width: 64, height: 64 }), pen = canvas.getContext("2d");
  pen.arc(32, 32, 22, 0, 7);
  pen.fillStyle = pen.strokeStyle = "#fff";
  pen.lineWidth = 9;
  if (full) pen.fill();
  else pen.stroke();
  return new THREE.CanvasTexture(canvas);
});

function clear(group) {
  for (const child of [...group.children]) {
    group.remove(child);
    child.geometry?.dispose?.();
    child.material.dispose();
  }
}

function drawMarks() {
  clear(markers);
  clear(loops);
  const colors = { close: colorOf("close"), keep: colorOf("keep"), new: colorOf("new"), seam: colorOf("seam") };
  const mark = (map, color, center, pick) => {
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, color, depthTest: false, sizeAttenuation: false, transparent: true }));
    sprite.position.set(...center);
    sprite.userData.pick = pick;
    sprite.renderOrder = 2;
    markers.add(sprite);
  };
  view.zones?.forEach((zone, index) => mark(ring, colors.seam, zone.center_mm, () => selectSpot("zones", index)));
  view.holes.forEach((hole, index) => {
    const color = colors[kindOf(hole)];
    mark(disc, color, hole.center_mm, () => selectHole(index));
    // Gli anelli si vedono solo da vicino: bastano quelli attorno al punto scelto.
    if (!selected || Math.hypot(...hole.center_mm.map((x, i) => x - selected.center[i])) > selected.radius + hole.diameter_mm / 2) return;
    if (hole.loop_mm < 1e-4) return;
    const curve = new THREE.CatmullRomCurve3(hole.loop.map((point) => new THREE.Vector3(...point)), true);
    const mine = selected.kind === "hole" && selected.index === index;
    const thickness = Math.max(selected.radius * 0.003, hole.diameter_mm * 0.012) * (mine ? 1.8 : 1);
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(curve, Math.min(2000, hole.loop.length * 3), thickness, 6, true),
      new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true }),
    );
    tube.renderOrder = 1;
    loops.add(tube);
  });
}

async function choose(index, defect) {
  if (working) return;
  const hole = view.holes[index];
  // Un clic sulla scelta già fatta a mano torna a quella automatica.
  const value = hole.chosen && hole.defect === defect ? null : defect;
  try {
    const options = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hole: index, defect: value }) };
    Object.assign(hole, await (await fetchOk("/choose", options)).json());
    showSaved();
    draw();
  } catch {
    lost();
  }
}

async function chooseZone(index, choice) {
  const zone = view.zones[index];
  try {
    if (working) return;
    const options = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ zone: index, choice }) };
    Object.assign(zone, await (await fetchOk("/choose", options)).json());
    showSaved();
  } catch {
    lost();
  } finally {
    draw();  // rimette nell'elenco la scelta davvero salvata
  }
}

let working = false;
function showSaved() {
  const { holes, zones = [] } = data.views[0];
  // Un foro da tenere per scelta dell'utente conta anche per le zone attorno.
  const state = (hole) => (zones.length && hole.chosen && !hole.defect ? "kept" : hole.defect);
  const due = !data.applied || holes.some((hole, index) => state(hole) !== data.applied[index])
    || zones.some((zone, index) => zone.choice !== data.applied_zones?.[index]);
  $("apply").disabled = working || !due;
  $("apply").classList.toggle("due", due && !working);
  $("apply").textContent = working ? "Riparazione in corso…" : due ? "Ripara con queste scelte" : "File aggiornato";
  const mine = holes.filter((hole) => hole.chosen).length + zones.filter((zone) => zone.choice !== "auto").length;
  $("saved").textContent = mine ? `${count(mine, "scelta tua salvata", "scelte tue salvate")}.` : "Nessuna modifica alle scelte automatiche.";
}

function showViews() {
  $("views").replaceChildren(...(data.views.length < 2 ? [] : data.views.map((item) => {
    const button = element("button", { type: "button", textContent: item.title, onclick: () => openView(item.name).catch(lost) });
    button.dataset.name = item.name;
    return button;
  })));
}

async function followWork() {
  let work;
  do {
    await new Promise((resolve) => setTimeout(resolve, 700));
    work = await (await fetchOk("/status")).json();
  } while (work.state === "working");
  working = false;
  if (work.error) {
    showSaved();
    $("saved").textContent = `Riparazione non riuscita: ${work.error}`;
    return;
  }
  data = await (await fetchOk("/scene")).json();
  showViews();
  showSaved();
  await openView("result");
}

$("apply").onclick = async () => {
  working = true;
  showSaved();
  $("saved").textContent = "Puoi continuare a guardare il modello. Il prompt mostra i dettagli.";
  try {
    await fetchOk("/apply", { method: "POST" });
    await followWork();
  } catch {
    lost();
  }
};

// --- comandi -----------------------------------------------------------------------------

const toggle = (id) => {
  const on = $(id).getAttribute("aria-pressed") !== "true";
  $(id).setAttribute("aria-pressed", on);
  return on;
};
$("whole").onclick = () => {
  request++;
  selected = null;
  setCut(false);
  zone.radius.value = 0;
  patchMesh = swap(patchMesh);
  draw();
  showWhole();
};
$("ghost").onclick = () => {
  const on = toggle("ghost");
  for (const material of [lightMaterial, patchMaterial]) {
    Object.assign(material, { transparent: on, opacity: on ? 0.22 : 1, depthWrite: !on });
    material.needsUpdate = true;
  }
};
function setCut(on) {
  $("cut").setAttribute("aria-pressed", on);
  $("depth").hidden = !on;
  $("depth").value = 0;
  for (const material of [lightMaterial, patchMaterial, wireMaterial]) {
    material.clippingPlanes = on ? [cutPlane] : null;
    material.needsUpdate = true;
  }
  drawFocus();
}
$("cut").onclick = () => setCut($("cut").getAttribute("aria-pressed") !== "true");
renderer.localClippingEnabled = true;
$("done").onclick = async () => {
  try {
    await fetchOk("/done", { method: "POST" });
    view = null;  // ferma il disegno
    document.body.replaceChildren(element("p", { textContent: "Scelte salvate. Puoi chiudere questa scheda.", style: "padding: 24px" }));
  } catch {
    lost();
  }
};
addEventListener("keydown", (event) => {
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
  if (!step || !view?.holes.length || event.target.type === "range") return;
  event.preventDefault();
  const index = selected?.kind === "hole" ? selected.index + step : 0;
  if (view.holes[index]) selectHole(index);
});

function pointer(event) {
  const box = renderer.domElement.getBoundingClientRect();
  return { x: event.clientX - box.left, y: event.clientY - box.top, box };
}
let pressed = null;
renderer.domElement.addEventListener("pointerdown", (event) => {
  flight = null;
  pressed = [event.clientX, event.clientY];
});
renderer.domElement.addEventListener("click", (event) => {
  if (!pressed || Math.hypot(event.clientX - pressed[0], event.clientY - pressed[1]) > 4) return;
  const { x, y, box } = pointer(event);
  let best = null;
  for (const marker of markers.children) {
    if (!marker.visible) continue;
    const seen = marker.position.clone().project(camera);
    const distance = Math.hypot((seen.x + 1) / 2 * box.width - x, (1 - seen.y) / 2 * box.height - y);
    if (seen.z < 1 && distance < 12 && (!best || distance < best.distance)) best = { distance, pick: marker.userData.pick };
  }
  best?.pick();
});
renderer.domElement.addEventListener("dblclick", (event) => {
  if (!lightMesh) return;
  const { x, y, box } = pointer(event);
  const ray = new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(x / box.width * 2 - 1, 1 - y / box.height * 2), camera);
  const cut = $("cut").getAttribute("aria-pressed") === "true";
  // Vale solo ciò che si vede: niente parti tagliate, e nella zona solo il dettaglio.
  const hit = ray.intersectObjects([lightMesh, patchMesh].filter(Boolean)).find(({ point, object }) =>
    (!cut || cutPlane.distanceToPoint(point) >= 0) && (point.distanceTo(zone.center.value) < zone.radius.value) === (object === patchMesh));
  if (hit) select("point", 0, hit.point.toArray(), 0.8);
});

function frame(now) {
  requestAnimationFrame(frame);
  if (!view) return;
  const { clientWidth: width, clientHeight: height } = $("stage");
  const ratio = renderer.getPixelRatio();
  if (renderer.domElement.width !== Math.floor(width * ratio) || renderer.domElement.height !== Math.floor(height * ratio)) {
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
  }
  if (flight) advance(now);
  controls.update();
  const distance = camera.position.distanceTo(controls.target);
  camera.near = distance * 0.02;
  camera.far = distance + size * 2;
  camera.updateProjectionMatrix();
  lamp.position.copy(camera.position).addScaledVector(camera.up, distance * 0.4);
  lamp.target.position.copy(controls.target);
  const direction = controls.target.clone().sub(camera.position).normalize();
  const anchor = selected ? new THREE.Vector3(...selected.center) : new THREE.Vector3(...view.low_mm).add(new THREE.Vector3(...view.high_mm)).divideScalar(2);
  const range = selected ? selected.radius : size / 2;
  cutPlane.setFromNormalAndCoplanarPoint(direction, anchor.addScaledVector(direction, Number($("depth").value) * range));
  const dot = 26 / height * 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  for (const marker of markers.children) {
    marker.scale.setScalar(dot);
    // Da vicino il segno coprirebbe il foro: lì resta l'anello.
    marker.visible = !selected || marker.position.distanceTo(new THREE.Vector3(...selected.center)) > selected.radius;
  }
  renderer.render(scene, camera);
}

try {
  data = await (await fetchOk("/scene")).json();
  document.title = `Revisione di ${data.model}`;
  $("model").textContent = data.model;
  showViews();
  showSaved();
  await openView("original");
  requestAnimationFrame(frame);
} catch (error) {
  console.error(error);
  lost();
}
