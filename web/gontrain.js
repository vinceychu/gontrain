// Plain ES module. No dependencies. Wraps the C ABI in gontrain.wasm.
//
// Serve this directory over HTTP (`python3 -m http.server`) and open index.html.
// fetch() of the wasm file does not work from a file:// page.

let wasm;

function memory() {
  return wasm.memory;
}

function readString(ptr) {
  if (!ptr) throw new Error("gontrain returned a null pointer");
  const bytes = new Uint8Array(memory().buffer);
  let n = 0;
  while (bytes[ptr + n] !== 0) n++;
  const text = new TextDecoder().decode(bytes.subarray(ptr, ptr + n));
  wasm.gt_free(ptr, n + 1);
  return text;
}

function parseJson(ptr) {
  return JSON.parse(readString(ptr));
}

export async function init(url = "gontrain.wasm") {
  const bytes = await fetch(url).then((r) => {
    if (!r.ok) throw new Error(`failed to fetch ${url}: ${r.status}`);
    return r.arrayBuffer();
  });
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasm = instance.exports;
  return wasm;
}

export function newGame(size, komi) {
  const id = wasm.gt_new(size, komi);
  if (!id) throw new Error("gt_new failed");
  return id;
}

export function play(game, point) {
  return parseJson(wasm.gt_play(game, point));
}

export function genmove(game, visits) {
  return parseJson(wasm.gt_genmove(game, visits));
}

export function analyze(game, visits) {
  return parseJson(wasm.gt_analyze(game, visits));
}

export function passPoint(size) {
  return size * size;
}

/** Copy `bytes` into wasm memory and replace the embedded net. Returns 0 on success. */
export function loadNet(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const ptr = wasm.gt_alloc(u8.length);
  if (!ptr) throw new Error("gt_alloc failed");
  new Uint8Array(memory().buffer).set(u8, ptr);
  const rc = wasm.gt_load_net(ptr, u8.length);
  wasm.gt_free(ptr, u8.length);
  return rc;
}
