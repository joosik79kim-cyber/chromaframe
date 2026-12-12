/**
 * ChromaFrame v1.0 — Core Protocol & Camera Decoder (JavaScript)
 * Bit-exact compatible with chromaframe_core.py
 */

export const MODE_BALANCED = 1;
export const MODE_FAST = 2;
export const MODE_ULTRA = 3;

export const RS_BODY_NSYM = 50;
export const RS_BODY_N = 255;
export const RS_BODY_K = 205;
export const RS_HDR_NSYM = 16;
export const RS_HDR_TOTAL = 32;

export const FAST_ANCHOR_XS = [16, 40, 64, 88, 112, 136];
export const FAST_ANCHOR_YS = [16, 40, 64];

export const SYNC_COLORS = [
  [0, 0, 0],
  [255, 0, 0],
  [0, 255, 0],
  [255, 255, 255],
];

export const MODES = {
  [MODE_BALANCED]: {
    modeId: MODE_BALANCED,
    name: "Balanced (8-Color)",
    gridW: 96,
    gridH: 54,
    bitsPerCell: 3,
    numColors: 8,
    hasLocalAnchors: false,
    hasNotches: false,
    blockSize: 1400,
  },
  [MODE_FAST]: {
    modeId: MODE_FAST,
    name: "Fast (16-Color + Anchors)",
    gridW: 160,
    gridH: 90,
    bitsPerCell: 4,
    numColors: 16,
    hasLocalAnchors: true,
    hasNotches: false,
    blockSize: 5300,
  },
  [MODE_ULTRA]: {
    modeId: MODE_ULTRA,
    name: "Ultra (8-Color + Notches)",
    gridW: 160,
    gridH: 90,
    bitsPerCell: 5,
    numColors: 8,
    hasLocalAnchors: false,
    hasNotches: true,
    blockSize: 6800,
  },
};

// ============================================================================
// 1. Mulberry32 PRNG & CRC-16/CCITT-FALSE (Bit-Exact with Python)
// ============================================================================

export class Mulberry32 {
  constructor(seed) {
    this.state = seed >>> 0;
  }
  nextU32() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
    t = (t ^ (t + Math.imul(t ^ (t >>> 7), t | 61))) >>> 0;
    return (t ^ (t >>> 14)) >>> 0;
  }
  nextFloat() {
    return this.nextU32() / 4294967296.0;
  }
}

export function crc16CCITT(bytes) {
  let crc = 0xffff;
  for (let i = 0; i < bytes.length; i++) {
    crc ^= bytes[i] << 8;
    for (let b = 0; b < 8; b++) {
      if (crc & 0x8000) crc = ((crc << 1) ^ 0x1021) & 0xffff;
      else crc = (crc << 1) & 0xffff;
    }
  }
  return crc;
}

// ============================================================================
// 2. GF(2^8) Reed-Solomon Decoder (poly = 0x11D, fcr = 0)
// ============================================================================

const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
(function initGF() {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) GF_EXP[i] = GF_EXP[i - 255];
})();

function gfMul(x, y) {
  return x === 0 || y === 0 ? 0 : GF_EXP[GF_LOG[x] + GF_LOG[y]];
}
function gfDiv(x, y) {
  if (x === 0) return 0;
  return GF_EXP[(GF_LOG[x] + 255 - GF_LOG[y]) % 255];
}
function gfPolyMul(p, q) {
  const r = new Uint8Array(p.length + q.length - 1);
  for (let j = 0; j < q.length; j++) {
    const qj = q[j];
    if (qj === 0) continue;
    const lq = GF_LOG[qj];
    for (let i = 0; i < p.length; i++) {
      const pi = p[i];
      if (pi !== 0) r[i + j] ^= GF_EXP[GF_LOG[pi] + lq];
    }
  }
  return r;
}
function gfPolyEval(poly, x) {
  let y = poly[0];
  for (let i = 1; i < poly.length; i++) y = gfMul(y, x) ^ poly[i];
  return y;
}

export function rsDecodeBlock(msgIn, nsym) {
  const msg = new Uint8Array(msgIn);
  const synd = new Uint8Array(nsym);
  let hasErr = false;
  for (let i = 0; i < nsym; i++) {
    const s = gfPolyEval(msg, GF_EXP[i]);
    synd[i] = s;
    if (s !== 0) hasErr = true;
  }
  if (!hasErr) return msg.subarray(0, msg.length - nsym);

  // Berlekamp-Massey
  let errLoc = [1];
  let oldLoc = [1];
  for (let i = 0; i < nsym; i++) {
    let delta = synd[i];
    for (let j = 1; j < errLoc.length; j++) {
      delta ^= gfMul(errLoc[errLoc.length - 1 - j], synd[i - j]);
    }
    oldLoc.push(0);
    if (delta !== 0) {
      if (oldLoc.length > errLoc.length) {
        const newLoc = oldLoc.map((c) => gfMul(c, delta));
        const invD = gfDiv(1, delta);
        oldLoc = errLoc.map((c) => gfMul(c, invD));
        errLoc = newLoc;
      }
      if (oldLoc.length > errLoc.length) {
        errLoc = new Array(oldLoc.length - errLoc.length).fill(0).concat(errLoc);
      }
      const off = errLoc.length - oldLoc.length;
      for (let j = 0; j < oldLoc.length; j++) {
        errLoc[off + j] ^= gfMul(oldLoc[j], delta);
      }
    }
  }

  while (errLoc.length > 1 && errLoc[0] === 0) errLoc.shift();
  const errs = errLoc.length - 1;
  if (errs * 2 > nsym) return null;

  // Chien search
  const n = msg.length;
  const errPos = [];
  for (let i = 0; i < n; i++) {
    if (gfPolyEval(errLoc, GF_EXP[i]) === 0) errPos.push(n - 1 - i);
  }
  if (errPos.length !== errs) return null;

  // Forney
  const syndRev = new Uint8Array(nsym);
  for (let i = 0; i < nsym; i++) syndRev[i] = synd[nsym - 1 - i];
  const fullEval = gfPolyMul(syndRev, errLoc);
  const errEval = fullEval.subarray(fullEval.length - nsym);

  const X = errPos.map((p) => GF_EXP[n - 1 - p]);
  for (let i = 0; i < errs; i++) {
    const Xi = X[i];
    const XiInv = gfDiv(1, Xi);
    let denom = 1;
    for (let j = 0; j < errs; j++) {
      if (j !== i) denom = gfMul(denom, 1 ^ gfMul(X[j], XiInv));
    }
    if (denom === 0) return null;
    const num = gfPolyEval(errEval, XiInv);
    const mag = gfMul(Xi, gfDiv(num, denom));
    msg[errPos[i]] ^= mag;
  }

  for (let i = 0; i < nsym; i++) {
    if (gfPolyEval(msg, GF_EXP[i]) !== 0) return null;
  }
  return msg.subarray(0, msg.length - nsym);
}

export function rsDecodeStream(encoded, expectedDataLen) {
  const out = new Uint8Array(expectedDataLen);
  let pos = 0;
  let outPos = 0;
  let rem = expectedDataLen;
  while (rem > 0) {
    const dlen = Math.min(RS_BODY_K, rem);
    const blen = dlen + RS_BODY_NSYM;
    if (pos + blen > encoded.length) return null;
    const dec = rsDecodeBlock(encoded.subarray(pos, pos + blen), RS_BODY_NSYM);
    if (!dec) return null;
    out.set(dec, outPos);
    pos += blen;
    outPos += dlen;
    rem -= dlen;
  }
  return out;
}

// ============================================================================
// 3. Systematic LT Fountain Decoder
// ============================================================================

export function ltDropletIndices(seed, k) {
  if (k <= 1) return [0];
  if (seed < k) return [seed];

  const rngSeed = (Math.imul(seed, 2654435761) ^ 0x9e3779b9) >>> 0;
  const rng = new Mulberry32(rngSeed);
  const u = rng.nextFloat();
  let deg;
  if (u < 0.08) deg = 1;
  else if (u < 0.56) deg = 2;
  else if (u < 0.76) deg = 3;
  else if (u < 0.88) deg = 4;
  else if (u < 0.94) deg = Math.min(k, 8);
  else deg = Math.min(k, Math.max(2, Math.round(Math.sqrt(k))));
  deg = Math.min(deg, k);

  const chosen = new Set();
  while (chosen.size < deg) {
    chosen.add(rng.nextU32() % k);
  }
  return Array.from(chosen).sort((a, b) => a - b);
}

export class FountainDecoder {
  constructor(k, totalBytes, blockSize) {
    this.k = k;
    this.totalBytes = totalBytes;
    this.blockSize = blockSize;
    this.solved = new Map();
    this.pending = [];
    this.seenSeeds = new Set();
  }
  get progress() {
    return this.solved.size / Math.max(1, this.k);
  }
  get isComplete() {
    return this.solved.size === this.k;
  }
  addDroplet(seed, data) {
    if (this.isComplete || this.seenSeeds.has(seed)) return this.isComplete;
    this.seenSeeds.add(seed);
    const idxs = new Set(ltDropletIndices(seed, this.k));
    const vec = new Uint8Array(data);

    for (const sIdx of Array.from(idxs)) {
      const blk = this.solved.get(sIdx);
      if (blk) {
        for (let i = 0; i < vec.length; i++) vec[i] ^= blk[i];
        idxs.delete(sIdx);
      }
    }
    if (idxs.size === 0) return this.isComplete;
    if (idxs.size === 1) {
      this._solveBlock(idxs.values().next().value, vec);
    } else {
      this.pending.push({ idxs, vec });
    }
    return this.isComplete;
  }
  _solveBlock(idx, vec) {
    const queue = [[idx, vec]];
    while (queue.length > 0) {
      const [curI, curV] = queue.pop();
      if (this.solved.has(curI)) continue;
      this.solved.set(curI, curV);
      const nextPending = [];
      for (const item of this.pending) {
        if (item.idxs.has(curI)) {
          for (let i = 0; i < item.vec.length; i++) item.vec[i] ^= curV[i];
          item.idxs.delete(curI);
        }
        if (item.idxs.size === 1) {
          queue.push([item.idxs.values().next().value, item.vec]);
        } else if (item.idxs.size > 1) {
          nextPending.push(item);
        }
      }
      this.pending = nextPending;
    }
  }
  reconstruct() {
    if (!this.isComplete) return null;
    const out = new Uint8Array(this.k * this.blockSize);
    for (let i = 0; i < this.k; i++) {
      out.set(this.solved.get(i), i * this.blockSize);
    }
    return out.subarray(0, this.totalBytes);
  }
}

// ============================================================================
// 4. CF1 Container Unpacker (with SHA-256 verification)
// ============================================================================

export async function unpackCF1(blob) {
  if (blob.length < 40) throw new Error("CF1 blob too short");
  const view = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  if (blob[0] !== 0x43 || blob[1] !== 0x46 || blob[2] !== 1) {
    throw new Error("Invalid CF1 header");
  }
  const count = blob[3];
  const bodyLen = view.getUint32(4, false);
  const expectedSha = blob.subarray(8, 40);
  const body = blob.subarray(40, 40 + bodyLen);
  if (body.length !== bodyLen) throw new Error("CF1 truncated body");

  if (globalThis.crypto && globalThis.crypto.subtle) {
    const hashBuf = await globalThis.crypto.subtle.digest("SHA-256", body);
    const actualSha = new Uint8Array(hashBuf);
    for (let i = 0; i < 32; i++) {
      if (actualSha[i] !== expectedSha[i]) throw new Error("CF1 SHA-256 mismatch");
    }
  }

  const decoder = new TextDecoder("utf-8");
  const files = [];
  let pos = 0;
  const bView = new DataView(body.buffer, body.byteOffset, body.byteLength);
  for (let i = 0; i < count; i++) {
    const nlen = body[pos++];
    const name = decoder.decode(body.subarray(pos, pos + nlen));
    pos += nlen;
    const flen = bView.getUint32(pos, false);
    pos += 4;
    const bytes = body.slice(pos, pos + flen);
    pos += flen;
    files.push({ name, bytes });
  }
  return files;
}

// ============================================================================
// 5. Mode Layout & Byte-Level Frame Decoder
// ============================================================================

const LAYOUT_CACHE = {};

export function getModeLayout(modeId) {
  if (LAYOUT_CACHE[modeId]) return LAYOUT_CACHE[modeId];
  const cfg = MODES[modeId];
  const { gridW: W, gridH: H } = cfg;
  const reserved = new Uint8Array(W * H);
  const markRect = (x0, y0, w, h) => {
    for (let y = y0; y < y0 + h; y++) {
      for (let x = x0; x < x0 + w; x++) reserved[y * W + x] = 1;
    }
  };

  // Fiducials
  markRect(0, 0, 6, 6);
  markRect(W - 6, 0, 6, 6);
  markRect(0, H - 6, 6, 6);
  markRect(W - 6, H - 6, 6, 6);
  // S1 & S2
  markRect(6, 0, 2, 2);
  markRect(W - 8, H - 2, 2, 2);
  // Global calibration strip
  markRect(8, 0, 2 * cfg.numColors, 2);
  // Timing borders
  markRect(0, 0, W, 1);
  markRect(0, H - 1, W, 1);
  markRect(0, 0, 1, H);
  markRect(W - 1, 0, 1, H);
  // Local 4x4 anchors (Fast mode)
  if (cfg.hasLocalAnchors) {
    for (const ay of FAST_ANCHOR_YS) {
      for (const ax of FAST_ANCHOR_XS) markRect(ax, ay, 4, 4);
    }
  }

  const xs = [];
  const ys = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (!reserved[y * W + x]) {
        xs.push(x);
        ys.push(y);
      }
    }
  }

  const rawCap = Math.floor((xs.length * cfg.bitsPerCell) / 8);
  const perm = new Int32Array(rawCap);
  for (let i = 0; i < rawCap; i++) perm[i] = i;
  const rng = new Mulberry32((0xcf012026 ^ modeId) >>> 0);
  for (let i = rawCap - 1; i > 0; i--) {
    const j = rng.nextU32() % (i + 1);
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }

  const layout = {
    xs: new Int32Array(xs),
    ys: new Int32Array(ys),
    perm,
    rawCap,
  };
  LAYOUT_CACHE[modeId] = layout;
  return layout;
}

export function decodeFrameBytes(modeId, interleaved) {
  const cfg = MODES[modeId];
  const { perm, rawCap } = getModeLayout(modeId);
  if (interleaved.length < rawCap) return null;

  const plain = new Uint8Array(rawCap);
  for (let i = 0; i < rawCap; i++) plain[i] = interleaved[perm[i]];

  const hdr = rsDecodeBlock(plain.subarray(0, RS_HDR_TOTAL), RS_HDR_NSYM);
  if (!hdr) return null;
  const hv = new DataView(hdr.buffer, hdr.byteOffset, hdr.byteLength);
  if (hdr[0] !== 0xcf || hdr[1] !== modeId) return null;
  if (crc16CCITT(hdr.subarray(0, 14)) !== hv.getUint16(14, false)) return null;

  const sessionId = hv.getUint16(2, false);
  const totalBlocks = hv.getUint16(4, false);
  const dropletSeed = hv.getUint16(6, false);
  const totalBytes = hv.getUint32(8, false);

  const body = rsDecodeStream(plain.subarray(RS_HDR_TOTAL), cfg.blockSize);
  if (!body) return null;

  return { modeId, sessionId, totalBlocks, dropletSeed, totalBytes, dropletData: body };
}

// ============================================================================
// 6. Camera Image Sampling, Homography & Color/Notch Decoding
// ============================================================================

function rgbToYCbCr(r, g, b) {
  return [
    0.299 * r + 0.587 * g + 0.114 * b,
    -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0,
    0.5 * r - 0.418688 * g - 0.081312 * b + 128.0,
  ];
}

const SYNC_YCC = SYNC_COLORS.map(([r, g, b]) => rgbToYCbCr(r, g, b));

/**
 * Solve 3x3 homography mapping 4 grid-space points `srcPts` to 4 image-pixel points `dstPts`.
 */
export function computeHomographyPts(srcPts, dstPts) {
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = srcPts[i];
    const [u, v] = dstPts[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const n = 8;
  for (let i = 0; i < n; i++) {
    let maxR = i;
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(A[r][i]) > Math.abs(A[maxR][i])) maxR = r;
    }
    [A[i], A[maxR]] = [A[maxR], A[i]];
    [b[i], b[maxR]] = [b[maxR], b[i]];
    const piv = A[i][i];
    if (Math.abs(piv) < 1e-9) return null;
    for (let c = i; c < n; c++) A[i][c] /= piv;
    b[i] /= piv;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = A[r][i];
      for (let c = i; c < n; c++) A[r][c] -= f * A[i][c];
      b[r] -= f * b[i];
    }
  }
  return [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 1];
}

export function computeHomography(W, H, corners, areFiducialCenters = false) {
  const inset = areFiducialCenters ? 3.0 : 0.0;
  const src = [
    [inset, inset],
    [W - inset, inset],
    [W - inset, H - inset],
    [inset, H - inset],
  ];
  return computeHomographyPts(src, corners);
}

function sampleRGB(rgba, imgW, imgH, gx, gy, Hmat) {
  const denom = Hmat[6] * gx + Hmat[7] * gy + Hmat[8];
  const px = Math.round((Hmat[0] * gx + Hmat[1] * gy + Hmat[2]) / denom);
  const py = Math.round((Hmat[3] * gx + Hmat[4] * gy + Hmat[5]) / denom);
  if (px < 0 || py < 0 || px >= imgW || py >= imgH) return [0, 0, 0];
  const idx = (py * imgW + px) * 4;
  return [rgba[idx], rgba[idx + 1], rgba[idx + 2]];
}

function sampleCellYCC(rgba, imgW, imgH, cx, cy, Hmat) {
  // Average 4 sub-samples inside the inner 50% of cell (cx, cy)
  let r = 0, g = 0, b = 0;
  const offs = [
    [0.35, 0.35],
    [0.65, 0.35],
    [0.35, 0.65],
    [0.65, 0.65],
  ];
  for (let i = 0; i < 4; i++) {
    const rgb = sampleRGB(rgba, imgW, imgH, cx + offs[i][0], cy + offs[i][1], Hmat);
    r += rgb[0];
    g += rgb[1];
    b += rgb[2];
  }
  return rgbToYCbCr(r * 0.25, g * 0.25, b * 0.25);
}

/**
 * Decode a ChromaFrame directly from an RGBA ImageData buffer given 4 corner points
 * [TL, TR, BR, BL] in image pixels. If `areFiducialCenters` is true, corners represent
 * the centers of the 4 6x6 fiducials at grid coords (3,3), (W-3,3), (W-3,H-3), (3,H-3).
 */
export function decodeFrameFromRGBA(rgba, imgW, imgH, modeId, corners, areFiducialCenters = false) {
  const cfg = MODES[modeId];
  const { gridW: W, gridH: H } = cfg;
  const Hmat = computeHomography(W, H, corners, areFiducialCenters);
  if (!Hmat) return { status: "homography_fail" };

  // 1. S1 vs S2 Rolling-Shutter Tear Check
  const s1 = sampleCellYCC(rgba, imgW, imgH, 6.5, 0.5, Hmat);
  const s2 = sampleCellYCC(rgba, imgW, imgH, W - 7.5, H - 1.5, Hmat);
  const nearestSync = (ycc) => {
    let best = 0, bestD = 1e18;
    for (let i = 0; i < 4; i++) {
      const d = (SYNC_YCC[i][0] - ycc[0]) ** 2 + (SYNC_YCC[i][1] - ycc[1]) ** 2 + (SYNC_YCC[i][2] - ycc[2]) ** 2;
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  };
  if (nearestSync(s1) !== nearestSync(s2)) {
    return { status: "torn_frame" };
  }

  // 2. Global color calibration strip
  const globalRef = [];
  for (let i = 0; i < cfg.numColors; i++) {
    globalRef.push(sampleCellYCC(rgba, imgW, imgH, 8 + i * 2 + 0.5, 0.5, Hmat));
  }

  // 3. Local 4x4 anchors (Fast mode)
  let localRefs = null;
  if (cfg.hasLocalAnchors) {
    localRefs = [];
    for (let iy = 0; iy < FAST_ANCHOR_YS.length; iy++) {
      const row = [];
      for (let ix = 0; ix < FAST_ANCHOR_XS.length; ix++) {
        const ax = FAST_ANCHOR_XS[ix];
        const ay = FAST_ANCHOR_YS[iy];
        const pal = [];
        for (let dy = 0; dy < 4; dy++) {
          for (let dx = 0; dx < 4; dx++) {
            pal.push(sampleCellYCC(rgba, imgW, imgH, ax + dx, ay + dy, Hmat));
          }
        }
        row.push(pal);
      }
      localRefs.push(row);
    }
  }

  // 4. Sample payload cells & pack into MSB-first bytes
  const { xs, ys, rawCap } = getModeLayout(modeId);
  const interleaved = new Uint8Array(rawCap);
  let bitBuf = 0;
  let bitCnt = 0;
  let byteIdx = 0;

  for (let i = 0; i < xs.length; i++) {
    const cx = xs[i];
    const cy = ys[i];
    let sym = 0;

    if (cfg.hasLocalAnchors) {
      // Nearest local 4x4 anchor
      let bestIx = 0, minDx = 1e9;
      for (let k = 0; k < FAST_ANCHOR_XS.length; k++) {
        const d = Math.abs(cx - (FAST_ANCHOR_XS[k] + 1.5));
        if (d < minDx) { minDx = d; bestIx = k; }
      }
      let bestIy = 0, minDy = 1e9;
      for (let k = 0; k < FAST_ANCHOR_YS.length; k++) {
        const d = Math.abs(cy - (FAST_ANCHOR_YS[k] + 1.5));
        if (d < minDy) { minDy = d; bestIy = k; }
      }
      const refPal = localRefs[bestIy][bestIx];
      const ycc = sampleCellYCC(rgba, imgW, imgH, cx, cy, Hmat);
      let bestD = 1e18;
      for (let c = 0; c < 16; c++) {
        const d = (refPal[c][0] - ycc[0]) ** 2 + (refPal[c][1] - ycc[1]) ** 2 + (refPal[c][2] - ycc[2]) ** 2;
        if (d < bestD) { bestD = d; sym = c; }
      }
    } else if (cfg.hasNotches) {
      // Base color from TR + BL clean corners
      const tr = sampleRGB(rgba, imgW, imgH, cx + 0.75, cy + 0.25, Hmat);
      const bl = sampleRGB(rgba, imgW, imgH, cx + 0.25, cy + 0.75, Hmat);
      const baseYcc = rgbToYCbCr((tr[0] + bl[0]) * 0.5, (tr[1] + bl[1]) * 0.5, (tr[2] + bl[2]) * 0.5);
      let cIdx = 0, bestD = 1e18;
      for (let c = 0; c < 8; c++) {
        const d = (globalRef[c][0] - baseYcc[0]) ** 2 + (globalRef[c][1] - baseYcc[1]) ** 2 + (globalRef[c][2] - baseYcc[2]) ** 2;
        if (d < bestD) { bestD = d; cIdx = c; }
      }
      const luma = (rgb) => 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
      const baseL = baseYcc[0];
      const dTL = Math.abs(baseL - luma(sampleRGB(rgba, imgW, imgH, cx + 0.25, cy + 0.25, Hmat)));
      const dBR = Math.abs(baseL - luma(sampleRGB(rgba, imgW, imgH, cx + 0.75, cy + 0.75, Hmat)));
      const dCT = Math.abs(baseL - luma(sampleRGB(rgba, imgW, imgH, cx + 0.5, cy + 0.5, Hmat)));
      let notch = 0;
      const maxD = Math.max(dTL, dBR, dCT);
      if (maxD > 32.0) {
        if (dTL >= dBR && dTL >= dCT) notch = 1;
        else if (dBR >= dTL && dBR >= dCT) notch = 2;
        else notch = 3;
      }
      sym = (cIdx << 2) | notch;
    } else {
      const ycc = sampleCellYCC(rgba, imgW, imgH, cx, cy, Hmat);
      let bestD = 1e18;
      for (let c = 0; c < 8; c++) {
        const d = (globalRef[c][0] - ycc[0]) ** 2 + (globalRef[c][1] - ycc[1]) ** 2 + (globalRef[c][2] - ycc[2]) ** 2;
        if (d < bestD) { bestD = d; sym = c; }
      }
    }

    bitBuf = (bitBuf << cfg.bitsPerCell) | sym;
    bitCnt += cfg.bitsPerCell;
    while (bitCnt >= 8 && byteIdx < rawCap) {
      bitCnt -= 8;
      interleaved[byteIdx++] = (bitBuf >>> bitCnt) & 0xff;
    }
  }

  const decoded = decodeFrameBytes(modeId, interleaved);
  if (!decoded) return { status: "rs_fail" };
  return { status: "ok", frame: decoded };
}

/**
 * QR-style 1D ratio-scan fiducial detector for ChromaFrame's 4 corner targets:
 *   - TL (6x6): 1W : 1B : 2W : 1B : 1W
 *   - TR, BR, BL (6x6): 1W : 4B : 1W
 *
 * Returns { centers: [TL, TR, BR, BL] | null, found: [tl, tr, br, bl] } where each
 * detected fiducial is [cx, cy] in image pixel coordinates (exact grid (3,3), (W-3,3), etc.).
 */
export function detectFiducialCorners(rgba, imgW, imgH) {
  const luma = new Uint8Array(imgW * imgH);
  for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
    luma[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >>> 8;
  }

  const halfX = imgW >> 1;
  const halfY = imgH >> 1;

  function localThresh(x0, x1, y0, y1) {
    let mn = 255, mx = 0;
    for (let y = y0; y < y1; y += 6) {
      const ro = y * imgW;
      for (let x = x0; x < x1; x += 6) {
        const v = luma[ro + x];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
    return mx - mn < 35 ? -1 : (mn + mx) * 0.48;
  }

  function verifyVertical(cx, yHint, totW, thresh, isTL) {
    const r = Math.min(imgH - 1, Math.round(totW * 1.1));
    const yStart = Math.max(0, yHint - r);
    const yEnd = Math.min(imgH - 1, yHint + r);
    const runs = [];
    let curVal = luma[yStart * imgW + cx] > thresh ? 1 : 0;
    let curStart = yStart;
    for (let y = yStart + 1; y <= yEnd; y++) {
      const v = luma[y * imgW + cx] > thresh ? 1 : 0;
      if (v !== curVal) {
        runs.push([curVal, curStart, y - curStart]);
        curVal = v;
        curStart = y;
      }
    }
    runs.push([curVal, curStart, yEnd - curStart + 1]);

    if (isTL) {
      for (let i = 0; i + 4 < runs.length; i++) {
        if (runs[i][0] === 1 && runs[i + 1][0] === 0 && runs[i + 2][0] === 1 && runs[i + 3][0] === 0 && runs[i + 4][0] === 1) {
          const w1 = runs[i][2], b1 = runs[i + 1][2], wc = runs[i + 2][2], b2 = runs[i + 3][2], w2 = runs[i + 4][2];
          const tot = w1 + b1 + wc + b2 + w2;
          if (tot < totW * 0.6 || tot > totW * 1.6) continue;
          const u = tot / 6.0;
          if (w1 > 0.3 * u && w1 < 2.2 * u && b1 > 0.3 * u && b1 < 2.2 * u &&
              wc > 0.8 * u && wc < 3.6 * u && b2 > 0.3 * u && b2 < 2.2 * u &&
              w2 > 0.3 * u && w2 < 2.2 * u) {
            return runs[i][1] + tot * 0.5;
          }
        }
      }
    } else {
      for (let i = 0; i + 2 < runs.length; i++) {
        if (runs[i][0] === 1 && runs[i + 1][0] === 0 && runs[i + 2][0] === 1) {
          const w1 = runs[i][2], b = runs[i + 1][2], w2 = runs[i + 2][2];
          const tot = w1 + b + w2;
          if (tot < totW * 0.6 || tot > totW * 1.6) continue;
          const u = tot / 6.0;
          if (w1 > 0.3 * u && w1 < 2.3 * u && w2 > 0.3 * u && w2 < 2.3 * u && b > 2.2 * u && b < 5.2 * u) {
            return runs[i][1] + tot * 0.5;
          }
        }
      }
    }
    return -1;
  }

  function findInQuad(x0, x1, y0, y1, isTL) {
    const thresh = localThresh(x0, x1, y0, y1);
    if (thresh < 0) return null;
    const minTot = Math.max(12, Math.floor(imgW * 0.015));
    const maxTot = Math.floor(imgW * 0.14);
    const hits = [];

    for (let y = y0; y < y1; y += 2) {
      const ro = y * imgW;
      const runs = [];
      let curVal = luma[ro + x0] > thresh ? 1 : 0;
      let curStart = x0;
      for (let x = x0 + 1; x < x1; x++) {
        const v = luma[ro + x] > thresh ? 1 : 0;
        if (v !== curVal) {
          runs.push([curVal, curStart, x - curStart]);
          curVal = v;
          curStart = x;
        }
      }
      runs.push([curVal, curStart, x1 - curStart]);

      if (isTL) {
        for (let i = 0; i + 4 < runs.length; i++) {
          if (runs[i][0] === 1 && runs[i + 1][0] === 0 && runs[i + 2][0] === 1 && runs[i + 3][0] === 0 && runs[i + 4][0] === 1) {
            const w1 = runs[i][2], b1 = runs[i + 1][2], wc = runs[i + 2][2], b2 = runs[i + 3][2], w2 = runs[i + 4][2];
            const tot = w1 + b1 + wc + b2 + w2;
            if (tot < minTot || tot > maxTot) continue;
            const u = tot / 6.0;
            if (w1 > 0.3 * u && w1 < 2.2 * u && b1 > 0.3 * u && b1 < 2.2 * u &&
                wc > 0.8 * u && wc < 3.6 * u && b2 > 0.3 * u && b2 < 2.2 * u &&
                w2 > 0.3 * u && w2 < 2.2 * u) {
              const cx = Math.round(runs[i][1] + tot * 0.5);
              const cy = verifyVertical(cx, y, tot, thresh, true);
              if (cy >= 0) hits.push([cx, cy, tot]);
            }
          }
        }
      } else {
        for (let i = 0; i + 2 < runs.length; i++) {
          if (runs[i][0] === 1 && runs[i + 1][0] === 0 && runs[i + 2][0] === 1) {
            const w1 = runs[i][2], b = runs[i + 1][2], w2 = runs[i + 2][2];
            const tot = w1 + b + w2;
            if (tot < minTot || tot > maxTot) continue;
            const u = tot / 6.0;
            if (w1 > 0.3 * u && w1 < 2.3 * u && w2 > 0.3 * u && w2 < 2.3 * u && b > 2.2 * u && b < 5.2 * u) {
              const cx = Math.round(runs[i][1] + tot * 0.5);
              const cy = verifyVertical(cx, y, tot, thresh, false);
              if (cy >= 0) hits.push([cx, cy, tot]);
            }
          }
        }
      }
    }

    if (hits.length === 0) return null;
    // Cluster hits by proximity and pick the cluster with the most row confirmations
    const clusters = [];
    for (const h of hits) {
      let placed = false;
      for (const cl of clusters) {
        if (Math.hypot(h[0] - cl.sx / cl.n, h[1] - cl.sy / cl.n) < h[2] * 0.6) {
          cl.sx += h[0];
          cl.sy += h[1];
          cl.n++;
          placed = true;
          break;
        }
      }
      if (!placed) clusters.push({ sx: h[0], sy: h[1], n: 1 });
    }
    clusters.sort((a, b) => b.n - a.n);
    const best = clusters[0];
    return [best.sx / best.n, best.sy / best.n];
  }

  const tl = findInQuad(0, halfX, 0, halfY, true);
  const tr = findInQuad(halfX, imgW, 0, halfY, false);
  const br = findInQuad(halfX, imgW, halfY, imgH, false);
  const bl = findInQuad(0, halfX, halfY, imgH, false);
  const found = [tl, tr, br, bl];

  if (!tl || !tr || !br || !bl) {
    return { centers: null, found };
  }

  const topW = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]);
  const botW = Math.hypot(br[0] - bl[0], br[1] - bl[1]);
  const leftH = Math.hypot(bl[0] - tl[0], bl[1] - tl[1]);
  const rightH = Math.hypot(br[0] - tr[0], br[1] - tr[1]);
  const aspect = ((topW + botW) * 0.5) / Math.max(1, (leftH + rightH) * 0.5);
  if (topW < imgW * 0.2 || aspect < 1.1 || aspect > 2.6) {
    return { centers: null, found };
  }
  return { centers: [tl, tr, br, bl], found };
}
