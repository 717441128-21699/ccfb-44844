// 印泥/纸张分割 (CPU 参考实现, 与 WebGL2 着色器同一套特征公式)。
// 特征: 红/纸色对抗色度 rc = R - (G+B)/2 + 局部颗粒能量 (rc 的 5x5 方差)。
// 颜色相近的淡印靠颗粒与自适应 Otsu 阈值分清。
import type { PhotoInput } from '../types';
import { resizeRGBA } from '../imageutil';

export interface ColorStats {
  paper: [number, number, number];
  paperRc: number;
  tRed: number;      // Otsu 红度阈值
  grainMedian: number;
}

export interface Segmentation {
  prob: Float32Array;
  mask: Uint8Array;
  width: number;
  height: number;
  stats: ColorStats;
  red: Float32Array;
  grain: Float32Array;
}

const clamp = (v: number, a: number, b: number) => v < a ? a : v > b ? b : v;
const smoothstep = (e0: number, e1: number, x: number) => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

function medianHist(hist: Float64Array | number[], total: number): number {
  let acc = 0;
  const half = total / 2;
  for (let i = 0; i < hist.length; i++) { acc += hist[i]; if (acc >= half) return i; }
  return 0;
}

/** 估计纸色 (边框中位数) 与红度 Otsu 阈值 / 颗粒中位数; 供 WebGL uniform 使用 */
export function computeColorStats(data: Uint8ClampedArray | Uint8Array, W: number, H: number): ColorStats {
  const b = Math.max(6, Math.floor(Math.min(W, H) * 0.05));
  const hR = new Array(256).fill(0), hG = new Array(256).fill(0), hB = new Array(256).fill(0);
  let borderCount = 0;
  const inBorder = (x: number, y: number) => x < b || y < b || x >= W - b || y >= H - b;
  for (let y = 0; y < H; y += 2) {
    for (let x = 0; x < W; x += 2) {
      if (!inBorder(x, y)) continue;
      const i = (y * W + x) * 4;
      hR[data[i]]++; hG[data[i + 1]]++; hB[data[i + 2]]++;
      borderCount++;
    }
  }
  // 边框样本不足时用全图
  if (borderCount < 200) {
    hR.fill(0); hG.fill(0); hB.fill(0);
    for (let i = 0; i < W * H; i += 3) { hR[data[i * 4]]++; hG[data[i * 4 + 1]]++; hB[data[i * 4 + 2]]++; }
    borderCount = Math.floor(W * H / 3);
  }
  const pR = medianHist(hR, borderCount), pG = medianHist(hG, borderCount), pB = medianHist(hB, borderCount);
  const paperRc = pR - (pG + pB) / 2;

  // rc 直方图 (范围 [-60,170],  bin=1)
  const LO = -60, HI = 170, BINS = HI - LO + 1;
  const hist = new Float64Array(BINS);
  let n = 0;
  for (let y = 0; y < H; y += 2) {
    for (let x = 0; x < W; x += 2) {
      const i = (y * W + x) * 4;
      const rc = data[i] - (data[i + 1] + data[i + 2]) / 2;
      const bin = clamp(Math.round(rc - LO), 0, BINS - 1);
      hist[bin]++; n++;
    }
  }
  // Otsu
  let sumAll = 0;
  for (let i = 0; i < BINS; i++) sumAll += i * hist[i];
  let wB = 0, sumB = 0, bestVar = -1, bestT = 0;
  for (let t = 0; t < BINS; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    sumB += t * hist[t];
    const wF = n - wB;
    if (wF === 0) continue;
    const mB = sumB / wB, mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > bestVar) { bestVar = between; bestT = t; }
  }
  const tRed = bestT + LO;

  return { paper: [pR, pG, pB], paperRc, tRed, grainMedian: 7 };
}

/** 计算 rc 局部颗粒能量 (5x5 方差) */
function computeGrain(red: Float32Array, W: number, H: number): Float32Array {
  const win = 2;
  const out = new Float32Array(W * H);
  // 积分图
  const ii = new Float64Array((W + 1) * (H + 1));
  const ii2 = new Float64Array((W + 1) * (H + 1));
  for (let y = 0; y < H; y++) {
    let rowS = 0, rowS2 = 0;
    for (let x = 0; x < W; x++) {
      const v = red[y * W + x];
      rowS += v; rowS2 += v * v;
      ii[(y + 1) * (W + 1) + (x + 1)] = ii[y * (W + 1) + (x + 1)] + rowS;
      ii2[(y + 1) * (W + 1) + (x + 1)] = ii2[y * (W + 1) + (x + 1)] + rowS2;
    }
  }
  const rect = (I: Float64Array, x0: number, y0: number, x1: number, y1: number) =>
    I[(y1 + 1) * (W + 1) + (x1 + 1)] - I[y0 * (W + 1) + (x1 + 1)]
    - I[(y1 + 1) * (W + 1) + x0] + I[y0 * (W + 1) + x0];
  for (let y = 0; y < H; y++) {
    const y0 = Math.max(0, y - win), y1 = Math.min(H - 1, y + win);
    for (let x = 0; x < W; x++) {
      const x0 = Math.max(0, x - win), x1 = Math.min(W - 1, x + win);
      const cnt = (x1 - x0 + 1) * (y1 - y0 + 1);
      const s = rect(ii, x0, y0, x1, y1);
      const s2 = rect(ii2, x0, y0, x1, y1);
      const mean = s / cnt;
      const variance = Math.max(0, s2 / cnt - mean * mean);
      out[y * W + x] = Math.sqrt(variance);
    }
  }
  return out;
}

export function segmentPhoto(input: PhotoInput | { width: number; height: number; data: Uint8ClampedArray | Uint8Array }, maxDim = 1024): Segmentation {
  let data = input.data;
  let W = input.width, H = input.height;
  if (Math.max(W, H) > maxDim) {
    const q = maxDim / Math.max(W, H);
    const nW = Math.round(W * q), nH = Math.round(H * q);
    data = resizeRGBA(data as Uint8ClampedArray, W, H, nW, nH);
    W = nW; H = nH;
  }
  const stats = computeColorStats(data, W, H);
  const red = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const o = i * 4;
    red[i] = data[o] - (data[o + 1] + data[o + 2]) / 2;
  }
  const grain = computeGrain(red, W, H);

  const prob = new Float32Array(W * H);
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const rc = red[i];
    const g = grain[i];
    const pColor = smoothstep(stats.tRed - 10, stats.tRed + 14, rc);
    const gN = clamp((g - 5) / 15, 0, 1);
    // 颜色为主, 颗粒在颜色模糊带内加权 (淡印靠颗粒确认)
    let p = 0.86 * pColor + 0.10 * gN + 0.12 * pColor * gN;
    // 极度接近纸色且无颗粒 -> 压低
    if (rc < stats.tRed - 14) p *= 0.35;
    p = clamp(p, 0, 1);
    prob[i] = p;
    mask[i] = p >= 0.5 ? 1 : 0;
  }
  return { prob, mask, width: W, height: H, stats, red, grain };
}
