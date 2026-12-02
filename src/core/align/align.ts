// 多张钤印对正 (CPU 参考实现; 浏览器中同一搜索策略的 warp/IoU 评分为 WebGL2 着色器)。
// 流程: 每张照片用外边界最小旋转外接框 + 稳健边直线求四角 -> 归一化相似初值;
// 再以多图中位数共识为目标, 做 4 朝向 x 粗-细网格的 IoU 搜索与两轮联合精修。
import type { Affine } from '../types';
import { affineFromCorrespondences, similarity } from '../geometry';
import { resizeFloat, warpNormToCanon } from '../imageutil';
import type { Pt } from '../types';

export interface AlignPhotoInput {
  id: string;
  prob: Float32Array;
  width: number;
  height: number;
}

export interface AlignPhotoResult {
  id: string;
  T: Affine; // photo 归一化坐标(0..1) -> 规范印面归一化坐标(0..1)
  iou: number;
  quadAngleDeg: number;
}

const SCORE = 160; // 搜索评分分辨率

function percentile(sorted: number[], q: number): number {
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))));
  return sorted[idx];
}

/** 由概率蒙版估计外方印面的归一化变换 (四角 -> 规范正方形) */
export function estimateQuadT(prob: Float32Array, W: number, H: number): { T: Affine; angleDeg: number; area: number } {
  const mask = new Uint8Array(W * H);
  let area = 0;
  for (let i = 0; i < W * H; i++) if (prob[i] > 0.5) { mask[i] = 1; area++; }
  // 边界点
  const Bx: number[] = [], By: number[] = [];
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      if (!mask[i]) continue;
      if (!mask[i - 1] || !mask[i + 1] || !mask[i - W] || !mask[i + W]) { Bx.push(x); By.push(y); }
    }
  }
  if (Bx.length < 500 || area < 2000) {
    return { T: { a: 1, b: 0, c: 0, d: 0, e: 1, f: 0 }, angleDeg: 0, area };
  }
  // 最小旋转外接框: 角度搜索使旋转后 bbox 面积最小
  let bestPhi = 0, bestArea = Infinity;
  const evalPhi = (phiDeg: number) => {
    const phi = phiDeg * Math.PI / 180;
    const cs = Math.cos(phi), sn = Math.sin(phi);
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (let k = 0; k < Bx.length; k++) {
      const x = Bx[k], y = By[k];
      const u = x * cs + y * sn;
      const v = -x * sn + y * cs;
      if (u < minU) minU = u; if (u > maxU) maxU = u;
      if (v < minV) minV = v; if (v > maxV) maxV = v;
    }
    return { area: (maxU - minU) * (maxV - minV), phi, cs, sn };
  };
  for (let d = -45; d <= 45; d += 2) {
    const r = evalPhi(d);
    if (r.area < bestArea) { bestArea = r.area; bestPhi = d; }
  }
  for (let d = bestPhi - 2; d <= bestPhi + 2.001; d += 0.5) {
    const r = evalPhi(d);
    if (r.area < bestArea) { bestArea = r.area; bestPhi = d; }
  }
  const phi = bestPhi * Math.PI / 180;
  const ux = Math.cos(phi), uy = Math.sin(phi);
  const vx = -Math.sin(phi), vy = Math.cos(phi);
  const pu: number[] = [], pv: number[] = [];
  for (let k = 0; k < Bx.length; k++) {
    pu.push(Bx[k] * ux + By[k] * uy);
    pv.push(Bx[k] * vx + By[k] * vy);
  }
  const puS = pu.slice().sort((a, b) => a - b);
  const pvS = pv.slice().sort((a, b) => a - b);
  // 极端带内中位数作为边直线常数 (抗缺口/毛边)
  const bandMedian = (vals: number[], sorted: number[], lo: number, hi: number): number => {
    const qLo = percentile(sorted, lo), qHi = percentile(sorted, hi);
    const band = vals.filter(v => v >= qLo && v <= qHi).sort((a, b) => a - b);
    return band.length ? percentile(band, 0.5) : percentile(sorted, 0.5);
  };
  const cMin = bandMedian(pu, puS, 0.0, 0.09);
  const cMax = bandMedian(pu, puS, 0.91, 1.0);
  const dMin = bandMedian(pv, pvS, 0.0, 0.09);
  const dMax = bandMedian(pv, pvS, 0.91, 1.0);
  // 四角像素坐标 p = u*c + v*d
  const corner = (c: number, d: number): Pt => [ux * c + vx * d, uy * c + vy * d];
  const srcPx: Pt[] = [corner(cMin, dMin), corner(cMax, dMin), corner(cMax, dMax), corner(cMin, dMax)];
  const srcNorm: Pt[] = srcPx.map(([x, y]) => [x / W, y / H]);
  const dst: Pt[] = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const T = affineFromCorrespondences(srcNorm, dst);
  return { T, angleDeg: bestPhi, area };
}

/** 把 T 分解为相似参数 (中心 0.5) */
function decompose(T: Affine): { theta: number; s: number; tx: number; ty: number } {
  const s = Math.hypot(T.a, T.b);
  const theta = Math.atan2(T.d, T.a);
  const cx = 0.5, cy = 0.5;
  const mx = T.a * cx + T.b * cy + T.c;
  const my = T.d * cx + T.e * cy + T.f;
  return { theta, s, tx: mx - 0.5, ty: my - 0.5 };
}

function buildT(theta: number, s: number, tx: number, ty: number): Affine {
  return similarity(0.5, 0.5, theta, s, tx, ty);
}

/** 评分: 用 T warp 低分辨率 prob 到 res×res, 与共识二值图算 IoU */
function scoreAt(T: Affine, lp: Float32Array, L: number, res: number, consBin: Uint8Array): number {
  const warped = warpNormToCanon(lp, L, L, res, T);
  let inter = 0, union = 0;
  for (let i = 0; i < res * res; i++) {
    const a = warped[i] > 0.5 ? 1 : 0;
    const b = consBin[i];
    if (a && b) inter++;
    if (a || b) union++;
  }
  return union ? inter / union : 0;
}

function scoreT(T: Affine, lp: Float32Array, L: number, consBin: Uint8Array): number {
  return scoreAt(T, lp, L, SCORE, consBin);
}

/** 亚像素级坐标上升精修 (在 256 评分分辨率上逐步缩小步长) */
function polishOne(T0: Affine, lp: Float32Array, L: number, consBin: Uint8Array): Affine {
  let best = T0;
  let bestScore = scoreAt(best, lp, L, 256, consBin);
  const b0 = decompose(best);
  let theta = b0.theta, s = b0.s, tx = b0.tx, ty = b0.ty;
  const passes: Array<{ da: number; ds: number; dt: number }> = [
    { da: 0.12, ds: 0.0012, dt: 0.0012 },
    { da: 0.05, ds: 0.0005, dt: 0.0005 },
    { da: 0.02, ds: 0.0002, dt: 0.0002 },
  ];
  const tryP = (th: number, sc: number, px: number, py: number) => {
    const T = buildT(th, sc, px, py);
    const v = scoreAt(T, lp, L, 256, consBin);
    if (v > bestScore) { bestScore = v; best = T; theta = th; s = sc; tx = px; ty = py; }
  };
  for (const p of passes) {
    for (const d of [-1, 0, 1]) tryP(theta + d * p.da * Math.PI / 180, s, tx, ty);
    for (const d of [-1, 0, 1]) tryP(theta, s * (1 + d * p.ds), tx, ty);
    for (const d of [-1, 0, 1]) tryP(theta, s, tx + d * p.dt, ty);
    for (const d of [-1, 0, 1]) tryP(theta, s, tx, ty + d * p.dt);
  }
  return best;
}

function warpBin(T: Affine, lp: Float32Array, L: number, C: number): Uint8Array {
  const w = warpNormToCanon(lp, L, L, C, T);
  const out = new Uint8Array(C * C);
  for (let i = 0; i < C * C; i++) out[i] = w[i] > 0.5 ? 1 : 0;
  return out;
}

/** 单张照片在共识下的粗-细搜索, 返回最佳 T 与 IoU */
function searchBest(
  T0: Affine, lp: Float32Array, L: number, consBin: Uint8Array,
  coarse: boolean,
): { T: Affine; iou: number } {
  const base = decompose(T0);
  let bestT = T0, bestScore = scoreT(T0, lp, L, consBin);

  const tryParam = (theta: number, s: number, tx: number, ty: number) => {
    const T = buildT(theta, s, tx, ty);
    const sc = scoreT(T, lp, L, consBin);
    if (sc > bestScore) { bestScore = sc; bestT = T; }
  };

  if (coarse) {
    // 4 朝向变体 (目标帧旋转 0/90/180/270) + 角度/尺度粗网格
    for (let k = 0; k < 4; k++) {
      const rot = k * Math.PI / 2;
      const th0 = base.theta + rot;
      // 旋转目标中心偏移
      const ctx = base.tx, cty = base.ty;
      const rtx = Math.cos(rot) * ctx - Math.sin(rot) * cty;
      const rty = Math.sin(rot) * ctx + Math.cos(rot) * cty;
      for (let da = -6; da <= 6.001; da += 2) {
        for (let ds = -8; ds <= 8.001; ds += 4) {
          tryParam(th0 + da * Math.PI / 180, base.s * (1 + ds / 100), rtx, rty);
        }
      }
    }
    // 平移粗搜 (围绕当前最佳)
    const b = decompose(bestT);
    for (let dx = -0.03; dx <= 0.0301; dx += 0.01) {
      for (let dy = -0.03; dy <= 0.0301; dy += 0.01) {
        tryParam(b.theta, b.s, b.tx + dx, b.ty + dy);
      }
    }
  }
  // 精细局部搜索
  const b0 = decompose(bestT);
  for (let da = -1.5; da <= 1.501; da += 0.5) {
    for (let ds = -2; ds <= 2.001; ds += 0.5) {
      tryParam(b0.theta + da * Math.PI / 180, b0.s * (1 + ds / 100), b0.tx, b0.ty);
    }
  }
  const b1 = decompose(bestT);
  for (let dx = -0.006; dx <= 0.0061; dx += 0.002) {
    for (let dy = -0.006; dy <= 0.0061; dy += 0.002) {
      tryParam(b1.theta, b1.s, b1.tx + dx, b1.ty + dy);
    }
  }
  // 亚像素级角度/平移抛物线精修 (在 SCORE 网格上做一步细扫)
  const b2 = decompose(bestT);
  for (let da = -0.25; da <= 0.251; da += 0.125) {
    tryParam(b2.theta + da * Math.PI / 180, b2.s, b2.tx, b2.ty);
  }
  return { T: bestT, iou: bestScore };
}

export interface AlignmentOutput {
  results: AlignPhotoResult[];
  /** C×C 共识软蒙版 (中位数) */
  consensus: Float32Array;
  C: number;
}

export function alignPhotos(photos: AlignPhotoInput[], C = 1024): AlignmentOutput {
  const L = 160;
  const inits = photos.map(p => estimateQuadT(p.prob, p.width, p.height));
  const lps = photos.map(p => resizeFloat(p.prob, p.width, p.height, L, L));
  const areas = inits.map(q => q.area);
  const refIdx = areas.indexOf(Math.max(...areas));

  // 初始共识: 参考照片按其四象限变换 warp
  let consSoft = warpNormToCanon(photos[refIdx].prob, photos[refIdx].width, photos[refIdx].height, SCORE, inits[refIdx].T);
  let consBin = new Uint8Array(SCORE * SCORE);
  for (let i = 0; i < consBin.length; i++) consBin[i] = consSoft[i] > 0.5 ? 1 : 0;

  let Ts = inits.map(q => q.T);
  let ious = photos.map(() => 0);

  // 第一轮: 粗搜索 (含 4 朝向)
  for (let i = 0; i < photos.length; i++) {
    const r = searchBest(Ts[i], lps[i], L, consBin, true);
    Ts[i] = r.T; ious[i] = r.iou;
  }

  // 共识中位数 (SCORE 分辨率)
  const warped1 = photos.map((p, i) => warpNormToCanon(p.prob, p.width, p.height, SCORE, Ts[i]));
  consSoft = medianStack(warped1);
  consBin = new Uint8Array(SCORE * SCORE);
  for (let i = 0; i < consBin.length; i++) consBin[i] = consSoft[i] > 0.5 ? 1 : 0;

  // 第二轮: 精修
  for (let i = 0; i < photos.length; i++) {
    const r = searchBest(Ts[i], lps[i], L, consBin, false);
    Ts[i] = r.T; ious[i] = r.iou;
  }
  const warped2 = photos.map((p, i) => warpNormToCanon(p.prob, p.width, p.height, SCORE, Ts[i]));
  consSoft = medianStack(warped2);

  // 第三轮: 256 分辨率亚像素坐标上升精修 (降低多图融合的边缘错位)
  const RP = 256;
  const lps256 = photos.map(p => resizeFloat(p.prob, p.width, p.height, RP, RP));
  const warped256 = photos.map((p, i) => warpNormToCanon(p.prob, p.width, p.height, RP, Ts[i]));
  const cons256 = medianStack(warped256);
  const consBin256 = new Uint8Array(RP * RP);
  for (let i = 0; i < consBin256.length; i++) consBin256[i] = cons256[i] > 0.5 ? 1 : 0;
  for (let i = 0; i < photos.length; i++) {
    Ts[i] = polishOne(Ts[i], lps256[i], RP, consBin256);
    ious[i] = scoreT(Ts[i], lps[i], L, consBin);
  }

  // 最终 C 分辨率共识 + 每图 C 蒙版由调用方 warp; 这里返回 SCORE 共识即可
  const results: AlignPhotoResult[] = photos.map((p, i) => ({
    id: p.id, T: Ts[i], iou: ious[i], quadAngleDeg: inits[i].angleDeg,
  }));
  return { results, consensus: consSoft, C };
}

function medianStack(maps: Float32Array[]): Float32Array {
  const n = maps.length;
  const out = new Float32Array(maps[0].length);
  const tmp = new Float32Array(n);
  for (let i = 0; i < out.length; i++) {
    for (let k = 0; k < n; k++) tmp[k] = maps[k][i];
    tmp.sort();
    out[i] = n % 2 ? tmp[(n - 1) >> 1] : (tmp[n / 2 - 1] + tmp[n / 2]) / 2;
  }
  return out;
}

/** 便捷: 把所有照片 warp 到 C×C 规范软蒙版 */
export function warpAllCanonical(photos: AlignPhotoInput[], results: AlignPhotoResult[], C: number): Float32Array[] {
  return photos.map((p, i) => warpNormToCanon(p.prob, p.width, p.height, C, results[i].T));
}

export { warpBin };
