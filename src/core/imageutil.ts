// 同构图像工具: 双线性缩放、仿射 warp (CPU 评测与 Node 脚本共用)。
import type { Affine } from './geometry';

export function resizeRGBA(
  src: Uint8ClampedArray | Uint8Array, sw: number, sh: number, dw: number, dh: number,
): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(dw * dh * 4);
  const sx = sw / dw, sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const fy = (y + 0.5) * sy - 0.5;
      const x0 = Math.floor(fx), y0 = Math.floor(fy);
      const tx = fx - x0, ty = fy - y0;
      const xa = Math.min(sw - 1, Math.max(0, x0)), xb = Math.min(sw - 1, Math.max(0, x0 + 1));
      const ya = Math.min(sh - 1, Math.max(0, y0)), yb = Math.min(sh - 1, Math.max(0, y0 + 1));
      const i00 = (ya * sw + xa) * 4, i10 = (ya * sw + xb) * 4;
      const i01 = (yb * sw + xa) * 4, i11 = (yb * sw + xb) * 4;
      const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
      const o = (y * dw + x) * 4;
      for (let c = 0; c < 4; c++) {
        dst[o + c] = src[i00 + c] * w00 + src[i10 + c] * w10 + src[i01 + c] * w01 + src[i11 + c] * w11;
      }
    }
  }
  return dst;
}

export function resizeFloat(src: Float32Array, sw: number, sh: number, dw: number, dh: number): Float32Array {
  const dst = new Float32Array(dw * dh);
  const sx = sw / dw, sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const fy = (y + 0.5) * sy - 0.5;
      const x0 = Math.floor(fx), y0 = Math.floor(fy);
      const tx = fx - x0, ty = fy - y0;
      const xa = Math.min(sw - 1, Math.max(0, x0)), xb = Math.min(sw - 1, Math.max(0, x0 + 1));
      const ya = Math.min(sh - 1, Math.max(0, y0)), yb = Math.min(sh - 1, Math.max(0, y0 + 1));
      const v00 = src[ya * sw + xa], v10 = src[ya * sw + xb];
      const v01 = src[yb * sw + xa], v11 = src[yb * sw + xb];
      dst[y * dw + x] = v00 * (1 - tx) * (1 - ty) + v10 * tx * (1 - ty) + v01 * (1 - tx) * ty + v11 * tx * ty;
    }
  }
  return dst;
}

/** 把 src 浮点场按 m (src像素 -> dst像素) warp 到 dstW*dstH (逆映射双线性) */
export function warpFloatAffine(
  src: Float32Array, sw: number, sh: number,
  dstW: number, dstH: number, m: Affine,
): Float32Array {
  const det = m.a * m.e - m.b * m.d;
  const ia = m.e / det, ib = -m.b / det, id = -m.d / det, ie = m.a / det;
  const ic = -(ia * m.c + ib * m.f), iff = -(id * m.c + ie * m.f);
  const dst = new Float32Array(dstW * dstH);
  for (let y = 0; y < dstH; y++) {
    for (let x = 0; x < dstW; x++) {
      const sx = ia * (x + 0.5) + ib * (y + 0.5) + ic - 0.5;
      const sy = id * (x + 0.5) + ie * (y + 0.5) + iff - 0.5;
      if (sx < 0 || sy < 0 || sx > sw - 1 || sy > sh - 1) continue;
      const x0 = Math.floor(sx), y0 = Math.floor(sy);
      const tx = sx - x0, ty = sy - y0;
      const xa = x0, xb = Math.min(sw - 1, x0 + 1);
      const ya = y0, yb = Math.min(sh - 1, y0 + 1);
      const v00 = src[ya * sw + xa], v10 = src[ya * sw + xb];
      const v01 = src[yb * sw + xa], v11 = src[yb * sw + xb];
      dst[y * dstW + x] = v00 * (1 - tx) * (1 - ty) + v10 * tx * (1 - ty) + v01 * (1 - tx) * ty + v11 * tx * ty;
    }
  }
  return dst;
}

/** 把概率场按归一化相似变换 T (photoNorm -> canonNorm) warp 到 C×C */
export function warpNormToCanon(
  prob: Float32Array, pw: number, ph: number, C: number,
  T: Affine, // 归一化坐标 (0..1) 的仿射
): Float32Array {
  // T: pNorm -> cNorm; 求逆
  const det = T.a * T.e - T.b * T.d;
  const ia = T.e / det, ib = -T.b / det, id = -T.d / det, ie = T.a / det;
  const ic = -(ia * T.c + ib * T.f), iff = -(id * T.c + ie * T.f);
  const out = new Float32Array(C * C);
  for (let cy = 0; cy < C; cy++) {
    const cn = (cy + 0.5) / C;
    for (let cx = 0; cx < C; cx++) {
      const cnn = (cx + 0.5) / C;
      // 逆变换到 photo norm
      const pnx = ia * cnn + ib * cn + ic;
      const pny = id * cnn + ie * cn + iff;
      const px = pnx * pw - 0.5, py = pny * ph - 0.5;
      if (px < 0 || py < 0 || px > pw - 1 || py > ph - 1) continue;
      const x0 = Math.floor(px), y0 = Math.floor(py);
      const tx = px - x0, ty = py - y0;
      const xa = x0, xb = Math.min(pw - 1, x0 + 1);
      const ya = y0, yb = Math.min(ph - 1, y0 + 1);
      const v00 = prob[ya * pw + xa], v10 = prob[ya * pw + xb];
      const v01 = prob[yb * pw + xa], v11 = prob[yb * pw + xb];
      out[cy * C + cx] = v00 * (1 - tx) * (1 - ty) + v10 * tx * (1 - ty) + v01 * (1 - tx) * ty + v11 * tx * ty;
    }
  }
  return out;
}

/** 二值掩码连通域统计 (4邻域), 返回每个像素的标签与组件信息 */
export interface ComponentInfo { id: number; area: number; minX: number; minY: number; maxX: number; maxY: number; cx: number; cy: number; }
export function connectedComponents(mask: Uint8Array, W: number, H: number, fgValue = 1): { labels: Int32Array; comps: ComponentInfo[] } {
  const labels = new Int32Array(W * H).fill(-1);
  const comps: ComponentInfo[] = [];
  const stack: number[] = [];
  for (let i = 0; i < W * H; i++) {
    if (mask[i] !== fgValue || labels[i] !== -1) continue;
    const id = comps.length;
    let area = 0, minX = W, minY = H, maxX = 0, maxY = 0, sx = 0, sy = 0;
    labels[i] = id; stack.push(i);
    while (stack.length) {
      const p = stack.pop()!;
      const x = p % W, y = (p / W) | 0;
      area++; sx += x; sy += y;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (x > 0) { const q = p - 1; if (mask[q] === fgValue && labels[q] === -1) { labels[q] = id; stack.push(q); } }
      if (x < W - 1) { const q = p + 1; if (mask[q] === fgValue && labels[q] === -1) { labels[q] = id; stack.push(q); } }
      if (y > 0) { const q = p - W; if (mask[q] === fgValue && labels[q] === -1) { labels[q] = id; stack.push(q); } }
      if (y < H - 1) { const q = p + W; if (mask[q] === fgValue && labels[q] === -1) { labels[q] = id; stack.push(q); } }
    }
    comps.push({ id, area, minX, minY, maxX, maxY, cx: sx / area, cy: sy / area });
  }
  return { labels, comps };
}
