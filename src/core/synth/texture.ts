// 合成用: 多边形光栅化 (超采样覆盖率)、值噪声/fbm、高斯模糊、纸张纤维、印泥/纸张配方。
import type { SealTruth, PasteRecipe, PaperRecipe, Pt } from '../types';
import { mulberry32 } from '../geometry';

export const PASTES: PasteRecipe[] = [
  { id: 'zhusha', name: '朱砂印泥', rgb: [176, 48, 38], grain: 0.55, pooling: 0.5 },
  { id: 'zhubiao', name: '朱磦印泥', rgb: [205, 92, 46], grain: 0.7, pooling: 0.35 },
  { id: 'laozhu', name: '老朱砂(暗红)', rgb: [122, 34, 30], grain: 0.45, pooling: 0.65 },
];

export const PAPERS: PaperRecipe[] = [
  { id: 'shengxuan', name: '生宣', base: [243, 233, 213], fiberDensity: 0.55, fiberLen: [18, 95], bleed: 1.0, tooth: 15 },
  { id: 'shuxuan', name: '熟宣', base: [249, 244, 232], fiberDensity: 0.16, fiberLen: [12, 46], bleed: 0.32, tooth: 7 },
  { id: 'maobian', name: '毛边纸', base: [232, 216, 176], fiberDensity: 0.46, fiberLen: [22, 110], bleed: 0.72, tooth: 13 },
];

export function getPaste(id: string): PasteRecipe { return PASTES.find(p => p.id === id) ?? PASTES[0]; }
export function getPaper(id: string): PaperRecipe { return PAPERS.find(p => p.id === id) ?? PAPERS[0]; }

/** 确定性二维值噪声 + fbm */
export class ValueNoise {
  private grid: Float32Array;
  constructor(public size: number, seed: number) {
    const rng = mulberry32(seed);
    this.grid = new Float32Array(size * size);
    for (let i = 0; i < this.grid.length; i++) this.grid[i] = rng() * 2 - 1;
  }
  private at(ix: number, iy: number): number {
    const s = this.size;
    const x = ((ix % s) + s) % s, y = ((iy % s) + s) % s;
    return this.grid[y * s + x];
  }
  sample(x: number, y: number): number {
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const fx = x - x0, fy = y - y0;
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const n00 = this.at(x0, y0), n10 = this.at(x0 + 1, y0);
    const n01 = this.at(x0, y0 + 1), n11 = this.at(x0 + 1, y0 + 1);
    const a = n00 + (n10 - n00) * sx;
    const b = n01 + (n11 - n01) * sx;
    return a + (b - a) * sy; // -1..1
  }
  fbm(x: number, y: number, oct = 4, lac = 2.03, gain = 0.5): number {
    let amp = 1, freq = 1, sum = 0, norm = 0;
    for (let o = 0; o < oct; o++) {
      sum += amp * this.sample(x * freq, y * freq);
      norm += amp;
      amp *= gain; freq *= lac;
    }
    return sum / norm; // -1..1
  }
}

/** 扫描线多边形填充到 Uint8 掩码 (0/255), 坐标已缩放到 R */
function fillPolygons(mask: Uint8Array, R: number, polys: Pt[][], scale: number): void {
  for (const poly of polys) {
    const pts = poly.map(([x, y]) => [x * scale, y * scale] as Pt);
    let minY = Infinity, maxY = -Infinity;
    for (const [, y] of pts) { minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
    const yStart = Math.max(0, Math.floor(minY));
    const yEnd = Math.min(R - 1, Math.ceil(maxY));
    for (let y = yStart; y <= yEnd; y++) {
      const yc = y + 0.5;
      const xs: number[] = [];
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i], b = pts[(i + 1) % pts.length];
        if ((a[1] <= yc && b[1] > yc) || (b[1] <= yc && a[1] > yc)) {
          const t = (yc - a[1]) / (b[1] - a[1]);
          xs.push(a[0] + t * (b[0] - a[0]));
        }
      }
      xs.sort((p, q) => p - q);
      for (let k = 0; k + 1 < xs.length; k += 2) {
        let x0 = Math.max(0, Math.ceil(xs[k] - 0.5));
        let x1 = Math.min(R - 1, Math.floor(xs[k + 1] - 0.5));
        for (let x = x0; x <= x1; x++) mask[y * R + x] = 255;
      }
    }
  }
}

/**
 * 把带真值的印面栅格化为 R×R 覆盖率 (0..1)。
 * 超采样 SS 倍后盒式下采样得到抗锯齿边缘; subtract 形状 (白文挖字) 扣减。
 */
export function rasterizeSeal(seal: SealTruth, R: number, ss = 2): Float32Array {
  const HR = R * ss;
  const addMask = new Uint8Array(HR * HR);
  const subMask = new Uint8Array(HR * HR);
  const scale = HR / 1000;
  const addPolys = seal.shapes.filter(s => !s.subtract).map(s => s.pts);
  const subPolys = seal.shapes.filter(s => s.subtract).map(s => s.pts);
  fillPolygons(addMask, HR, addPolys, scale);
  if (subPolys.length) fillPolygons(subMask, HR, subPolys, scale);
  const cov = new Float32Array(R * R);
  for (let y = 0; y < R; y++) {
    for (let x = 0; x < R; x++) {
      let sumAdd = 0, sumSub = 0;
      for (let dy = 0; dy < ss; dy++) {
        for (let dx = 0; dx < ss; dx++) {
          const hi = (y * ss + dy) * HR + (x * ss + dx);
          sumAdd += addMask[hi] ? 1 : 0;
          sumSub += subMask[hi] ? 1 : 0;
        }
      }
      const a = sumAdd / (ss * ss);
      const s = sumSub / (ss * ss);
      cov[y * R + x] = Math.max(0, a * (1 - s));
    }
  }
  return cov;
}

/** 可分离高斯模糊 (Float32, 边界钳制) */
export function gaussianBlur(src: Float32Array, W: number, H: number, sigma: number): Float32Array {
  const rad = Math.max(1, Math.ceil(sigma * 3));
  const k = new Float32Array(rad + 1);
  let sum = 0;
  for (let i = 0; i <= rad; i++) {
    k[i] = Math.exp(-(i * i) / (2 * sigma * sigma));
    sum += i === 0 ? k[i] : k[i] * 2;
  }
  for (let i = 0; i <= rad; i++) k[i] /= sum;
  const tmp = new Float32Array(W * H);
  const dst = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let v = 0;
      for (let i = -rad; i <= rad; i++) {
        const xx = Math.min(W - 1, Math.max(0, x + i));
        v += src[y * W + xx] * k[Math.abs(i)];
      }
      tmp[y * W + x] = v;
    }
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let v = 0;
      for (let i = -rad; i <= rad; i++) {
        const yy = Math.min(H - 1, Math.max(0, y + i));
        v += tmp[yy * W + x] * k[Math.abs(i)];
      }
      dst[y * W + x] = v;
    }
  }
  return dst;
}

/** 灰度最大值膨胀 (半径 r, 方形邻域) */
export function dilateMax(src: Float32Array, W: number, H: number, r: number): Float32Array {
  const tmp = new Float32Array(W * H);
  const dst = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let m = 0;
      for (let i = -r; i <= r; i++) {
        const xx = Math.min(W - 1, Math.max(0, x + i));
        m = Math.max(m, src[y * W + xx]);
      }
      tmp[y * W + x] = m;
    }
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let m = 0;
      for (let i = -r; i <= r; i++) {
        const yy = Math.min(H - 1, Math.max(0, y + i));
        m = Math.max(m, tmp[yy * W + x]);
      }
      dst[y * W + x] = m;
    }
  }
  return dst;
}

/** 在 RGBA 画布上画一条抗锯齿? 简单 alpha 线 (Bresenham + 宽度) */
export function drawLineAlpha(
  img: Uint8ClampedArray, W: number, H: number,
  x0: number, y0: number, x1: number, y1: number,
  color: [number, number, number], alpha: number, width: number,
): void {
  const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 1.2));
  const rad = Math.max(0.5, width / 2);
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const cx = x0 + (x1 - x0) * t, cy = y0 + (y1 - y0) * t;
    const xLo = Math.floor(cx - rad - 1), xHi = Math.ceil(cx + rad + 1);
    const yLo = Math.floor(cy - rad - 1), yHi = Math.ceil(cy + rad + 1);
    for (let y = yLo; y <= yHi; y++) {
      for (let x = xLo; x <= xHi; x++) {
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
        if (d > rad + 0.6) continue;
        const a = alpha * Math.max(0, 1 - (d - rad + 0.6) / 1.2);
        const idx = (y * W + x) * 4;
        img[idx] = img[idx] * (1 - a) + color[0] * a;
        img[idx + 1] = img[idx + 1] * (1 - a) + color[1] * a;
        img[idx + 2] = img[idx + 2] * (1 - a) + color[2] * a;
        img[idx + 3] = 255;
      }
    }
  }
}

/** 生成纸张 RGBA 画布 (底色 + 云斑 + 纤维 + 颗粒) */
export function makePaperCanvas(W: number, H: number, paper: PaperRecipe, seed: number): Uint8ClampedArray {
  const rng = mulberry32(seed);
  const noise = new ValueNoise(256, seed ^ 0x9e3779b9);
  const img = new Uint8ClampedArray(W * H * 4);
  const [br, bg, bb] = paper.base;
  // 低频云斑 + 细颗粒
  const grainAmp = paper.tooth;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const cloud = noise.fbm(x / 260, y / 260, 3) * 10;
      const fine = (rng() - 0.5) * grainAmp;
      const fiberShade = noise.fbm(x / 9, y / 9, 2) * 3;
      const i = (y * W + x) * 4;
      img[i] = clamp255(br + cloud + fine + fiberShade);
      img[i + 1] = clamp255(bg + cloud * 0.9 + fine + fiberShade);
      img[i + 2] = clamp255(bb + cloud * 0.7 + fine * 0.8 + fiberShade);
      img[i + 3] = 255;
    }
  }
  // 纤维丝
  const fiberCount = Math.floor(W * H * 0.0009 * paper.fiberDensity * 10);
  for (let f = 0; f < fiberCount; f++) {
    const x = rng() * W, y = rng() * H;
    const len = paper.fiberLen[0] + rng() * (paper.fiberLen[1] - paper.fiberLen[0]);
    // 多数纤维沿纸张抄纸方向 (近似水平), 部分随机
    const ang = (rng() < 0.7 ? (rng() - 0.5) * 0.5 : rng() * Math.PI);
    const x1 = x + Math.cos(ang) * len, y1 = y + Math.sin(ang) * len;
    const shade = rng() < 0.5 ? [br - 18, bg - 15, bb - 10] : [br + 12, bg + 10, bb + 6];
    drawLineAlpha(img, W, H, x, y, x1, y1, shade as [number, number, number], 0.05 + rng() * 0.1, 0.6 + rng() * 1.1);
  }
  // 少量纸点/杂质
  const specks = Math.floor(W * H * 0.00008);
  for (let s = 0; s < specks; s++) {
    const x = Math.floor(rng() * W), y = Math.floor(rng() * H);
    const i = (y * W + x) * 4;
    const d = 30 + rng() * 40;
    img[i] = clamp255(img[i] - d); img[i + 1] = clamp255(img[i + 1] - d); img[i + 2] = clamp255(img[i + 2] - d);
  }
  return img;
}

export function clamp255(v: number): number { return v < 0 ? 0 : v > 255 ? 255 : v; }

/** 双线性把 src RGBA 层按仿射 (src像素->dst像素) 变换叠加到 dst 上 (source-over) */
export function warpComposite(
  src: Uint8ClampedArray, SW: number, SH: number, srcAlpha: Float32Array | null,
  dst: Uint8ClampedArray, DW: number, DH: number,
  m: { a: number; b: number; c: number; d: number; e: number; f: number },
): void {
  // m: src -> dst; 求逆用于采样
  const det = m.a * m.e - m.b * m.d;
  const ia = m.e / det, ib = -m.b / det, id = -m.d / det, ie = m.a / det;
  const ic = -(ia * m.c + ib * m.f), iff = -(id * m.c + ie * m.f);
  for (let y = 0; y < DH; y++) {
    for (let x = 0; x < DW; x++) {
      // dst 像素中心 -> src 坐标
      const sx = ia * (x + 0.5) + ib * (y + 0.5) + ic - 0.5;
      const sy = id * (x + 0.5) + ie * (y + 0.5) + iff - 0.5;
      if (sx < -1 || sy < -1 || sx > SW || sy > SH) continue;
      const x0 = Math.floor(sx), y0 = Math.floor(sy);
      const fx = sx - x0, fy = sy - y0;
      const xa = Math.min(SW - 1, Math.max(0, x0));
      const xb = Math.min(SW - 1, Math.max(0, x0 + 1));
      const ya = Math.min(SH - 1, Math.max(0, y0));
      const yb = Math.min(SH - 1, Math.max(0, y0 + 1));
      const i00 = (ya * SW + xa) * 4, i10 = (ya * SW + xb) * 4;
      const i01 = (yb * SW + xa) * 4, i11 = (yb * SW + xb) * 4;
      const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
      let r = src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11;
      let g = src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11;
      let bl = src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11;
      let a: number;
      if (srcAlpha) {
        const a00 = srcAlpha[ya * SW + xa], a10 = srcAlpha[ya * SW + xb];
        const a01 = srcAlpha[yb * SW + xa], a11 = srcAlpha[yb * SW + xb];
        a = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
      } else {
        a = (src[i00 + 3] * w00 + src[i10 + 3] * w10 + src[i01 + 3] * w01 + src[i11 + 3] * w11) / 255;
      }
      if (a <= 0.003) continue;
      const di = (y * DW + x) * 4;
      const da = dst[di + 3] / 255;
      const outA = a + da * (1 - a);
      if (outA <= 0) continue;
      dst[di] = clamp255((r * a + dst[di] * da * (1 - a)) / outA);
      dst[di + 1] = clamp255((g * a + dst[di + 1] * da * (1 - a)) / outA);
      dst[di + 2] = clamp255((bl * a + dst[di + 2] * da * (1 - a)) / outA);
      dst[di + 3] = 255;
    }
  }
}

/** 整图高斯模糊 RGBA (相机失焦) */
export function blurRGBA(img: Uint8ClampedArray, W: number, H: number, sigma: number): void {
  const rad = Math.max(1, Math.ceil(sigma * 2.2));
  const k: number[] = [];
  let sum = 0;
  for (let i = 0; i <= rad; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k.push(v); sum += i === 0 ? v : v * 2; }
  for (let i = 0; i <= rad; i++) k[i] /= sum;
  const tmp = new Uint8ClampedArray(img.length);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      for (let c = 0; c < 4; c++) {
        let v = 0;
        for (let i = -rad; i <= rad; i++) {
          const xx = Math.min(W - 1, Math.max(0, x + i));
          v += img[(y * W + xx) * 4 + c] * k[Math.abs(i)];
        }
        tmp[(y * W + x) * 4 + c] = v;
      }
    }
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      for (let c = 0; c < 4; c++) {
        let v = 0;
        for (let i = -rad; i <= rad; i++) {
          const yy = Math.min(H - 1, Math.max(0, y + i));
          v += tmp[(yy * W + x) * 4 + c] * k[Math.abs(i)];
        }
        img[(y * W + x) * 4 + c] = v;
      }
    }
  }
}
