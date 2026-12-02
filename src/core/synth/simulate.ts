// 钤印照片合成: 真值印面 -> 印泥不均/积墨/露白/纤维洇边/虚斑/毛边 + 纸张 + 相机,
// 每张照片的虚斑随机且记录规范毫米坐标 (供评测误判率)。
import type { SealTruth, PasteRecipe, PaperRecipe, SynthesizedPhoto, SynthesizedDataset, PhotoInput, ArtifactEvent, Pt, Affine } from '../types';
import { mulberry32, gaussian } from '../geometry';
import {
  ValueNoise, rasterizeSeal, gaussianBlur, dilateMax, makePaperCanvas,
  warpComposite, blurRGBA, clamp255, getPaste, getPaper,
} from './texture';

export interface SimOptions {
  renderR?: number;   // 规范印面栅格分辨率
  photoP?: number;     // 照片边长
  angleMaxDeg?: number;
  seed?: number;
  /** 淡钤强度 0.55..1 (印泥薄 -> 与纸色接近) */
  fade?: number;
}

function mulAffine(m1: Affine, m2: Affine): Affine {
  // 返回 m1 ∘ m2 (先作用 m2)
  return {
    a: m1.a * m2.a + m1.b * m2.d,
    b: m1.a * m2.b + m1.b * m2.e,
    c: m1.a * m2.c + m1.b * m2.f + m1.c,
    d: m1.d * m2.a + m1.e * m2.d,
    e: m1.d * m2.b + m1.e * m2.e,
    f: m1.d * m2.c + m1.e * m2.f + m1.f,
  };
}

/** 向 Float alpha 层画一条软线 (毛边纤维) */
function paintHair(
  a: Float32Array, R: number, x0: number, y0: number, x1: number, y1: number,
  width: number, alpha: number,
): void {
  const steps = Math.max(2, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 1.5));
  const rad = Math.max(0.5, width / 2);
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const cx = x0 + (x1 - x0) * t, cy = y0 + (y1 - y0) * t;
    const taper = Math.sin(Math.PI * Math.min(1, t * 1.15)); // 两端尖
    const rr = rad * (0.35 + 0.65 * taper) + 0.4;
    const xLo = Math.floor(cx - rr - 1), xHi = Math.ceil(cx + rr + 1);
    const yLo = Math.floor(cy - rr - 1), yHi = Math.ceil(cy + rr + 1);
    for (let y = yLo; y <= yHi; y++) {
      for (let x = xLo; x <= xHi; x++) {
        if (x < 0 || y < 0 || x >= R || y >= R) continue;
        const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
        if (d > rr + 0.5) continue;
        const v = alpha * taper * Math.max(0, 1 - d / (rr + 0.5));
        const i = y * R + x;
        if (v > a[i]) a[i] = Math.min(1, a[i] + v * 0.8);
      }
    }
  }
}

/** 不规则软斑块 (加墨或减墨) */
function blob(
  a: Float32Array, R: number, cx: number, cy: number, rad: number,
  strength: number, rng: () => number, noise: ValueNoise, add: boolean,
  granular = 1,
): void {
  const xLo = Math.max(0, Math.floor(cx - rad * 1.6));
  const xHi = Math.min(R - 1, Math.ceil(cx + rad * 1.6));
  const yLo = Math.max(0, Math.floor(cy - rad * 1.6));
  const yHi = Math.min(R - 1, Math.ceil(cy + rad * 1.6));
  const seedOff = rng() * 1000;
  for (let y = yLo; y <= yHi; y++) {
    for (let x = xLo; x <= xHi; x++) {
      const dx = x + 0.5 - cx, dy = y + 0.5 - cy;
      const d = Math.hypot(dx, dy);
      const irregular = 0.72 + 0.5 * (noise.fbm((x + seedOff) / (rad * 0.9 + 3), (y - seedOff) / (rad * 0.9 + 3), 3) * 0.5 + 0.5)
        + (rng() - 0.5) * 0.18 * granular;
      const rr = rad * irregular;
      if (d > rr + 1) continue;
      const m = Math.max(0, Math.min(1, 1 - d / (rr + 0.8))) ** 1.3 * strength;
      const i = y * R + x;
      if (add) a[i] = Math.min(1, a[i] + m * 0.9);
      else a[i] = a[i] * (1 - m);
    }
  }
}

export function simulatePhoto(
  seal: SealTruth, paste: PasteRecipe, paper: PaperRecipe,
  index: number, opts: SimOptions = {},
): SynthesizedPhoto {
  const R = opts.renderR ?? 1200;
  const P = opts.photoP ?? 1500;
  const seed = (opts.seed ?? 12345) + index * 7919 + seal.seed * 131;
  const rng = mulberry32(seed);
  const u2px = R / 1000;
  const mm2px = R / seal.widthMm; // 规范印面毫米 -> R 像素
  const px2mm = seal.widthMm / R;

  const cov0 = rasterizeSeal(seal, R, 2);
  const lowN = new ValueNoise(128, seed ^ 0x1234);
  const grainN = new ValueNoise(256, seed ^ 0x5678);
  const blobN = new ValueNoise(128, seed ^ 0x9abc);

  const fade = opts.fade ?? (0.72 + rng() * 0.28);
  const inkA = new Float32Array(R * R);

  // 1) 基础着墨: 覆盖率 * 不均密度 * 颗粒
  const densityVar = 0.8 + rng() * 0.25;
  for (let i = 0; i < R * R; i++) {
    const x = i % R, y = (i / R) | 0;
    const dens = 0.85 + 0.15 * lowN.fbm(x / 200, y / 200, 3);
    const grainMod = 1 + paste.grain * 0.16 * grainN.fbm(x / 7, y / 7, 2);
    inkA[i] = Math.min(1, cov0[i] * dens * grainMod * densityVar * fade);
  }

  // 2) 积墨糊连: 膨胀 + 柔化
  const poolR = 1 + rng() * 2.6 * (0.5 + paste.pooling);
  const dil = dilateMax(cov0, R, R, Math.round(poolR));
  const poolBlur = gaussianBlur(dil, R, R, 1.1 + rng() * 0.8);
  const poolStrength = 0.5 + paste.pooling * 0.5 + rng() * 0.2;
  for (let i = 0; i < R * R; i++) inkA[i] = Math.max(inkA[i], poolBlur[i] * poolStrength * fade);

  // 3) 纸纤维洇边: 边缘柔化外晕
  const bleedSigma = 0.7 + paper.bleed * 2.4 + rng() * 0.7;
  const bleed = gaussianBlur(cov0, R, R, bleedSigma);
  const bleedAmt = (0.35 + rng() * 0.4) * (0.4 + paper.bleed);
  for (let i = 0; i < R * R; i++) {
    if (bleed[i] > cov0[i]) inkA[i] = Math.max(inkA[i], bleed[i] * bleedAmt * (0.7 + fade * 0.3));
  }

  // 边缘点表 + 梯度外方向
  const edgePts: Pt[] = [];
  const gradOut: Pt[] = [];
  for (let y = 2; y < R - 2; y += 1) {
    for (let x = 2; x < R - 2; x += 1) {
      const i = y * R + x;
      if (cov0[i] > 0.5 && cov0[i - 1] < 0.5) {
        edgePts.push([x, y]);
        const gx = cov0[i + 1] - cov0[i - 1];
        const gy = cov0[i + R] - cov0[i - R];
        const gl = Math.hypot(gx, gy) || 1;
        gradOut.push([-gx / gl, -gy / gl]);
      }
    }
  }

  const artifacts: ArtifactEvent[] = [];
  let artSeq = 0;
  const addArtifact = (ev: Omit<ArtifactEvent, 'id' | 'photoIndex'>) => {
    artSeq += 1;
    artifacts.push({ ...ev, id: `A${index + 1}-${artSeq}`, photoIndex: index });
  };

  // 4) 露白小点 (印泥少 / 纸白点): 大量细胡椒孔
  const pepper = 180 + Math.floor(rng() * 160);
  for (let k = 0; k < pepper; k++) {
    const x = rng() * R, y = rng() * R;
    const i = (y | 0) * R + (x | 0);
    if (cov0[i] < 0.45) continue;
    const rad = 0.7 + rng() * 1.8;
    blob(inkA, R, x, y, rad, 0.5 + rng() * 0.5, rng, blobN, false, 1.4);
  }

  // 5) 较大的纸白虚斑 (颗粒簇状, 每张不同)
  const nPaperSpot = 10 + Math.floor(rng() * 12);
  for (let k = 0; k < nPaperSpot; k++) {
    let cx = 0, cy = 0, tries = 0;
    do { cx = rng() * R; cy = rng() * R; } while (cov0[(cy | 0) * R + (cx | 0)] < 0.5 && tries++ < 40);
    if (tries >= 40) continue;
    const radMm = 0.07 + rng() * 0.30;
    const radPx = radMm * mm2px;
    const clusters = 3 + Math.floor(rng() * 5);
    for (let c = 0; c < clusters; c++) {
      blob(inkA, R, cx + gaussian(rng) * radPx * 0.5, cy + gaussian(rng) * radPx * 0.5,
        radPx * (0.35 + rng() * 0.5), 0.6 + rng() * 0.4, rng, blobN, false, 1.6);
    }
    addArtifact({
      kind: 'paper-spot', xMm: cx * px2mm, yMm: cy * px2mm, radiusMm: radMm,
      edgeAdjacent: false,
    });
  }

  // 6) 积墨虚斑 (印泥多糊成块)
  const nInkBlob = 6 + Math.floor(rng() * 9);
  for (let k = 0; k < nInkBlob; k++) {
    const nearEdge = rng() < 0.55 && edgePts.length > 0;
    let cx: number, cy: number, radMm: number;
    if (nearEdge) {
      const e = Math.floor(rng() * edgePts.length);
      const [ex, ey] = edgePts[e];
      const [ox, oy] = gradOut[e];
      radMm = 0.10 + rng() * 0.42;
      const radPx = radMm * mm2px;
      cx = ex + ox * radPx * 0.4 + (rng() - 0.5) * radPx;
      cy = ey + oy * radPx * 0.4 + (rng() - 0.5) * radPx;
      blob(inkA, R, cx, cy, radPx, 0.55 + rng() * 0.4, rng, blobN, true, 1.2);
      addArtifact({ kind: 'ink-blob', xMm: cx * px2mm, yMm: cy * px2mm, radiusMm: radMm, edgeAdjacent: true });
    } else {
      let tries = 0;
      do { cx = rng() * R; cy = rng() * R; } while (cov0[(cy | 0) * R + (cx | 0)] < 0.5 && tries++ < 40);
      if (tries >= 40) continue;
      radMm = 0.08 + rng() * 0.30;
      blob(inkA, R, cx, cy, radMm * mm2px, 0.5 + rng() * 0.4, rng, blobN, true, 1.2);
      addArtifact({ kind: 'ink-blob', xMm: cx * px2mm, yMm: cy * px2mm, radiusMm: radMm, edgeAdjacent: false });
    }
  }

  // 7) 边缘圆鼓虚斑 (洇 + 积墨形成的圆角凸起)
  const nBump = 4 + Math.floor(rng() * 5);
  for (let k = 0; k < nBump && edgePts.length; k++) {
    const e = Math.floor(rng() * edgePts.length);
    const [ex, ey] = edgePts[e];
    const [ox, oy] = gradOut[e];
    const radMm = 0.08 + rng() * 0.22;
    const radPx = radMm * mm2px;
    const cx = ex + ox * radPx * 0.25, cy = ey + oy * radPx * 0.25;
    blob(inkA, R, cx, cy, radPx, 0.5 + rng() * 0.35, rng, blobN, true, 0.7);
    addArtifact({ kind: 'edge-bump', xMm: cx * px2mm, yMm: cy * px2mm, radiusMm: radMm, edgeAdjacent: true });
  }

  // 8) 宣纸纤维洇出的毛边细丝 (每张不同)
  const nHair = 6 + Math.floor(rng() * 10) + Math.floor(paper.fiberDensity * 8);
  for (let k = 0; k < nHair && edgePts.length; k++) {
    const e = Math.floor(rng() * edgePts.length);
    const [ex, ey] = edgePts[e];
    const [ox, oy] = gradOut[e];
    const lenPx = 7 + rng() * 30 * (0.5 + paper.bleed);
    const ang = Math.atan2(oy, ox) + (rng() - 0.5) * 0.9;
    const x1 = ex + Math.cos(ang) * lenPx, y1 = ey + Math.sin(ang) * lenPx;
    const w = 0.7 + rng() * 1.3;
    const al = 0.12 + rng() * 0.3;
    paintHair(inkA, R, ex, ey, x1, y1, w, al);
    addArtifact({
      kind: 'edge-hair', xMm: (ex + x1) / 2 * px2mm, yMm: (ey + y1) / 2 * px2mm,
      radiusMm: lenPx * px2mm / 2, edgeAdjacent: true,
    });
  }

  // 9) 着色印泥层
  const [pr, pg, pb] = paste.rgb;
  const inkRGBA = new Uint8ClampedArray(R * R * 4);
  const colorN = new ValueNoise(128, seed ^ 0xffff);
  for (let y = 0; y < R; y++) {
    for (let x = 0; x < R; x++) {
      const i = y * R + x;
      const a = Math.min(1, inkA[i]);
      if (a <= 0.01) continue;
      const shade = 0.86 + 0.16 * colorN.fbm(x / 40, y / 40, 3) + (rng() - 0.5) * 0.05;
      const grainCol = (grainN.sample(x / 3, y / 3)) * paste.grain * 14;
      const o = i * 4;
      inkRGBA[o] = clamp255(pr * shade + grainCol);
      inkRGBA[o + 1] = clamp255(pg * shade + grainCol * 0.5);
      inkRGBA[o + 2] = clamp255(pb * shade + grainCol * 0.3);
      inkRGBA[o + 3] = Math.round(a * 255);
    }
  }

  // 10) 纸张画布 + 变换 + 合成
  const paperImg = makePaperCanvas(P, P, paper, seed ^ 0x7777);
  const sealPx = P * (0.6 + rng() * 0.18);
  const k = sealPx / R;
  const theta = (rng() - 0.5) * 2 * (opts.angleMaxDeg ?? 9) * Math.PI / 180;
  const jx = (rng() - 0.5) * 120, jy = (rng() - 0.5) * 120;
  const shear = (rng() - 0.5) * 0.035;
  const center = { x: R / 2, y: R / 2 };
  // M = Translate(P/2+j) * RotScale(k,theta) * Shear * Translate(-R/2)
  const t1: Affine = { a: 1, b: 0, c: -center.x, d: 0, e: 1, f: -center.y };
  const sh: Affine = { a: 1, b: shear, c: 0, d: 0, e: 1, f: 0 };
  const rs: Affine = {
    a: Math.cos(theta) * k, b: -Math.sin(theta) * k, c: 0,
    d: Math.sin(theta) * k, e: Math.cos(theta) * k, f: 0,
  };
  const tr: Affine = { a: 1, b: 0, c: P / 2 + jx, d: 0, e: 1, f: P / 2 + jy };
  const M = mulAffine(mulAffine(mulAffine(tr, rs), sh), t1);
  warpComposite(inkRGBA, R, R, inkA, paperImg, P, P, M);

  // 11) 相机模糊 + 传感器噪声 + 光照
  blurRGBA(paperImg, P, P, 0.35 + rng() * 0.8);
  const noiseSigma = 1.5 + rng() * 3.5;
  const lightGrad = (rng() - 0.5) * 0.08;
  const rng2 = mulberry32(seed ^ 0x12345);
  for (let y = 0; y < P; y++) {
    for (let x = 0; x < P; x++) {
      const i = (y * P + x) * 4;
      const vig = 1 - 0.07 * (Math.hypot((x / P - 0.5) * 2, (y / P - 0.5) * 2) ** 2);
      const light = 1 + lightGrad * (x / P - 0.5);
      const n = gaussian(rng2) * noiseSigma;
      paperImg[i] = clamp255(paperImg[i] * vig * light + n);
      paperImg[i + 1] = clamp255(paperImg[i + 1] * vig * light + n);
      paperImg[i + 2] = clamp255(paperImg[i + 2] * vig * light + n);
    }
  }

  const photo: PhotoInput = {
    id: `${seal.id}-p${index + 1}`,
    name: `${seal.name}_${paste.name}_${paper.name}_${String(index + 1).padStart(2, '0')}.png`,
    width: P, height: P, data: paperImg,
  };
  return { photo, index, pasteId: paste.id, paperId: paper.id, seed, transform: M, artifacts };
}

export function synthesizeDataset(
  seal: SealTruth, pasteId: string, paperId: string, count: number,
  seedBase = 20261203, opts: SimOptions = {},
): SynthesizedDataset {
  const paste = getPaste(pasteId);
  const paper = getPaper(paperId);
  const photos: SynthesizedPhoto[] = [];
  for (let i = 0; i < count; i++) {
    photos.push(simulatePhoto(seal, paste, paper, i, { ...opts, seed: seedBase }));
  }
  return { seal, paste, paper, photos };
}
