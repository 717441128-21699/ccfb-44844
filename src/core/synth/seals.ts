// 带真值的印面矢量模型: 程序化缪篆风格笔画 + 故意留下的刀刻残破/尖角。
// 规范坐标 0..1000 (y 向下), 印面外边界贴合 0/1000 (即物理印面边长 = sizeMm),
// 评测时 1000 单位 = sizeMm 毫米。
import type { SealTruth, SealShape, NotchTruth, CornerTruth, Pt } from '../types';
import { mulberry32 } from '../geometry';

export const CANON = 1000;

/** 两点粗笔画 -> 矩形多边形 (方头) */
export function barPoly(a: Pt, b: Pt, w: number): Pt[] {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const L = Math.hypot(dx, dy) || 1e-6;
  const ux = dx / L, uy = dy / L;
  const nx = -uy * w / 2, ny = ux * w / 2;
  return [
    [a[0] + nx, a[1] + ny],
    [b[0] + nx, b[1] + ny],
    [b[0] - nx, b[1] - ny],
    [a[0] - nx, a[1] - ny],
  ];
}

/** 折线粗笔画 -> 带斜接尖角的轮廓多边形 (转角保持尖锐, 不圆化) */
export function strokePolygon(points: Pt[], width: number): Pt[] {
  const hw = width / 2;
  const n = points.length;
  const us: Pt[] = [];
  for (let i = 0; i < n - 1; i++) {
    const dx = points[i + 1][0] - points[i][0];
    const dy = points[i + 1][1] - points[i][1];
    const L = Math.hypot(dx, dy) || 1e-6;
    us.push([dx / L, dy / L]);
  }
  const normal = (u: Pt): Pt => [-u[1], u[0]];
  const miterChain = (sign: 1 | -1): Pt[] => {
    const chain: Pt[] = [];
    for (let i = 0; i < n; i++) {
      if (i === 0) {
        const nm = normal(us[0]);
        chain.push([points[0][0] + sign * nm[0] * hw, points[0][1] + sign * nm[1] * hw]);
      } else if (i === n - 1) {
        const nm = normal(us[n - 2]);
        chain.push([points[n - 1][0] + sign * nm[0] * hw, points[n - 1][1] + sign * nm[1] * hw]);
      } else {
        const uPrev = us[i - 1], uNext = us[i];
        const nPrev = normal(uPrev), nNext = normal(uNext);
        const p0: Pt = [points[i - 1][0] + sign * nPrev[0] * hw, points[i - 1][1] + sign * nPrev[1] * hw];
        const d0 = uPrev;
        const p1: Pt = [points[i][0] + sign * nNext[0] * hw, points[i][1] + sign * nNext[1] * hw];
        const d1 = uNext;
        const det = d0[0] * d1[1] - d0[1] * d1[0];
        if (Math.abs(det) < 1e-4) {
          chain.push([points[i][0] + sign * nNext[0] * hw, points[i][1] + sign * nNext[1] * hw]);
        } else {
          const t = ((p1[0] - p0[0]) * d1[1] - (p1[1] - p0[1]) * d1[0]) / det;
          let m: Pt = [p0[0] + d0[0] * t, p0[1] + d0[1] * t];
          const cp = points[i];
          const ml = Math.hypot(m[0] - cp[0], m[1] - cp[1]);
          const maxM = hw * 4.2;
          if (ml > maxM) { const k = maxM / ml; m = [cp[0] + (m[0] - cp[0]) * k, cp[1] + (m[1] - cp[1]) * k]; }
          chain.push(m);
        }
      }
    }
    return chain;
  };
  const left = miterChain(1);
  const right = miterChain(-1);
  return left.concat(right.reverse());
}

function angleAt(a: Pt, b: Pt, c: Pt): number {
  const v1: Pt = [a[0] - b[0], a[1] - b[1]];
  const v2: Pt = [c[0] - b[0], c[1] - b[1]];
  const l1 = Math.hypot(v1[0], v1[1]), l2 = Math.hypot(v2[0], v2[1]);
  if (l1 < 1e-6 || l2 < 1e-6) return 180;
  let cs = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2);
  cs = Math.max(-1, Math.min(1, cs));
  return Math.acos(cs) * 180 / Math.PI;
}

interface DamageResult { poly: Pt[]; notch: NotchTruth; }

/** 在多边形第 edge 条边上插入刀刻缺口 (V / 斜口 chip), 方向自动取多边形内部 */
function damageEdge(
  poly: Pt[], edge: number, t: number, w: number, depth: number,
  kind: 'v' | 'chip', contourId: string, seq: { n: number }, u2mm: number,
): DamageResult {
  const n = poly.length;
  const A = poly[edge];
  const B = poly[(edge + 1) % n];
  const ex = B[0] - A[0], ey = B[1] - A[1];
  const L = Math.hypot(ex, ey) || 1e-6;
  const ux = ex / L, uy = ey / L;
  const nx = -uy, ny = ux;
  let cx = 0, cy = 0;
  for (const p of poly) { cx += p[0]; cy += p[1]; }
  cx /= n; cy /= n;
  const midX = (A[0] + B[0]) / 2, midY = (A[1] + B[1]) / 2;
  const dot = nx * (cx - midX) + ny * (cy - midY);
  const ix = dot >= 0 ? nx : -nx;
  const iy = dot >= 0 ? ny : -ny;

  const centerDist = t * L;
  const halfW = w / 2;
  const P: Pt = [A[0] + ux * (centerDist - halfW), A[1] + uy * (centerDist - halfW)];
  const Q: Pt = [A[0] + ux * (centerDist + halfW), A[1] + uy * (centerDist + halfW)];
  let apex: Pt;
  let inserted: Pt[];
  if (kind === 'v') {
    apex = [A[0] + ux * centerDist + ix * depth, A[1] + uy * centerDist + iy * depth];
    inserted = [P, apex, Q];
  } else {
    const a1: Pt = [A[0] + ux * (centerDist - w * 0.18) + ix * depth * 0.72, A[1] + uy * (centerDist - w * 0.18) + iy * depth * 0.72];
    apex = [A[0] + ux * (centerDist + w * 0.12) + ix * depth, A[1] + uy * (centerDist + w * 0.12) + iy * depth];
    inserted = [P, a1, apex, Q];
  }
  const newPoly = poly.slice(0, edge + 1).concat(inserted, poly.slice(edge + 1));
  seq.n += 1;
  const notch: NotchTruth = {
    id: `N${seq.n}`, contourId, kind,
    apexXMm: apex[0] * u2mm, apexYMm: apex[1] * u2mm,
    mouth1Mm: [P[0] * u2mm, P[1] * u2mm], mouth2Mm: [Q[0] * u2mm, Q[1] * u2mm],
    depthMm: depth * u2mm, widthMm: w * u2mm,
    apexAngleDeg: angleAt(P, apex, Q),
  };
  return { poly: newPoly, notch };
}

function addRandomNotches(
  shape: SealShape, count: number, rng: () => number, u2mm: number,
  seq: { n: number }, notches: NotchTruth[],
  opts: { depthRange: [number, number]; widthRange: [number, number]; kindMix?: number },
): SealShape {
  let poly = shape.pts;
  const eligibleEdges = () => {
    const idx: number[] = [];
    for (let i = 0; i < poly.length; i++) {
      const A = poly[i], B = poly[(i + 1) % poly.length];
      if (Math.hypot(B[0] - A[0], B[1] - A[1]) > 60) idx.push(i);
    }
    return idx;
  };
  let made = 0, guard = 0;
  while (made < count && guard++ < count * 12 + 20) {
    const eligible = eligibleEdges();
    if (eligible.length === 0) break;
    const edge = eligible[Math.floor(rng() * eligible.length)];
    const t = 0.12 + rng() * 0.76;
    const w = opts.widthRange[0] + rng() * (opts.widthRange[1] - opts.widthRange[0]);
    const depth = opts.depthRange[0] + rng() * (opts.depthRange[1] - opts.depthRange[0]);
    const kind: 'v' | 'chip' = rng() < (opts.kindMix ?? 0.45) ? 'chip' : 'v';
    const res = damageEdge(poly, edge, t, w, depth, kind, shape.id, seq, u2mm);
    poly = res.poly;
    notches.push(res.notch);
    made++;
  }
  return { ...shape, pts: poly };
}

/** 长边缘加轻微平滑起伏 (稳定的刀味边缘起伏) */
function addEdgeWobble(shape: SealShape, amp: number, seed: number): SealShape {
  const rng = mulberry32(seed);
  const p = shape.pts;
  const out: Pt[] = [];
  for (let i = 0; i < p.length; i++) {
    const A = p[i], B = p[(i + 1) % p.length];
    const L = Math.hypot(B[0] - A[0], B[1] - A[1]);
    out.push(A);
    if (L > 120 && rng() < 0.85) {
      const steps = Math.max(2, Math.floor(L / 90));
      const ux = (B[0] - A[0]) / L, uy = (B[1] - A[1]) / L;
      const nx = -uy, ny = ux;
      let cx = 0, cy = 0;
      for (const q of p) { cx += q[0]; cy += q[1]; }
      cx /= p.length; cy /= p.length;
      const midX = (A[0] + B[0]) / 2, midY = (A[1] + B[1]) / 2;
      const sign = nx * (cx - midX) + ny * (cy - midY) >= 0 ? 1 : -1;
      const phase = rng() * 6;
      for (let s = 1; s <= steps; s++) {
        const tt = s / (steps + 1);
        const off = Math.sin(tt * Math.PI * (1.5 + rng() * 1.5) + phase) * amp * (0.4 + rng() * 0.6);
        out.push([A[0] + (B[0] - A[0]) * tt + nx * sign * off, A[1] + (B[1] - A[1]) * tt + ny * sign * off]);
      }
    }
  }
  return { ...shape, pts: out };
}

// ---------- 程序化缪篆风格字库 (0..100 方格) ----------
type Glyph = { strokes: Pt[][]; w: number };
const GLYPHS: Record<string, Glyph> = {
  ri: { w: 11, strokes: [
    [[14, 14], [86, 14]], [[14, 86], [86, 86]],
    [[14, 14], [14, 86]], [[86, 14], [86, 86]], [[14, 50], [86, 50]] ] },
  yue: { w: 10, strokes: [
    [[22, 12], [22, 88]], [[78, 12], [78, 88]], [[22, 88], [78, 88]],
    [[22, 40], [78, 40]], [[22, 64], [78, 64]] ] },
  mu: { w: 10, strokes: [
    [[50, 10], [50, 90]], [[12, 40], [88, 40]], [[50, 40], [20, 90]], [[50, 40], [80, 90]] ] },
  kou: { w: 11, strokes: [
    [[16, 16], [84, 16]], [[16, 84], [84, 84]], [[16, 16], [16, 84]], [[84, 16], [84, 84]] ] },
  wang: { w: 10, strokes: [
    [[18, 16], [82, 16]], [[18, 50], [82, 50]], [[18, 84], [82, 84]], [[50, 16], [50, 84]] ] },
  gong: { w: 10, strokes: [
    [[20, 16], [80, 16]], [[50, 16], [50, 52]], [[26, 52], [74, 52]],
    [[50, 52], [50, 84]], [[18, 84], [82, 84]] ] },
  shan: { w: 10, strokes: [
    [[20, 24], [20, 82]], [[50, 10], [50, 86]], [[80, 24], [80, 82]], [[14, 82], [86, 82]] ] },
  yi: { w: 10, strokes: [
    [[16, 20], [84, 20]], [[50, 20], [50, 52]], [[24, 52], [76, 52]],
    [[50, 52], [50, 88]], [[20, 88], [80, 88]], [[30, 36], [70, 36]] ] },
  zhi: { w: 9, strokes: [
    [[20, 14], [80, 14]], [[20, 14], [20, 44]], [[80, 14], [80, 44]],
    [[20, 44], [80, 44]], [[50, 44], [50, 88]], [[28, 66], [72, 66]] ] },
  quan: { w: 10, strokes: [
    [[16, 18], [84, 18]], [[16, 18], [16, 50]], [[84, 18], [84, 50]],
    [[16, 50], [84, 50]], [[30, 50], [30, 86]], [[70, 50], [70, 86]], [[22, 86], [78, 86]] ] },
};

interface PlacedGlyph { shapes: SealShape[]; turns: CornerTruth[]; }

function placeGlyph(
  glyphId: string, col: number, row: number, cols: number, rows: number,
  margin: number, inner: number, widthScale: number, u2mm: number, seq: { n: number },
): PlacedGlyph {
  const g = GLYPHS[glyphId];
  const cellW = (CANON - margin * 2) / cols;
  const cellH = (CANON - margin * 2) / rows;
  const ox = margin + col * cellW + (cellW - inner) / 2;
  const oy = margin + row * cellH + (cellH - inner) / 2;
  const sx = inner / 100, sy = inner / 100;
  const shapes: SealShape[] = [];
  const turns: CornerTruth[] = [];
  g.strokes.forEach((st, si) => {
    const pts = st.map(([x, y]) => [ox + x * sx, oy + y * sy] as Pt);
    const w = g.w * widthScale * (inner / 100);
    shapes.push({ id: `g${col}${row}-s${si}`, pts: strokePolygon(pts, w), kind: 'stroke' });
    // 中心线转折 = 设计的刀刻/字口尖角
    for (let i = 1; i < pts.length - 1; i++) {
      const ang = angleAt(pts[i - 1], pts[i], pts[i + 1]);
      if (ang <= 128) {
        seq.n += 1;
        turns.push({ id: `T${seq.n}`, xMm: pts[i][0] * u2mm, yMm: pts[i][1] * u2mm, angleDeg: ang, contourId: `g${col}${row}-s${si}` });
      }
    }
  });
  return { shapes, turns };
}

/** 贴边的外框四条 (外缘 exactly 0/1000) */
function edgeFrame(thick: number, idPrefix: string): SealShape[] {
  return [
    { id: `${idPrefix}-top`, kind: 'frame', pts: [[0, 0], [1000, 0], [1000, thick], [0, thick]] },
    { id: `${idPrefix}-bottom`, kind: 'frame', pts: [[0, 1000 - thick], [1000, 1000 - thick], [1000, 1000], [0, 1000]] },
    { id: `${idPrefix}-left`, kind: 'frame', pts: [[0, 0], [thick, 0], [thick, 1000], [0, 1000]] },
    { id: `${idPrefix}-right`, kind: 'frame', pts: [[1000 - thick, 0], [1000, 0], [1000, 1000], [1000 - thick, 1000]] },
  ];
}

export interface SealBuildConfig {
  id: string; name: string; mode: 'zhu' | 'bai'; sizeMm: number; seed: number;
  layout: Array<[string, number, number]>;
  cols: number; rows: number;
  margin: number; inner: number; strokeScale: number;
  frameThick?: number;
  outerNotches: number; strokeNotches: number;
  deepDamage?: boolean;
  wobbleAmp?: number;
}

function buildSeal(cfg: SealBuildConfig): SealTruth {
  const u2mm = cfg.sizeMm / CANON;
  const rng = mulberry32(cfg.seed);
  const seq = { n: 0 };
  const notches: NotchTruth[] = [];
  const corners: CornerTruth[] = [];
  let shapes: SealShape[] = [];

  if (cfg.mode === 'zhu') {
    const ft = cfg.frameThick ?? 24;
    const frame = edgeFrame(ft, `${cfg.id}-frame`);
    shapes.push(...frame);
    for (const [g, c, r] of cfg.layout) {
      const pg = placeGlyph(g, c, r, cfg.cols, cfg.rows, cfg.margin, cfg.inner, cfg.strokeScale, u2mm, seq);
      shapes.push(...pg.shapes);
      corners.push(...pg.turns);
    }
    // 外框缺口 (外缘刀伤为主)
    const perFrame = Math.max(2, Math.round(cfg.outerNotches / 4));
    for (const f of frame) {
      const damaged = addRandomNotches(f, perFrame, rng, u2mm, seq, notches,
        { depthRange: cfg.deepDamage ? [10, 30] : [6, 17], widthRange: [18, 52] });
      shapes[shapes.indexOf(f)] = damaged;
    }
    // 笔画边缘残破
    const strokeShapes = shapes.filter(s => s.kind === 'stroke');
    const per = Math.max(1, Math.round(cfg.strokeNotches / Math.max(1, strokeShapes.length)));
    for (const s of strokeShapes) {
      const damaged = addRandomNotches(s, per, rng, u2mm, seq, notches,
        { depthRange: [4, 11], widthRange: [10, 28] });
      shapes[shapes.indexOf(s)] = damaged;
    }
    // 外框四角尖角
    for (const [x, y] of [[0, 0], [1000, 0], [1000, 1000], [0, 1000]] as Pt[]) {
      seq.n += 1;
      corners.push({ id: `T${seq.n}`, xMm: x * u2mm, yMm: y * u2mm, angleDeg: 90, contourId: `${cfg.id}-frame` });
    }
  } else {
    const field: SealShape = { id: `${cfg.id}-field`, kind: 'field', pts: [[0, 0], [1000, 0], [1000, 1000], [0, 1000]] };
    let f = addRandomNotches(field, cfg.outerNotches, rng, u2mm, seq, notches,
      { depthRange: cfg.deepDamage ? [12, 34] : [7, 19], widthRange: [22, 60] });
    if (cfg.wobbleAmp) f = addEdgeWobble(f, cfg.wobbleAmp, cfg.seed + 7);
    shapes.push(f);
    for (const [g, c, r] of cfg.layout) {
      const pg = placeGlyph(g, c, r, cfg.cols, cfg.rows, cfg.margin, cfg.inner, cfg.strokeScale, u2mm, seq);
      for (const s of pg.shapes) shapes.push({ ...s, subtract: true });
      corners.push(...pg.turns);
    }
    // 字口额外残破
    const cuts = shapes.filter(s => s.subtract);
    for (let k = 0; k < cfg.strokeNotches && cuts.length; k++) {
      const s = cuts[Math.floor(rng() * cuts.length)];
      const damaged = addRandomNotches(s, 1, rng, u2mm, seq, notches,
        { depthRange: [5, 13], widthRange: [12, 30] });
      shapes[shapes.indexOf(s)] = { ...damaged, subtract: true };
    }
  }

  return {
    id: cfg.id, name: cfg.name, mode: cfg.mode,
    widthMm: cfg.sizeMm, heightMm: cfg.sizeMm, seed: cfg.seed,
    shapes, notches, corners,
  };
}

let CACHE: SealTruth[] | null = null;
export function buildSeals(): SealTruth[] {
  if (CACHE) return CACHE;
  CACHE = [
    buildSeal({
      id: 'zhu-square-a', name: '朱文·方正四品', mode: 'zhu', sizeMm: 30, seed: 101,
      layout: [['ri', 0, 0], ['yue', 1, 0], ['wang', 0, 1], ['zhi', 1, 1]],
      cols: 2, rows: 2, margin: 70, inner: 350, strokeScale: 1.0, frameThick: 26,
      outerNotches: 10, strokeNotches: 8, wobbleAmp: 2.0,
    }),
    buildSeal({
      id: 'bai-square-a', name: '白文·满白四字', mode: 'bai', sizeMm: 32, seed: 202,
      layout: [['kou', 0, 0], ['mu', 1, 0], ['gong', 0, 1], ['quan', 1, 1]],
      cols: 2, rows: 2, margin: 78, inner: 372, strokeScale: 1.5,
      outerNotches: 12, strokeNotches: 6, deepDamage: true, wobbleAmp: 2.4,
    }),
    buildSeal({
      id: 'zhu-small-b', name: '朱文·细笔小印', mode: 'zhu', sizeMm: 24, seed: 303,
      layout: [['shan', 0, 0], ['yi', 1, 0], ['ri', 0, 1], ['yue', 1, 1]],
      cols: 2, rows: 2, margin: 62, inner: 372, strokeScale: 0.72, frameThick: 18,
      outerNotches: 8, strokeNotches: 6, wobbleAmp: 1.5,
    }),
    buildSeal({
      id: 'bai-large-b', name: '白文·浑厚大印', mode: 'bai', sizeMm: 38, seed: 404,
      layout: [['wang', 0, 0], ['zhi', 1, 0], ['mu', 0, 1], ['kou', 1, 1]],
      cols: 2, rows: 2, margin: 70, inner: 392, strokeScale: 1.75,
      outerNotches: 14, strokeNotches: 8, deepDamage: true, wobbleAmp: 2.8,
    }),
    buildSeal({
      id: 'zhu-canpo-c', name: '朱文·残破边印', mode: 'zhu', sizeMm: 34, seed: 505,
      layout: [['quan', 0, 0], ['gong', 1, 0], ['shan', 0, 1], ['yi', 1, 1]],
      cols: 2, rows: 2, margin: 68, inner: 352, strokeScale: 1.05, frameThick: 24,
      outerNotches: 20, strokeNotches: 10, deepDamage: true, wobbleAmp: 3.2,
    }),
    buildSeal({
      id: 'bai-fine-c', name: '白文·细刻尖角', mode: 'bai', sizeMm: 28, seed: 606,
      layout: [['yi', 0, 0], ['zhi', 1, 0], ['yue', 0, 1], ['wang', 1, 1]],
      cols: 2, rows: 2, margin: 84, inner: 352, strokeScale: 0.95,
      outerNotches: 10, strokeNotches: 10, wobbleAmp: 1.7,
    }),
  ];
  return CACHE;
}
