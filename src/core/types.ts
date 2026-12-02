// 全管线共享类型 (同构: 浏览器主线程 / Web Worker / Node 评测共用)
import type { Pt, Affine } from './geometry';
export type { Pt, Affine } from './geometry';

/** 一张输入钤印照片 (RGBA) */
export interface PhotoInput {
  id: string;
  name: string;
  width: number;
  height: number;
  data: Uint8ClampedArray | Uint8Array; // RGBA
}

/** 合成数据中的印泥 / 纸张配方 */
export interface PasteRecipe {
  id: string;
  name: string;
  rgb: [number, number, number];
  /** 印泥颗粒强度 0..1 */
  grain: number;
  /** 典型含油/积墨倾向 */
  pooling: number;
}

export interface PaperRecipe {
  id: string;
  name: string;
  base: [number, number, number];
  fiberDensity: number;
  fiberLen: [number, number];
  /** 洇边强度 */
  bleed: number;
  /** 纸面颗粒 */
  tooth: number;
}

/** 合成时记录的虚斑 /  artifacts (规范印面毫米坐标, 每张照片各自随机) */
export interface ArtifactEvent {
  id: string;
  kind: 'ink-blob' | 'paper-spot' | 'edge-hair' | 'edge-bump';
  xMm: number;
  yMm: number;
  radiusMm: number;
  photoIndex: number;
  /** 位于印面边缘附近 (可能被误判为刀刻缺口) */
  edgeAdjacent: boolean;
}

export interface NotchTruth {
  id: string;
  contourId: string;
  kind: 'v' | 'chip';
  apexXMm: number;
  apexYMm: number;
  mouth1Mm: Pt;
  mouth2Mm: Pt;
  depthMm: number;
  widthMm: number;
  apexAngleDeg: number;
}

export interface CornerTruth {
  id: string;
  xMm: number;
  yMm: number;
  angleDeg: number; // 内角/转向锐角
  contourId: string;
}

/** 带真值的印面模型 (矢量设计 + 刀刻残破记录) */
export interface SealTruth {
  id: string;
  name: string;
  mode: 'zhu' | 'bai'; // 朱文(红线条) / 白文(红底白字)
  widthMm: number;
  heightMm: number;
  seed: number;
  /** 构成印面的矢量多边形 (规范坐标 0..1000, y 向下); subtract=true 表示白文挖空 */
  shapes: SealShape[];
  notches: NotchTruth[];
  corners: CornerTruth[];
}

export interface SealShape {
  id: string;
  pts: Pt[]; // 已含刀刻缺口顶点的闭合多边形 (不重复首点)
  subtract?: boolean;
  kind: 'frame' | 'stroke' | 'field' | 'border';
}

/** 一张合成钤印照片 */
export interface SynthesizedPhoto {
  photo: PhotoInput;
  index: number;
  pasteId: string;
  paperId: string;
  seed: number;
  /** 规范印面像素(R 分辨率) -> 照片像素 的变换 (诊断用) */
  transform: Affine;
  artifacts: ArtifactEvent[];
}

export interface SynthesizedDataset {
  seal: SealTruth;
  paste: PasteRecipe;
  paper: PaperRecipe;
  photos: SynthesizedPhoto[];
}

/** 对齐后的规范坐标软蒙版 (C*C, 0..1 印泥概率) */
export interface AlignedMask {
  photoId: string;
  prob: Float32Array;
}

/** 判别出的刀味 / 虚斑候选特征 */
export interface KnifeFeature {
  id: string;
  kind: 'notch' | 'corner' | 'blob' | 'hole' | 'hair' | 'bump';
  /** 规范毫米坐标 (特征锚点 / 最深处) */
  xMm: number;
  yMm: number;
  depthMm: number;
  widthMm: number;
  apexAngleDeg: number;
  /** 跨照片重现率 0..1 (刀味应高) */
  persistence: number;
  /** 边缘直边度 0..1 (刀刻切边直) */
  straightness: number;
  /** 颗粒/粗糙能量 0..1 (虚斑高) */
  graininess: number;
  /** 圆整度 0..1 (虚斑/积墨偏圆) */
  roundness: number;
  /** 分类得分: >0 倾向刀味保留 */
  knifeScore: number;
  decision: 'keep' | 'remove';
  reason: string;
  /** 该特征对应的轮廓段在规范 C 像素中的点 (用于修复/绘制) */
  segmentPx?: Pt[];
  matchedTruthId?: string | null;
  matchedArtifactId?: string | null;
}

/** 拟合后的矢量路径 (规范毫米坐标) */
export interface FittedPath {
  id: string;
  role: 'outer' | 'inner';
  /** SVG path d 内容 (毫米坐标) */
  d: string;
  /** 锚点节点数 (M/L/C 的终点) */
  anchorCount: number;
  /** 全部坐标点数 (含贝塞尔控制柄) */
  coordinateCount: number;
  /** 紧凑折线采样 (毫米, 用于评测/预览) */
  samples: Pt[];
  /** 保留的尖角锚点 (毫米) */
  corners: Pt[];
}

export interface PipelineResult {
  sealMm: { w: number; h: number };
  canonicalSize: number;
  mode: 'zhu' | 'bai' | 'unknown';
  aligned: AlignedMask[];
  fused: Float32Array;
  features: KnifeFeature[];
  paths: FittedPath[];
  svg: string;
  nodeStats: {
    pixelTraceNodes: number;
    exportedAnchorNodes: number;
    exportedCoordinateNodes: number;
    reductionRatio: number; // 1 - exported/pixel
  };
  timingMs: Record<string, number>;
}

export interface MetricReport {
  sealId: string;
  sealName: string;
  mode: 'zhu' | 'bai';
  pasteId: string;
  paperId: string;
  photoCount: number;
  avgDeviationMm: number;
  p95DeviationMm: number;
  maxDeviationMm: number;
  notchTotal: number;
  notchRetained: number;
  notchRetention: number;
  cornerTotal: number;
  cornerKept: number;
  cornerRetention: number;
  artifactEdgeTotal: number;
  artifactFalseKept: number;
  artifactFalseRate: number;
  pixelTraceNodes: number;
  exportedAnchorNodes: number;
  nodeReduction: number;
  passed: boolean;
  failures: string[];
}
