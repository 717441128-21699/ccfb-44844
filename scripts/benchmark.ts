// 真值评测入口: 合成多印面 × 多印泥 × 多纸张的钤印照片, 跑完整 CPU 管线并对照真值打分。
// 用法:
//   npm run benchmark -- --quick          # 快速调参 (2 印面 × 1 组合, 5 张 + 2 张)
//   npm run benchmark                      # 全量矩阵
//   npm run benchmark -- --seal=zhu-square-a
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { buildSeals } from '../src/core/synth/seals';
import { synthesizeDataset } from '../src/core/synth/simulate';
import { runCpuPipeline } from '../src/core/pipeline';
import { evaluate, type Evaluation } from '../src/core/metrics';
import type { MetricReport, SealTruth, SynthesizedDataset, PipelineResult } from '../src/core/types';
import { applyAffine, type Pt } from '../src/core/geometry';
import { encodePNG } from './lib/png';

const root = process.cwd();
const reportsDir = join(root, 'reports');
const overlayDir = join(reportsDir, 'overlays');
mkdirSync(overlayDir, { recursive: true });
mkdirSync(join(root, 'public'), { recursive: true });

const argv = process.argv.slice(2);
const quick = argv.includes('--quick');
const CANON_C = Number(process.env.YINBIAN_C ?? 1024);
const sealFilter = (() => { const a = argv.find(x => x.startsWith('--seal=')); return a ? a.slice(7) : null; })();

interface Combo { paste: string; paper: string; label: string; }
const COMBOS_K5: Combo[] = quick
  ? [{ paste: 'zhusha', paper: 'shengxuan', label: '朱砂+生宣' }]
  : [
      { paste: 'zhusha', paper: 'shengxuan', label: '朱砂+生宣(标准)' },
      { paste: 'zhubiao', paper: 'maobian', label: '朱磦+毛边(近色挑战)' },
      { paste: 'laozhu', paper: 'shuxuan', label: '老朱砂+熟宣(暗沉)' },
    ];
const COMBOS_K2: Combo[] = quick
  ? [{ paste: 'zhubiao', paper: 'maobian', label: '朱磦+毛边(2张)' }]
  : [
      { paste: 'zhusha', paper: 'shengxuan', label: '朱砂+生宣(2张)' },
      { paste: 'zhubiao', paper: 'maobian', label: '朱磦+毛边(2张)' },
    ];

const seals = buildSeals().filter(s => !sealFilter || s.id === sealFilter);

interface OneRun {
  report: MetricReport;
  evaluation: Evaluation;
  dataset: SynthesizedDataset;
  result: PipelineResult;
}

function runCondition(seal: SealTruth, combo: Combo, k: number): OneRun {
  const dataset = synthesizeDataset(seal, combo.paste, combo.paper, k, 20261203,
    quick ? { photoP: 1100, renderR: 900 } : {});
  const photos = dataset.photos.map(p => p.photo);
  const result = runCpuPipeline(photos, {
    C: CANON_C,
    sizeMmW: seal.widthMm,
    sizeMmH: seal.heightMm,
    maxSegDim: 1500,
  });
  const artifacts = dataset.photos.flatMap(p => p.artifacts);
  const evaluation = evaluate(result, seal, artifacts, {
    pasteId: combo.paste, paperId: combo.paper, photoCount: k,
  });
  return { report: evaluation.report, evaluation, dataset, result };
}

// ---------- 叠加图 (真值绿 / 输出红 / 缺口蓝点 / 虚斑黄圈) ----------
function strokeLine(img: Uint8ClampedArray, W: number, H: number, a: Pt, b: Pt, color: [number, number, number], width: number): void {
  const steps = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) * 1.2));
  const rad = width / 2;
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const cx = a[0] + (b[0] - a[0]) * t, cy = a[1] + (b[1] - a[1]) * t;
    for (let y = Math.floor(cy - rad - 1); y <= Math.ceil(cy + rad + 1); y++) {
      for (let x = Math.floor(cx - rad - 1); x <= Math.ceil(cx + rad + 1); x++) {
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
        if (d > rad + 0.5) continue;
        const i = (y * W + x) * 4;
        img[i] = color[0]; img[i + 1] = color[1]; img[i + 2] = color[2]; img[i + 3] = 255;
      }
    }
  }
}
function drawCircle(img: Uint8ClampedArray, W: number, H: number, c: Pt, r: number, color: [number, number, number], width = 2): void {
  const seg = 60;
  for (let i = 0; i < seg; i++) {
    const a0 = (i / seg) * Math.PI * 2, a1 = ((i + 1) / seg) * Math.PI * 2;
    strokeLine(img, W, H, [c[0] + Math.cos(a0) * r, c[1] + Math.sin(a0) * r],
      [c[0] + Math.cos(a1) * r, c[1] + Math.sin(a1) * r], color, width);
  }
}

function writeOverlay(run: OneRun, tag: string): void {
  const { evaluation, dataset, result } = run;
  const seal = dataset.seal;
  const W = 1500, H = 1500;
  const mmMax = Math.max(seal.widthMm, seal.heightMm);
  const scale = (W - 160) / mmMax;
  const ox = 80, oy = 80;
  const X = (mm: number) => ox + mm * scale;
  const img = new Uint8ClampedArray(W * H * 4).fill(255);
  for (let i = 3; i < img.length; i += 4) img[i] = 255;
  // 纸色底
  for (let i = 0; i < W * H; i++) { img[i * 4] = 252; img[i * 4 + 1] = 248; img[i * 4 + 2] = 238; img[i * 4 + 3] = 255; }
  // 虚斑区域 (黄)
  for (const a of dataset.photos.flatMap(p => p.artifacts)) {
    if (!a.edgeAdjacent) continue;
    drawCircle(img, W, H, [X(a.xMm), oy + a.yMm * scale], Math.max(4, a.radiusMm * scale), [210, 170, 40], 2);
  }
  // 真值轮廓 (绿)
  for (const loop of evaluation.truthLoopsMm) {
    for (let i = 0; i < loop.length; i++) {
      const p = loop[i], q = loop[(i + 1) % loop.length];
      strokeLine(img, W, H, [X(p[0]), oy + p[1] * scale], [X(q[0]), oy + q[1] * scale], [30, 140, 70], 2.2);
    }
  }
  // 输出轮廓 (红, 配准到真值帧)
  for (const p of result.paths) {
    const tp = p.samples.map(q => applyAffine(evaluation.align, q[0], q[1]));
    for (let i = 0; i < tp.length - 1; i++) {
      strokeLine(img, W, H, [X(tp[i][0]), oy + tp[i][1] * scale], [X(tp[i + 1][0]), oy + tp[i + 1][1] * scale], [200, 40, 36], 1.6);
    }
  }
  // 真值缺口顶点 (蓝十字)
  for (const n of seal.notches) {
    const x = X(n.apexXMm), y = oy + n.apexYMm * scale;
    strokeLine(img, W, H, [x - 7, y], [x + 7, y], [30, 70, 220], 2.5);
    strokeLine(img, W, H, [x, y - 7], [x, y + 7], [30, 70, 220], 2.5);
  }
  const png = encodePNG(img, W, H);
  writeFileSync(join(overlayDir, `${tag}.png`), png);
}

// ---------- 主流程 ----------
const k5Reports: MetricReport[] = [];
const k2Reports: MetricReport[] = [];
const allRuns: Array<{ tag: string; run: OneRun }> = [];

console.log(`\n=== 印面矢量提取真值评测 (${quick ? 'QUICK' : 'FULL'}) ===`);
console.log(`印面 ${seals.length} 方, 5张矩阵 ${COMBOS_K5.length} 组合, 2张矩阵 ${COMBOS_K2.length} 组合\n`);

for (const seal of seals) {
  for (const combo of COMBOS_K5) {
    const tag = `${seal.id}__${combo.paste}-${combo.paper}__k5`;
    process.stdout.write(`[K5] ${seal.name} / ${combo.label} ... `);
    const t = Date.now();
    const run = runCondition(seal, combo, 5);
    k5Reports.push(run.report);
    allRuns.push({ tag, run });
    writeOverlay(run, tag);
    const r = run.report;
    console.log(`dev=${r.avgDeviationMm.toFixed(3)}mm p95=${r.p95DeviationMm.toFixed(3)} 缺口=${(r.notchRetention * 100).toFixed(0)}% 角=${(r.cornerRetention * 100).toFixed(0)}% 虚斑误留=${(r.artifactFalseRate * 100).toFixed(1)}% 节点压缩=${(r.nodeReduction * 100).toFixed(1)}% ${r.passed ? 'PASS' : 'FAIL'} (${Date.now() - t}ms)`);
    if (!r.passed) console.log('      failures: ' + r.failures.join('; '));
  }
  for (const combo of COMBOS_K2) {
    const tag = `${seal.id}__${combo.paste}-${combo.paper}__k2`;
    process.stdout.write(`[K2] ${seal.name} / ${combo.label} ... `);
    const t = Date.now();
    const run = runCondition(seal, combo, 2);
    k2Reports.push(run.report);
    allRuns.push({ tag, run });
    writeOverlay(run, tag);
    const r = run.report;
    console.log(`dev=${r.avgDeviationMm.toFixed(3)}mm 缺口=${(r.notchRetention * 100).toFixed(0)}% 角=${(r.cornerRetention * 100).toFixed(0)}% 节点压缩=${(r.nodeReduction * 100).toFixed(1)}% ${r.passed ? 'PASS' : 'FAIL'} (${Date.now() - t}ms)`);
    if (!r.passed) console.log('      failures: ' + r.failures.join('; '));
  }
}

// ---------- 汇总 ----------
function aggregate(reports: MetricReport[]) {
  const notchTotal = reports.reduce((s, r) => s + r.notchTotal, 0);
  const notchKept = reports.reduce((s, r) => s + r.notchRetained, 0);
  const artTotal = reports.reduce((s, r) => s + r.artifactEdgeTotal, 0);
  const artFalse = reports.reduce((s, r) => s + r.artifactFalseKept, 0);
  const cornerTotal = reports.reduce((s, r) => s + r.cornerTotal, 0);
  const cornerKept = reports.reduce((s, r) => s + r.cornerKept, 0);
  const avgDev = reports.reduce((s, r) => s + r.avgDeviationMm, 0) / reports.length;
  const worstDev = Math.max(...reports.map(r => r.avgDeviationMm));
  const minNodeRed = Math.min(...reports.map(r => r.nodeReduction));
  const passCount = reports.filter(r => r.passed).length;
  return {
    datasets: reports.length,
    avgDeviationMmMean: avgDev,
    avgDeviationWorst: worstDev,
    notchRetention: notchTotal ? notchKept / notchTotal : 1,
    notchKept, notchTotal,
    cornerRetention: cornerTotal ? cornerKept / cornerTotal : 1,
    cornerKept, cornerTotal,
    artifactFalseRate: artTotal ? artFalse / artTotal : 0,
    artifactFalseKept: artFalse, artifactEdgeTotal: artTotal,
    minNodeReduction: minNodeRed,
    passCount,
  };
}

const agg5 = aggregate(k5Reports);
const agg2 = aggregate(k2Reports);
const headlinePass =
  agg5.avgDeviationMmMean <= 0.05 &&
  agg5.notchRetention >= 0.95 &&
  agg5.artifactFalseRate <= 0.05 &&
  agg5.minNodeReduction >= 0.9;
const k2Pass = agg2.minNodeReduction >= 0.9 && agg2.cornerRetention >= 0.9;

const reportJson = {
  generatedAt: new Date().toISOString(),
  mode: quick ? 'quick' : 'full',
  headline: { pass: headlinePass, k5: agg5 },
  twoPhoto: { pass: k2Pass, k2: agg2 },
  k5Reports, k2Reports,
};
writeFileSync(join(reportsDir, 'benchmark-report.json'), JSON.stringify(reportJson, null, 2), 'utf8');
writeFileSync(join(root, 'public', 'benchmark-report.json'), JSON.stringify(reportJson, null, 2), 'utf8');

const md: string[] = [];
md.push('# 矢量印面真值评测报告');
md.push('');
md.push(`生成时间: ${reportJson.generatedAt}  模式: ${quick ? 'QUICK' : 'FULL'}`);
md.push('');
md.push('## 验收指标 (5 张照片矩阵)');
md.push('');
md.push('| 指标 | 实测 | 要求 | 结论 |');
md.push('|---|---|---|---|');
md.push(`| 平均轮廓偏差 (均值) | ${agg5.avgDeviationMmMean.toFixed(3)} mm (最差单方 ${agg5.avgDeviationWorst.toFixed(3)}) | ≤ 0.05 mm | ${agg5.avgDeviationMmMean <= 0.05 ? '✅' : '❌'} |`);
md.push(`| 刀刻残破缺口保留率 | ${(agg5.notchRetention * 100).toFixed(1)}% (${agg5.notchKept}/${agg5.notchTotal}) | ≥ 95% | ${agg5.notchRetention >= 0.95 ? '✅' : '❌'} |`);
md.push(`| 虚斑被当刀味误留率 | ${(agg5.artifactFalseRate * 100).toFixed(2)}% (${agg5.artifactFalseKept}/${agg5.artifactEdgeTotal}) | ≤ 5% | ${agg5.artifactFalseRate <= 0.05 ? '✅' : '❌'} |`);
md.push(`| 尖角转折保留率 | ${(agg5.cornerRetention * 100).toFixed(1)}% (${agg5.cornerKept}/${agg5.cornerTotal}) | 不圆化 | ${agg5.cornerRetention >= 0.9 ? '✅' : '❌'} |`);
md.push(`| 曲线节点压缩率 (最低) | ${(agg5.minNodeReduction * 100).toFixed(1)}% | ≥ 90% | ${agg5.minNodeReduction >= 0.9 ? '✅' : '❌'} |`);
md.push(`| 单组全项通过 | ${agg5.passCount}/${agg5.datasets} | — | ${headlinePass ? '✅ 总验收通过' : '❌ 未达标'} |`);
md.push('');
md.push('## 两张照片条件');
md.push('');
md.push('| 指标 | 实测 | 要求 | 结论 |');
md.push('|---|---|---|---|');
md.push(`| 尖角保留率 | ${(agg2.cornerRetention * 100).toFixed(1)}% | 尖角不圆 | ${agg2.cornerRetention >= 0.9 ? '✅' : '❌'} |`);
md.push(`| 节点压缩率 (最低) | ${(agg2.minNodeReduction * 100).toFixed(1)}% | ≥ 90% | ${agg2.minNodeReduction >= 0.9 ? '✅' : '❌'} |`);
md.push(`| 平均偏差均值 | ${agg2.avgDeviationMmMean.toFixed(3)} mm | 可出图 | — |`);
md.push(`| 缺口保留率 | ${(agg2.notchRetention * 100).toFixed(1)}% | — | — |`);
md.push('');
md.push('## 逐组明细 (K5)');
md.push('');
md.push('| 印面 | 印泥/纸 | 偏差mm | p95 | 缺口% | 尖角% | 虚斑误留% | 节点压缩% | 结果 |');
md.push('|---|---|---|---|---|---|---|---|---|');
for (const r of k5Reports) {
  md.push(`| ${r.sealName} | ${r.pasteId}/${r.paperId} | ${r.avgDeviationMm.toFixed(3)} | ${r.p95DeviationMm.toFixed(3)} | ${(r.notchRetention * 100).toFixed(0)} | ${(r.cornerRetention * 100).toFixed(0)} | ${(r.artifactFalseRate * 100).toFixed(1)} | ${(r.nodeReduction * 100).toFixed(1)} | ${r.passed ? 'PASS' : 'FAIL'} |`);
}
md.push('');
md.push('## 逐组明细 (K2)');
md.push('');
md.push('| 印面 | 印泥/纸 | 偏差mm | 缺口% | 尖角% | 节点压缩% | 结果 |');
md.push('|---|---|---|---|---|---|---|');
for (const r of k2Reports) {
  md.push(`| ${r.sealName} | ${r.pasteId}/${r.paperId} | ${r.avgDeviationMm.toFixed(3)} | ${(r.notchRetention * 100).toFixed(0)} | ${(r.cornerRetention * 100).toFixed(0)} | ${(r.nodeReduction * 100).toFixed(1)} | ${r.passed ? 'PASS' : 'FAIL'} |`);
}
md.push('');
md.push('叠加对照图 (绿=真值轮廓, 红=输出矢量配准后, 蓝十字=真值缺口, 黄圈=虚斑区域) 见 reports/overlays/。');
writeFileSync(join(reportsDir, 'benchmark-report.md'), md.join('\n'), 'utf8');

console.log('\n=== 汇总 ===');
console.log('K5:', JSON.stringify(agg5, null, 1));
console.log('K2:', JSON.stringify(agg2, null, 1));
console.log(`\n报告已写入 reports/benchmark-report.md / .json; 叠加图 ${overlayDir}`);
console.log(headlinePass && k2Pass ? '\n🎉 全部验收指标达标' : '\n⚠️ 存在未达标项, 需调参');
if (!headlinePass || !k2Pass) process.exitCode = 1;
