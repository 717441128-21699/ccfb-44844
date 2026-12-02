// 生成带真值的合成钤印数据集到 samples/:
//   samples/<sealId>/<paste>-<paper>/photo-1..5.png
//   samples/<sealId>/truth.json         矢量真值 (轮廓/缺口/尖角/毫米尺寸)
//   samples/manifest.json               数据集清单 (条件/路径/虚斑记录)
// 照片由 core/synth 按 3 种印泥 × 3 种纸张配方合成, 每张含随机积墨/露白/洇边/虚斑/毛边。
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildSeals } from '../src/core/synth/seals';
import { synthesizeDataset } from '../src/core/synth/simulate';
import { encodePNG } from './lib/png';

const root = process.cwd();
const outRoot = join(root, 'samples');
mkdirSync(outRoot, { recursive: true });

const COMBOS: Array<{ paste: string; paper: string; label: string }> = [
  { paste: 'zhusha', paper: 'shengxuan', label: '朱砂+生宣' },
  { paste: 'zhubiao', paper: 'maobian', label: '朱磦+毛边' },
  { paste: 'laozhu', paper: 'shuxuan', label: '老朱砂+熟宣' },
];
const COUNT = 5;
const manifest: any[] = [];

for (const seal of buildSeals()) {
  const sealDir = join(outRoot, seal.id);
  mkdirSync(sealDir, { recursive: true });
  // 真值 (纯数据序列化)
  writeFileSync(join(sealDir, 'truth.json'), JSON.stringify({
    id: seal.id, name: seal.name, mode: seal.mode,
    widthMm: seal.widthMm, heightMm: seal.heightMm, seed: seal.seed,
    coordinateSystem: 'canonical 0..1000 maps to widthMm/heightMm mm, y-down',
    shapes: seal.shapes, notches: seal.notches, corners: seal.corners,
  }, null, 2), 'utf8');

  for (const combo of COMBOS) {
    const dir = join(sealDir, `${combo.paste}-${combo.paper}`);
    mkdirSync(dir, { recursive: true });
    const ds = synthesizeDataset(seal, combo.paste, combo.paper, COUNT, 20261203,
      { photoP: 1024, renderR: 860 });
    const files: string[] = [];
    const artifactIndex: any[] = [];
    for (const sp of ds.photos) {
      const png = encodePNG(sp.photo.data as Uint8Array, sp.photo.width, sp.photo.height);
      const rel = `${seal.id}/${combo.paste}-${combo.paper}/photo-${sp.index + 1}.png`;
      writeFileSync(join(outRoot, rel), png);
      files.push(rel);
      for (const a of sp.artifacts) artifactIndex.push(a);
    }
    manifest.push({
      sealId: seal.id, sealName: seal.name, mode: seal.mode, sizeMm: seal.widthMm,
      paste: combo.paste, paper: combo.paper, label: combo.label,
      photoCount: COUNT, files,
      truth: `${seal.id}/truth.json`,
      artifactCount: artifactIndex.length,
      artifacts: artifactIndex,
    });
    console.log(`✓ ${seal.name} / ${combo.label}: ${COUNT} 张 -> ${files[0]} ... (虚斑事件 ${artifactIndex.length})`);
  }
}

writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify({
  generatedAt: new Date().toISOString(),
  description: '合成钤印数据集: 6 方带真值印面 × 3 印泥 × 3 纸张 × 5 照片; 每张照片的虚斑/毛边事件坐标见各条目 artifacts。',
  combos: COMBOS,
  datasets: manifest,
}, null, 2), 'utf8');

console.log(`\n数据集已写入 ${outRoot}; 共 ${manifest.length} 组 / ${manifest.length * COUNT} 张照片 + 6 份 truth.json + manifest.json`);
