// 浏览器端到端冒烟: 用本机 Chrome + puppeteer-core 驱动真实 UI,
// 走通 合成样张 -> WebGL2 分割 -> WebGL2 对正 -> Worker 判别拟合 -> 导出页,
// 收集控制台错误并截图到 reports/e2e/。需先启动 dev server (npm run dev)。
import puppeteer from 'puppeteer-core';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const URL = process.env.E2E_URL ?? 'http://127.0.0.1:5173/';
const SHOT_DIR = join(process.cwd(), 'reports', 'e2e');
mkdirSync(SHOT_DIR, { recursive: true });

const BROWSER_CANDIDATES = [
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
];
import { existsSync } from 'node:fs';
const executablePath = BROWSER_CANDIDATES.find(p => existsSync(p));
if (!executablePath) { console.error('未找到 Chrome/Edge'); process.exit(2); }
console.log('使用浏览器:', executablePath);

const errors: string[] = [];
const browser = await puppeteer.launch({
  executablePath,
  headless: true,
  args: ['--no-sandbox', '--disable-setuid-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--window-size=1440,1000'],
});
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 1000 });
page.on('console', m => { if (m.type() === 'error') errors.push('[console] ' + m.text()); });
page.on('pageerror', e => errors.push('[pageerror] ' + e.message));

const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));
async function shot(name: string) { await page.screenshot({ path: join(SHOT_DIR, `${name}.png`) }); console.log('截图', name); }
async function waitState(path: string, pred: (v: any) => boolean, timeout = 180000, label = path) {
  await page.waitForFunction((p: string, fnSrc: string) => {
    const st = (window as any).__YINBIAN__?.state;
    if (!st) return false;
    const v = p.split('.').reduce((o: any, k: string) => o?.[k], st);
    return new Function('v', `return (${fnSrc})(v)`)(v);
  }, { timeout, polling: 500 }, path, pred.toString());
  console.log('等待达成:', label);
}

const result: any = { url: URL, executablePath, steps: {}, errors };
try {
  await page.goto(URL, { waitUntil: 'networkidle0', timeout: 60000 });
  await sleep(800);
  await shot('01-import-empty');

  // 1) 合成 5 张默认样张 (朱文·方正四品 / 朱砂+生宣)
  await page.click('#synthBtn');
  await waitState('photos.length', (v: number) => v === 5, 180000, '合成 5 张照片');
  await waitState('busy', (v: string | null) => v === null, 30000, '合成结束');
  await sleep(500);
  await shot('02-import-photos');
  result.steps.synthPhotos = await page.evaluate(() => (window as any).__YINBIAN__.state.photos.map((p: any) => ({ id: p.id, w: p.w, h: p.h })));

  // 2) WebGL2 分割
  await page.click('#segBtn');
  await waitState('segDone', (v: boolean) => v === true, 240000, 'WebGL2 分割完成');
  await waitState('busy', (v: string | null) => v === null, 30000, '分割忙碌结束');
  await shot('03-segmented');

  // 3) 进入对正页并执行 WebGL2 对正
  await page.click('#toAlignBtn');
  await sleep(600);
  await shot('04-align-page');
  await page.click('#alignBtn');
  await waitState('alignments', (v: any) => Array.isArray(v) && v.length === 5, 360000, 'WebGL2 对正完成');
  await waitState('busy', (v: string | null) => v === null, 30000, '对正忙碌结束');
  await sleep(1200); // 等合成画布绘制
  await shot('05-aligned-composite');
  result.steps.alignments = await page.evaluate(() => (window as any).__YINBIAN__.state.alignments.map((a: any) => ({
    id: a.id, iou: Number(a.iou.toFixed(3)), theta: Number((Math.atan2(a.T.d, a.T.a) * 180 / Math.PI).toFixed(1)),
  })));

  // 4) 进入刀味判别页 (自动 init Worker)
  await page.click('#toKnifeBtn');
  await waitState('dto', (v: any) => !!v && !!v.svg, 180000, 'Worker 返回矢量结果');
  await sleep(1500);
  await shot('06-knife-result');
  result.steps.dto = await page.evaluate(() => {
    const d = (window as any).__YINBIAN__.state.dto;
    return {
      mode: d.mode, featureCount: d.features.length,
      keep: d.features.filter((f: any) => f.decision === 'keep').length,
      nodeStats: d.nodeStats,
      svgHasPath: d.svg.includes('<path'),
      svgLength: d.svg.length,
    };
  });

  // 5) 切换一个特征决策 (点击第一个开关)
  const decideBtns = await page.$$('[data-decide]');
  if (decideBtns.length) {
    const before = await page.evaluate(() => (window as any).__YINBIAN__.state.dto.features[0].decision);
    await decideBtns[0].click();
    await sleep(2500); // 等 Worker update 往返
    const after = await page.evaluate(() => (window as any).__YINBIAN__.state.dto.features.find((f: any) => f.id === (window as any).__YINBIAN__.state.overrides && false) || (window as any).__YINBIAN__.state.dto.features[0].decision);
    result.steps.toggle = { before, afterFirst: after };
    await shot('07-knife-toggled');
  }

  // 6) 导出页
  await page.click('.step-btn[data-route="export"]');
  await sleep(1200);
  await shot('08-export');
  result.steps.export = await page.evaluate(() => ({
    svgButtonDisabled: (document.querySelector('#dlSvg') as HTMLButtonElement)?.disabled,
    reportCards: document.querySelectorAll('.metric-card').length,
    reportTables: document.querySelectorAll('.report-table-wrap table').length,
    pageTextHasBenchmark: document.body.innerText.includes('验收指标'),
  }));

  result.ok = true;
} catch (e: any) {
  result.ok = false;
  result.fatal = String(e?.stack || e);
  try { await shot('99-error'); } catch { /* noop */ }
} finally {
  writeFileSync(join(process.cwd(), 'reports', 'e2e-result.json'), JSON.stringify(result, null, 2), 'utf8');
  console.log('\n=== E2E 结果 ===');
  console.log(JSON.stringify({ ok: result.ok, steps: result.steps, fatal: result.fatal, errorCount: errors.length }, null, 2));
  if (errors.length) console.log('控制台错误:\n' + errors.slice(0, 15).join('\n'));
  await browser.close();
  // 资源 404 (如 favicon) 属网络噪声; 真正的 JS 异常 (pageerror) 与 console error 仍记录
  const fatalErrors = errors.filter(e => !e.includes('Failed to load resource'));
  process.exit(result.ok && fatalErrors.length === 0 ? 0 : 1);
}
