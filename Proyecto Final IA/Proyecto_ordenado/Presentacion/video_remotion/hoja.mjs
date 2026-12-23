// saca fotogramas sueltos para revisar: node hoja.mjs 10 200 ...
import {bundle} from '@remotion/bundler';
import {selectComposition, renderStill, openBrowser} from '@remotion/renderer';
import path from 'path';
const fr = process.argv.slice(2).map(Number);
const s = await bundle({entryPoint: path.resolve('src/index.ts')});
const b = await openBrowser('chrome');
const c = await selectComposition({serveUrl: s, id: 'Senas', puppeteerInstance: b});
for (const f of fr) await renderStill({serveUrl: s, composition: c, frame: f, output: `st/${String(f).padStart(5, '0')}.jpeg`, imageFormat: 'jpeg', scale: 0.4, puppeteerInstance: b});
console.log('ok', fr.length);
process.exit(0);
