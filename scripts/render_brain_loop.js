#!/usr/bin/env node
// Render a seamless 360° looping animation of the IBM-1 brain model:
// rotates in its full-atlas implicit representation, materializes into a
// particular input-output mapping (bloom + monochrome drain + red->purple
// dependency traces + live-tracking SVG input/output annotations), then
// dematerializes back to the implicit representation, repeating around 360°.
//
// Zero npm dependencies: uses Node built-ins, local Chrome/Chromium via CDP,
// and ffmpeg.
//
// Usage:
//   node scripts/render_brain_loop.js
//   node scripts/render_brain_loop.js --out out/brain_loop.mp4 --fps 60 --width 1920 --height 1080
//   node scripts/render_brain_loop.js --models eeg_to_image,speech_envelope,meg_to_text,sleep_dynamics

'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const net = require('net');
const { spawn } = require('child_process');

const REPO_ROOT = path.resolve(__dirname, '..');
const SITE_DIR = path.join(REPO_ROOT, 'site');
const LOOP_HTML = path.join(__dirname, 'brain_loop.html');

function parseArgs(argv) {
  const opts = {
    out: path.join(REPO_ROOT, 'out', 'brain_loop.mp4'),
    width: 1920,
    height: 1080,
    fps: 30,
    holdSec: 1.73,
    transSec: 0.67,
    impSec: 0.80,
    models: 'eeg_to_image,meg_to_text,speech_envelope,eeg_source,bold_forward,fnirs_forward,tms_eeg_tep,invasive_bci,sleep_dynamics',
    az0: -25,
    crf: 16,
    preset: 'slow',
    chrome: process.env.CHROME || '',
    framesOnly: 0,
    format: 'png',
    stillsDir: '',
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    if (a === '--out') opts.out = path.resolve(next());
    else if (a === '--width') opts.width = parseInt(next(), 10);
    else if (a === '--height') opts.height = parseInt(next(), 10);
    else if (a === '--fps') opts.fps = parseInt(next(), 10);
    else if (a === '--hold-sec') opts.holdSec = parseFloat(next());
    else if (a === '--trans-sec') opts.transSec = parseFloat(next());
    else if (a === '--imp-sec') opts.impSec = parseFloat(next());
    else if (a === '--models') opts.models = next();
    else if (a === '--az0') opts.az0 = parseFloat(next());
    else if (a === '--crf') opts.crf = parseInt(next(), 10);
    else if (a === '--preset') opts.preset = next();
    else if (a === '--chrome') opts.chrome = next();
    else if (a === '--frames-only') opts.framesOnly = parseInt(next(), 10);
    else if (a === '--format') opts.format = next();
    else if (a === '--stills') opts.stillsDir = path.resolve(next());
    else if (a === '-h' || a === '--help') {
      console.log(
        'Usage: node scripts/render_brain_loop.js [options]\n' +
        '  --out <path>         Output MP4 path (default: out/brain_loop.mp4)\n' +
        '  --width <px>         Video width (default: 1920)\n' +
        '  --height <px>        Video height (default: 1080)\n' +
        '  --fps <n>            Framerate (default: 30)\n' +
        '  --cycle-sec <sec>    Seconds per materialization cycle (default: 6.0)\n' +
        '  --models <csv>       Comma-separated materialization ids\n' +
        '  --az0 <deg>          Starting azimuth in degrees (default: -25)\n' +
        '  --crf <n>            x264 CRF quality (default: 16)\n' +
        '  --preset <name>      x264 preset (default: slow)\n' +
        '  --chrome <path>      Chrome/Chromium binary path\n'
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown option: ${a}`);
    }
  }
  return opts;
}

function findChrome(explicit) {
  if (explicit) {
    if (!fs.existsSync(explicit)) throw new Error(`Chrome not found at ${explicit}`);
    return explicit;
  }
  const candidates = [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('Could not find Chrome/Chromium. Pass --chrome <path> or set CHROME.');
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
    srv.on('error', reject);
  });
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.woff2': 'font/woff2',
};

function startStaticServer() {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = new URL(req.url, 'http://127.0.0.1').pathname;
      let filePath;
      if (urlPath === '/loop.html') {
        filePath = LOOP_HTML;
      } else {
        const rel = urlPath.replace(/^\/+/, '');
        filePath = path.resolve(SITE_DIR, rel);
        if (!filePath.startsWith(SITE_DIR + path.sep) && filePath !== SITE_DIR) {
          res.writeHead(403);
          res.end('Forbidden');
          return;
        }
      }
      fs.readFile(filePath, (err, data) => {
        if (err) {
          res.writeHead(404);
          res.end('Not found');
          return;
        }
        const ext = path.extname(filePath).toLowerCase();
        res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
        res.end(data);
      });
    });
    server.listen(0, '127.0.0.1', () => {
      resolve({ server, port: server.address().port });
    });
    server.on('error', reject);
  });
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.events = new Map();
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve);
      this.ws.addEventListener('error', reject);
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          if (msg.error) p.reject(new Error(`CDP ${p.method}: ${msg.error.message}`));
          else p.resolve(msg.result);
        }
      } else if (msg.method) {
        const list = this.events.get(msg.method);
        if (list) list.forEach((fn) => fn(msg.params));
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  on(method, fn) {
    if (!this.events.has(method)) this.events.set(method, []);
    this.events.get(method).push(fn);
  }
  close() {
    try { this.ws.close(); } catch (_) {}
  }
}

async function waitForDebugger(port, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (res.ok) {
        const targets = await res.json();
        const page = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch (_) {}
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error('Timed out waiting for Chrome DevTools target');
}

function writeBuffer(stream, buf) {
  return new Promise((resolve, reject) => {
    const ok = stream.write(buf, (err) => {
      if (err) reject(err);
    });
    if (ok) resolve();
    else stream.once('drain', resolve);
  });
}

async function main() {
  const opts = parseArgs(process.argv);
  const chromePath = findChrome(opts.chrome);
  const { server, port: httpPort } = await startStaticServer();
  const cdpPort = await getFreePort();
  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), 'ibm1-loop-chrome-'));

  const isMac = process.platform === 'darwin';
  const chromeArgs = [
    '--headless=new',
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${tmpProfile}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    '--hide-scrollbars',
    '--force-device-scale-factor=1',
    `--window-size=${opts.width},${opts.height}`,
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    ...(isMac
      ? ['--use-gl=angle', '--use-angle=metal']
      : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']),
    'about:blank',
  ];

  const chromeProc = spawn(chromePath, chromeArgs, { stdio: ['ignore', 'ignore', 'pipe'] });
  let chromeStderr = '';
  chromeProc.stderr.on('data', (d) => { chromeStderr += d.toString(); });

  let cdp = null;
  let ffmpeg = null;

  try {
    const wsUrl = await waitForDebugger(cdpPort);
    cdp = new CDPClient(wsUrl);
    await cdp.ready;

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: opts.width,
      height: opts.height,
      deviceScaleFactor: 1,
      mobile: false,
    });

    const query = new URLSearchParams({
      manual: '1',
      models: opts.models,
      holdSec: String(opts.holdSec),
      transSec: String(opts.transSec),
      impSec: String(opts.impSec),
      az0: String(opts.az0),
    });
    const url = `http://127.0.0.1:${httpPort}/loop.html?${query.toString()}`;
    await cdp.send('Page.navigate', { url });

    // Wait for __LOOP initialization and webfont loading
    const readyEval = await cdp.send('Runtime.evaluate', {
      expression: `(async () => {
        const deadline = performance.now() + 20000;
        while (!window.__LOOP && !window.__LOOP_ERROR && performance.now() < deadline) {
          await new Promise((r) => setTimeout(r, 50));
        }
        if (window.__LOOP_ERROR) throw new Error(window.__LOOP_ERROR);
        if (!window.__LOOP) throw new Error('Timed out waiting for window.__LOOP');
        if (document.fonts && document.fonts.ready) await document.fonts.ready;
        window.__LOOP.resize();
        window.__LOOP.renderAtPhase(0);
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return {
          models: window.__LOOP.models,
          labels: window.__LOOP.labels,
          segments: window.__LOOP.segments,
          totalSec: window.__LOOP.totalSec,
        };
      })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (readyEval.exceptionDetails) {
      throw new Error(`Page init failed: ${readyEval.exceptionDetails.text}`);
    }
    const { models, labels, segments, totalSec } = readyEval.result.value;

    if (opts.stillsDir) {
      fs.mkdirSync(opts.stillsDir, { recursive: true });
      const phases = [['00_ibm1_start', 0.0]];
      let n = 1;
      for (const seg of segments) {
        const midU = ((seg.t0 + seg.t1) * 0.5) / totalSec;
        if (seg.kind === 'mat_hold') {
          phases.push([`${String(n++).padStart(2, '0')}_mat_${models[seg.idx]}`, midU]);
        } else if (seg.kind === 'mat_to_mat' && seg.from === 0) {
          phases.push([`${String(n++).padStart(2, '0')}_direct_morph_${models[seg.from]}_to_${models[seg.to]}`, midU]);
        }
      }
      phases.push([`${String(n++).padStart(2, '0')}_ibm1_end`, 1.0 - 1 / (totalSec * opts.fps)]);
      for (const [name, u] of phases) {
        await cdp.send('Runtime.evaluate', {
          expression: `new Promise((r) => { window.__LOOP.renderAtPhase(${u}); requestAnimationFrame(() => r(true)); })`,
          awaitPromise: true,
        });
        const { data } = await cdp.send('Page.captureScreenshot', { format: 'png', fromSurface: true });
        const file = path.join(opts.stillsDir, `${name}.png`);
        fs.writeFileSync(file, Buffer.from(data, 'base64'));
        console.log('wrote', file);
      }
      return;
    }

    const totalFrames = opts.framesOnly > 0 ? opts.framesOnly : Math.round(totalSec * opts.fps);

    fs.mkdirSync(path.dirname(opts.out), { recursive: true });
    console.log(
      `Rendering ${totalFrames} frames (${totalSec.toFixed(1)}s @ ${opts.fps}fps, ${opts.width}x${opts.height})` +
      `\n  sequence: IBM-1 -> ${labels.join(' -> ')} -> IBM-1` +
      `\n  output: ${opts.out}`
    );

    const vcodec = opts.format === 'jpeg' ? 'mjpeg' : 'png';
    ffmpeg = spawn('ffmpeg', [
      '-y',
      '-loglevel', 'error',
      '-f', 'image2pipe',
      '-vcodec', vcodec,
      '-framerate', String(opts.fps),
      '-i', '-',
      '-c:v', 'libx264',
      '-pix_fmt', 'yuv420p',
      '-profile:v', 'high',
      '-preset', opts.preset,
      '-crf', String(opts.crf),
      '-movflags', '+faststart',
      opts.out,
    ], { stdio: ['pipe', 'inherit', 'inherit'] });

    const ffmpegDone = new Promise((resolve, reject) => {
      ffmpeg.on('error', reject);
      ffmpeg.on('close', (code) => {
        if (code === 0) resolve();
        else reject(new Error(`ffmpeg exited with code ${code}`));
      });
    });

    const shotParams = opts.format === 'jpeg'
      ? { format: 'jpeg', quality: 96, fromSurface: true }
      : { format: 'png', fromSurface: true };

    const tStart = Date.now();
    for (let i = 0; i < totalFrames; i++) {
      const u = i / totalFrames;
      const stepRes = await cdp.send('Runtime.evaluate', {
        expression: `new Promise((r) => { window.__LOOP.renderAtPhase(${u}); requestAnimationFrame(() => r(true)); })`,
        awaitPromise: true,
      });
      if (stepRes.exceptionDetails) {
        throw new Error(`Frame ${i} error: ${stepRes.exceptionDetails.text}`);
      }
      const { data } = await cdp.send('Page.captureScreenshot', shotParams);
      await writeBuffer(ffmpeg.stdin, Buffer.from(data, 'base64'));

      if ((i + 1) % opts.fps === 0 || i === totalFrames - 1) {
        const elapsed = (Date.now() - tStart) / 1000;
        const rate = (i + 1) / elapsed;
        const eta = (totalFrames - (i + 1)) / rate;
        process.stdout.write(
          `\r  frame ${String(i + 1).padStart(4)}/${totalFrames} ` +
          `(${((100 * (i + 1)) / totalFrames).toFixed(1)}%) · ${rate.toFixed(1)} fps · ETA ${eta.toFixed(1)}s   `
        );
      }
    }
    process.stdout.write('\n');

    ffmpeg.stdin.end();
    await ffmpegDone;

    const stat = fs.statSync(opts.out);
    console.log(`Done: ${opts.out} (${(stat.size / (1024 * 1024)).toFixed(2)} MB)`);
  } catch (err) {
    if (ffmpeg) { try { ffmpeg.kill(); } catch (_) {} }
    if (chromeStderr) console.error('Chrome stderr:\n', chromeStderr.slice(-1500));
    throw err;
  } finally {
    if (cdp) cdp.close();
    server.close();
    if (chromeProc.exitCode === null) {
      chromeProc.kill('SIGTERM');
      await Promise.race([
        new Promise((r) => chromeProc.once('exit', r)),
        new Promise((r) => setTimeout(r, 2000)),
      ]);
      if (chromeProc.exitCode === null) {
        try { chromeProc.kill('SIGKILL'); } catch (_) {}
      }
    }
    try { fs.rmSync(tmpProfile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); } catch (_) {}
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
