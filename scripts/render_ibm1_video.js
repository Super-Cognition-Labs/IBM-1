#!/usr/bin/env node
'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const net = require('net');
const { spawn } = require('child_process');

const REPO_ROOT = path.resolve(__dirname, '..');
const SITE_DIR = path.join(REPO_ROOT, 'site');
const VIDEO_HTML = path.join(__dirname, 'ibm1_video.html');

function parseArgs(argv) {
  const opts = {
    out: path.join(REPO_ROOT, 'out', 'ibm1_video.mp4'),
    width: 1920,
    height: 1080,
    fps: 30,
    crf: 16,
    preset: 'slow',
    chrome: process.env.CHROME || '',
    format: 'png',
    stillsDir: '',
    headline: '',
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
    else if (a === '--crf') opts.crf = parseInt(next(), 10);
    else if (a === '--preset') opts.preset = next();
    else if (a === '--chrome') opts.chrome = next();
    else if (a === '--format') opts.format = next();
    else if (a === '--stills') opts.stillsDir = path.resolve(next());
    else if (a === '--headline') opts.headline = next();
    else throw new Error(`Unknown option: ${a}`);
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
    '/usr/bin/chromium',
  ];
  for (const c of candidates) if (fs.existsSync(c)) return c;
  throw new Error('Could not find Chrome/Chromium.');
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
};

function startStaticServer() {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = new URL(req.url, 'http://127.0.0.1').pathname;
      let filePath;
      if (urlPath === '/video.html') {
        filePath = VIDEO_HTML;
      } else {
        const rel = urlPath.replace(/^\/+/, '');
        filePath = path.resolve(SITE_DIR, rel);
        if (!filePath.startsWith(SITE_DIR + path.sep) && filePath !== SITE_DIR) {
          res.writeHead(403); res.end('Forbidden'); return;
        }
      }
      fs.readFile(filePath, (err, data) => {
        if (err) { res.writeHead(404); res.end('Not found'); return; }
        const ext = path.extname(filePath).toLowerCase();
        res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
        res.end(data);
      });
    });
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
    server.on('error', reject);
  });
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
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
  close() { try { this.ws.close(); } catch (_) {} }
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
    const ok = stream.write(buf, (err) => { if (err) reject(err); });
    if (ok) resolve();
    else stream.once('drain', resolve);
  });
}

async function main() {
  const opts = parseArgs(process.argv);
  const chromePath = findChrome(opts.chrome);
  const { server, port: httpPort } = await startStaticServer();
  const cdpPort = await getFreePort();
  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), 'ibm1-video-chrome-'));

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

    const query = new URLSearchParams({ manual: '1' });
    if (opts.headline) query.set('headline', opts.headline);
    const url = `http://127.0.0.1:${httpPort}/video.html?${query.toString()}`;
    await cdp.send('Page.navigate', { url });

    const readyEval = await cdp.send('Runtime.evaluate', {
      expression: `(async () => {
        const deadline = performance.now() + 25000;
        while (!window.__VIDEO && !window.__VIDEO_ERROR && performance.now() < deadline) {
          await new Promise((r) => setTimeout(r, 50));
        }
        if (window.__VIDEO_ERROR) throw new Error(window.__VIDEO_ERROR);
        if (!window.__VIDEO) throw new Error('Timed out waiting for window.__VIDEO');
        if (document.fonts && document.fonts.ready) await document.fonts.ready;
        window.__VIDEO.resize();
        window.__VIDEO.renderAtSec(0);
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        return { totalSec: window.__VIDEO.totalSec };
      })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (readyEval.exceptionDetails) {
      throw new Error(`Page init failed: ${readyEval.exceptionDetails.text}`);
    }
    const { totalSec } = readyEval.result.value;

    if (opts.stillsDir) {
      fs.mkdirSync(opts.stillsDir, { recursive: true });
      const stills = [
        ['01_act1_implicit', 3.2],
        ['02_act2_priors', 9.8],
        ['03_act3_probabilistic', 16.2],
        ['04_act4_mat1_eeg_to_image', 20.9],
        ['05_act5_void_hex_field', 33.8],
        ['06_act6_table_slide', 39.5],
        ['07_act7_outro_slide', 45.2],
      ];
      for (const [name, sec] of stills) {
        await cdp.send('Runtime.evaluate', {
          expression: `new Promise((r) => { window.__VIDEO.renderAtSec(${sec}); requestAnimationFrame(() => r(true)); })`,
          awaitPromise: true,
        });
        const { data } = await cdp.send('Page.captureScreenshot', { format: 'png', fromSurface: true });
        const file = path.join(opts.stillsDir, `${name}.png`);
        fs.writeFileSync(file, Buffer.from(data, 'base64'));
        console.log('wrote', file);
      }
      return;
    }

    const totalFrames = Math.round(totalSec * opts.fps);
    fs.mkdirSync(path.dirname(opts.out), { recursive: true });
    console.log(`Rendering ${totalFrames} frames (${totalSec.toFixed(1)}s @ ${opts.fps}fps, ${opts.width}x${opts.height}) -> ${opts.out}`);

    const vcodec = opts.format === 'jpeg' ? 'mjpeg' : 'png';
    ffmpeg = spawn('ffmpeg', [
      '-y', '-loglevel', 'error',
      '-f', 'image2pipe', '-vcodec', vcodec,
      '-framerate', String(opts.fps), '-i', '-',
      '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
      '-profile:v', 'high', '-preset', opts.preset, '-crf', String(opts.crf),
      '-movflags', '+faststart', opts.out,
    ], { stdio: ['pipe', 'inherit', 'inherit'] });

    const ffmpegDone = new Promise((resolve, reject) => {
      ffmpeg.on('error', reject);
      ffmpeg.on('close', (code) => code === 0 ? resolve() : reject(new Error(`ffmpeg exited ${code}`)));
    });

    const shotParams = opts.format === 'jpeg'
      ? { format: 'jpeg', quality: 96, fromSurface: true }
      : { format: 'png', fromSurface: true };

    const tStart = Date.now();
    for (let i = 0; i < totalFrames; i++) {
      const sec = (i / totalFrames) * totalSec;
      const stepRes = await cdp.send('Runtime.evaluate', {
        expression: `new Promise((r) => { window.__VIDEO.renderAtSec(${sec}); requestAnimationFrame(() => r(true)); })`,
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
          `\r  frame ${String(i + 1).padStart(4)}/${totalFrames} (${((100 * (i + 1)) / totalFrames).toFixed(1)}%) · ${rate.toFixed(1)} fps · ETA ${eta.toFixed(1)}s   `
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
      if (chromeProc.exitCode === null) { try { chromeProc.kill('SIGKILL'); } catch (_) {} }
    }
    try { fs.rmSync(tmpProfile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); } catch (_) {}
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
