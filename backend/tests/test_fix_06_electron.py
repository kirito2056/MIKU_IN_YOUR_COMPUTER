import shutil
import subprocess
import unittest
from pathlib import Path


MAIN = Path(__file__).resolve().parents[2] / "frontend/electron/main.ts"
HARNESS = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { EventEmitter } = require('node:events');
function stripTypes(source) {
  try {
    return require('node:module').stripTypeScriptTypes(source);
  } catch (error) {
    return require('@babel/core').transformSync(source, {
      filename: 'main.ts', babelrc: false, configFile: false,
      plugins: [require('@babel/plugin-transform-typescript')],
    }).code;
  }
}
const scenario = process.argv[1];
let now = 0;
let wall = 100000;
let foreground = null;
let shown = true;
let coverage = () => 0;
const handleBytes = scenario === 'handle4' ? 4 : 8;
const ownHandle = handleBytes === 4 ? 0xf000007bn : (1n << 40n) + 123n;
let online = !scenario.startsWith('retry');
const intervals = new Map();
const timeouts = new Map();
let nextTimer = 0;
const scale = scenario === 'clipping' ? 1.5 : 1;
const display = {workArea: {x: 40, y: 30, width: 1920, height: 1080}, scaleFactor: scale};
const strips = [];
const handles = [];
const app = new EventEmitter();
app.requestSingleInstanceLock = () => true;
app.whenReady = () => Promise.resolve();
app.quit = () => {};
const ipcMain = new EventEmitter();
const handlers = new Map();
ipcMain.handle = (name, fn) => handlers.set(name, fn);
class BrowserWindow extends EventEmitter {
  static windows = [];
  static fromWebContents(sender) { return this.windows.find(win => win.webContents === sender); }
  constructor(options) {
    super();
    this.bounds = {x: options.x, y: options.y, width: options.width, height: options.height};
    this.ignore = null;
    this.loads = 0;
    this.destroyed = false;
    this.webContents = new EventEmitter();
    this.webContents.send = () => {};
    this.webContents.setWindowOpenHandler = () => {};
    BrowserWindow.windows.push(this);
  }
  setAlwaysOnTop() {}
  showInactive() {}
  isDestroyed() { return this.destroyed; }
  setIgnoreMouseEvents(ignore) { this.ignore = ignore; }
  getNativeWindowHandle() {
    const buffer = Buffer.alloc(handleBytes);
    if (handleBytes === 4) buffer.writeUInt32LE(Number(ownHandle), 0);
    else buffer.writeBigUInt64LE(ownHandle, 0);
    return buffer;
  }
  getBounds() { return {...this.bounds}; }
  setBounds(bounds) { this.bounds = {...bounds}; }
  loadURL() {
    this.loads += 1;
    if (!online) {
      this.webContents.emit('did-fail-load', {}, -102, 'ERR_CONNECTION_REFUSED', 'http://localhost:5173', true);
      return Promise.reject(new Error('ERR_CONNECTION_REFUSED'));
    }
    this.webContents.emit('did-finish-load');
    return Promise.resolve();
  }
}
const electron = {
  app, BrowserWindow, ipcMain,
  protocol: {registerSchemesAsPrivileged() {}, handle() {}}, net: {},
  screen: {
    getPrimaryDisplay: () => ({...display, workAreaSize: {width: 1920, height: 1080}}),
    getDisplayMatching: () => display,
    screenToDipRect: (_win, {x, y, width, height}) => ({
      x: x / scale, y: y / scale, width: width / scale, height: height / scale,
    }),
  },
};
const native = {
  getForegroundWindowRect: handle => {handles.push(handle); return foreground;},
  isWindowShown: () => shown,
  coveredRatio: (_id, _handle, strip) => {strips.push(strip); return coverage(strip);},
};
const clock = {now: () => now};
const context = vm.createContext({
  console, URL, __dirname: require('node:path').dirname(process.argv[2]),
  process: {platform: 'win32', env: {MIKU_DEV: '1'}, argv: []},
  performance: clock,
  require: name => (name === './foregroundWindow' ? native : require(name)),
  Date: class extends Date {static now() {return wall;}},
  setInterval: (fn, ms) => {const id = ++nextTimer; intervals.set(id, fn); return id;},
  clearInterval: id => intervals.delete(id),
  setTimeout: (fn, ms) => {const id = ++nextTimer; timeouts.set(id, {fn, at: now + ms}); return id;},
  clearTimeout: id => timeouts.delete(id),
});
async function synthetic(exports) {
  const module = new vm.SyntheticModule(Object.keys(exports), function () {
    for (const [key, value] of Object.entries(exports)) this.setExport(key, value);
  }, {context});
  return module;
}
async function flush() {await new Promise(setImmediate);}
async function advance(ms) {
  now += ms;
  wall += ms;
  for (const [id, timer] of [...timeouts]) {
    if (timer.at <= now) {timeouts.delete(id); timer.fn();}
  }
  await flush();
}
async function poll(ms = 150) {
  await advance(ms);
  for (const fn of intervals.values()) fn();
  await flush();
}
function target() {return handlers.get('miku:perch-target')();}
function feet(from = 750, to = 850) {
  ipcMain.emit('miku:perch-feet', {}, {id: '7', from, to});
}
function windowRect(left = 100, right = 1100, top = 500) {
  return {id: '7', left, right, top, bottom: 1000, maximized: false};
}
(async () => {
  const source = stripTypes(fs.readFileSync(process.argv[2], 'utf8'));
  const module = new vm.SourceTextModule(source, {context});
  await module.link(async name => {
    if (name === 'electron') return synthetic(electron);
    if (name === './foregroundWindow') return synthetic(native);
    if (name === 'perf_hooks' || name === 'node:perf_hooks') return synthetic({performance: clock});
    return synthetic(require(name));
  });
  await module.evaluate();
  await flush();
  const win = BrowserWindow.windows[0];
  if (scenario === 'origin') {
    assert.equal(win.bounds.x, 40);
    assert.equal(win.bounds.y, 30);
  } else if (scenario === 'handle4' || scenario === 'handle8') {
    foreground = windowRect();
    await poll();
    assert.equal(target().id, '7');
    assert.equal(handles[0], ownHandle);
  } else if (scenario === 'clipping') {
    foreground = windowRect(0, 4500);
    await poll();
    assert.equal(target().left, 0);
    assert.equal(target().right, 1920);
    feet(1486, 1586);
    await poll();
    assert.equal(strips.at(-1).left, 1526 * scale);
    assert.equal(strips.at(-1).right, 1626 * scale);
  } else if (scenario === 'narrow') {
    foreground = windowRect(100, 200);
    await poll();
    feet(40, 60);
    await poll();
    assert.equal(strips.at(-1).left, 140);
    assert.equal(strips.at(-1).right, 160);
  } else if (scenario === 'resize') {
    foreground = windowRect();
    await poll();
    feet();
    coverage = strip => strip.left > 700 ? 1 : 0;
    await poll();
    await poll(301);
    assert.equal(target().blocked, 'covered');
    foreground = windowRect(100, 1050);
    await poll();
    assert.equal(target().blocked, 'covered');
    foreground = windowRect(100, 600);
    await poll();
    assert.equal(target().blocked, undefined);
    feet(350, 450);
    await poll();
    assert.equal(target().blocked, undefined);
  } else if (scenario === 'null-debounce' || scenario === 'self-debounce') {
    foreground = windowRect();
    await poll();
    feet();
    coverage = () => 1;
    await poll();
    foreground = scenario === 'null-debounce' ? null : 'self';
    await poll(200);
    foreground = windowRect();
    await poll(500);
    assert.equal(target().blocked, undefined);
    await poll(301);
    assert.equal(target().blocked, 'covered');
  } else if (scenario === 'self-closed' || scenario === 'monotonic') {
    foreground = windowRect();
    await poll();
    shown = false;
    foreground = scenario === 'self-closed' ? 'self' : windowRect(200, 1000);
    if (scenario === 'monotonic') foreground.id = '8';
    await poll();
    assert.equal(target().id, '7');
    assert.equal(target().blocked, 'minimized');
    if (scenario === 'monotonic') {
      wall -= 1000000;
      shown = true;
      await poll(1001);
      assert.equal(target().id, '8');
      assert.equal(target().blocked, undefined);
    }
  } else if (scenario === 'negative-top') {
    foreground = windowRect();
    await poll();
    foreground = windowRect(100, 1100, 0);
    await poll();
    assert.equal(target().id, '7');
    assert.equal(target().top, -30);
  } else if (scenario === 'retry') {
    assert.equal(win.loads, 1);
    online = true;
    for (let i = 0; i < 10 && win.loads === 1; i++) await advance(1000);
    assert.equal(win.loads, 2);
    await advance(10000);
    assert.equal(win.loads, 2);
  } else if (scenario === 'retry-close') {
    assert.equal(win.loads, 1);
    win.destroyed = true;
    win.emit('closed');
    await advance(10000);
    assert.equal(win.loads, 1);
    assert.equal(timeouts.size, 0);
  } else if (scenario === 'renderer-gone') {
    ipcMain.emit('miku:set-click-through', {sender: win.webContents}, false);
    assert.equal(win.ignore, false);
    win.webContents.emit('render-process-gone', {}, {reason: 'crashed'});
    assert.equal(win.ignore, true);
  } else {
    throw new Error(`Unknown scenario ${scenario}`);
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
"""


class ElectronRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = shutil.which("node")
        if cls.node is None:
            raise unittest.SkipTest("Node.js is unavailable")
        probe = subprocess.run(
            [
                cls.node,
                "--experimental-vm-modules",
                "-e",
                "try { require('node:module').stripTypeScriptTypes('const value: number = 1'); } catch (error) { require('@babel/core'); require('@babel/plugin-transform-typescript'); } if (!require('node:vm').SourceTextModule) process.exit(1)",
            ],
            capture_output=True,
            text=True,
        )
        if probe.returncode:
            raise unittest.SkipTest("Node.js TypeScript stripping or VM modules are unavailable")

    def test_electron_regressions(self):
        scenarios = (
            "origin", "handle4", "handle8", "clipping", "narrow", "resize",
            "null-debounce", "self-debounce", "self-closed", "monotonic",
            "negative-top", "retry", "retry-close", "renderer-gone",
        )
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                result = subprocess.run(
                    [self.node, "--experimental-vm-modules", "-e", HARNESS, scenario, str(MAIN)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
