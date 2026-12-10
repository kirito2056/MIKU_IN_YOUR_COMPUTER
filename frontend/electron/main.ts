import { app, BrowserWindow, ipcMain, net, protocol, screen } from 'electron';
import * as path from 'path';
import { pathToFileURL } from 'url';
import type { WindowRect } from './foregroundWindow';

const isDev =
  process.env.MIKU_DEV === '1' ||
  process.env.NODE_ENV === 'development' ||
  process.argv.includes('--miku-dev');
const DEV_SERVER_URL = 'http://localhost:5173';
const LOAD_RETRY_MS = 1000;
const APP_SCHEME = 'app';
const APP_HOST = 'miku';
const APP_INDEX_URL = `${APP_SCHEME}://${APP_HOST}/index.html`;
const DIST_DIR = path.resolve(__dirname, '..');
const CLICK_THROUGH_CHANNEL = 'miku:set-click-through';
const PERCH_TARGET_CHANNEL = 'miku:perch-target';
const PERCH_FEET_CHANNEL = 'miku:perch-feet';
const PERCH_POLL_MS = 150;
const PERCH_ANCHOR = 0.8;
const PERCH_EDGE_MARGIN = 60;
const COVER_STRIP_DIP = 12;
const COVER_RATIO = 0.5;
const COVER_DEBOUNCE_MS = 300;
const DROP_HOLD_MS = 1000;

type PerchBlock = 'minimized' | 'maximized' | 'covered';
type PerchTarget = { id: string; left: number; top: number; right: number; blocked?: PerchBlock };
type PerchFeet = { id: string; halfWidth: number };
let currentPerchTarget: PerchTarget | null = null;
let perchFeet: PerchFeet | null = null;

protocol.registerSchemesAsPrivileged([
  {
    scheme: APP_SCHEME,
    privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true },
  },
]);

let mainWindow: BrowserWindow | null = null;

function isAppUrl(target: string): boolean {
  try {
    const url = new URL(target);
    if (isDev) return url.origin === new URL(DEV_SERVER_URL).origin;
    return url.protocol === `${APP_SCHEME}:` && url.host === APP_HOST;
  } catch {
    return false;
  }
}

function resolveDistFile(requestUrl: string): string | null {
  try {
    const url = new URL(requestUrl);
    if (url.host !== APP_HOST) return null;
    const pathname = decodeURIComponent(url.pathname);
    const filePath = path.resolve(DIST_DIR, `.${pathname === '/' ? '/index.html' : pathname}`);
    const relative = path.relative(DIST_DIR, filePath);
    if (!relative || relative.startsWith('..') || path.isAbsolute(relative)) return null;
    return filePath;
  } catch {
    return null;
  }
}

function registerAppProtocol() {
  protocol.handle(APP_SCHEME, (request) => {
    const filePath = resolveDistFile(request.url);
    if (!filePath) return new Response('Not Found', { status: 404 });
    return net.fetch(pathToFileURL(filePath).toString());
  });
}

function createWindow() {
  const win = new BrowserWindow({
    ...screen.getPrimaryDisplay().workArea,
    transparent: true,
    frame: false,
    alwaysOnTop: true,
    skipTaskbar: true,
    hasShadow: false,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
    },
  });
  mainWindow = win;
  let loadRetry: ReturnType<typeof setTimeout> | undefined;
  win.on('closed', () => {
    clearTimeout(loadRetry);
    if (mainWindow === win) mainWindow = null;
  });

  win.once('ready-to-show', () => win.showInactive());

  const keepOnTop = () => win.setAlwaysOnTop(true, 'screen-saver');
  keepOnTop();
  win.on('blur', keepOnTop);
  win.on('show', keepOnTop);

  win.setIgnoreMouseEvents(true, { forward: true });
  win.webContents.on('render-process-gone', () => {
    if (!win.isDestroyed()) win.setIgnoreMouseEvents(true, { forward: true });
  });

  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.webContents.on('will-navigate', (event, url) => {
    if (!isAppUrl(url)) event.preventDefault();
  });

  win.webContents.on('console-message', (details) => {
    console.log('[Renderer]', details.message);
  });

  const loadPage = () => {
    win.loadURL(isDev ? DEV_SERVER_URL : APP_INDEX_URL).catch(() => {
      if (!win.isDestroyed()) loadRetry = setTimeout(loadPage, LOAD_RETRY_MS);
    });
  };
  loadPage();
  watchPerchTarget(win);
}

function moveToDisplay(win: BrowserWindow, display: Electron.Display) {
  const area = display.workArea;
  const sameBounds = (b: Electron.Rectangle) =>
    b.x === area.x && b.y === area.y && b.width === area.width && b.height === area.height;
  if (sameBounds(win.getBounds())) return;
  win.setBounds(area);
  if (!sameBounds(win.getBounds())) win.setBounds(area);
}

function watchPerchTarget(win: BrowserWindow) {
  if (process.platform !== 'win32') return;
  const { coveredRatio, getForegroundWindowRect, isWindowShown } =
    require('./foregroundWindow') as typeof import('./foregroundWindow');
  const handle = win.getNativeWindowHandle();
  const ownHwnd = handle.length === 4 ? BigInt(handle.readUInt32LE(0)) : handle.readBigUInt64LE(0);
  let last = '';
  let standing: PerchTarget | null = null;
  let hold: { target: PerchTarget; until: number } | null = null;
  let coveredSince: { id: string; at: number } | null = null;

  const send = (target: PerchTarget | null) => {
    const serialized = JSON.stringify(target);
    if (serialized === last) return;
    last = serialized;
    currentPerchTarget = target;
    win.webContents.send(PERCH_TARGET_CHANNEL, target);
  };

  const isCovered = (found: WindowRect, inset: number, span: number, scale: number, now: number) => {
    const feet = perchFeet?.id === found.id ? perchFeet : null;
    const margin = Math.min(PERCH_EDGE_MARGIN, span / 2);
    const center = inset + Math.min(Math.max(span * PERCH_ANCHOR, margin), span - margin);
    const strip = feet && {
      left: found.left + Math.round((center - feet.halfWidth) * scale),
      right: found.left + Math.round((center + feet.halfWidth) * scale),
      top: found.top,
      bottom: found.top + Math.round(COVER_STRIP_DIP * scale),
    };
    if (!strip || coveredRatio(found.id, ownHwnd, strip) < COVER_RATIO) {
      coveredSince = null;
      return false;
    }
    if (coveredSince?.id !== found.id) coveredSince = { id: found.id, at: now };
    return now - coveredSince.at >= COVER_DEBOUNCE_MS;
  };

  const timer = setInterval(() => {
    if (win.isDestroyed()) return;
    const now = performance.now();
    if (hold && now < hold.until) return;
    hold = null;
    const found = getForegroundWindowRect(ownHwnd);
    if (standing && (found === 'self' || found?.id !== standing.id) && !isWindowShown(standing.id)) {
      coveredSince = null;
      hold = { target: { ...standing, blocked: 'minimized' }, until: now + DROP_HOLD_MS };
      standing = null;
      send(hold.target);
      return;
    }
    if (found === 'self') {
      coveredSince = null;
      return;
    }
    let target: PerchTarget | null = null;
    if (found) {
      const dip = screen.screenToDipRect(null, {
        x: found.left,
        y: found.top,
        width: found.right - found.left,
        height: found.bottom - found.top,
      });
      const display = screen.getDisplayMatching(dip);
      moveToDisplay(win, display);
      const bounds = win.getBounds();
      const windowLeft = dip.x - bounds.x;
      const left = Math.max(0, windowLeft);
      const top = dip.y - bounds.y;
      const right = Math.min(bounds.width, windowLeft + dip.width);
      if (right > left && top < bounds.height) {
        target = { id: found.id, left: Math.round(left), top: Math.round(top), right: Math.round(right) };
        if (found.maximized) target.blocked = 'maximized';
        else if (isCovered(found, left - windowLeft, target.right - target.left, display.scaleFactor, now)) {
          target.blocked = 'covered';
        }
      }
    }
    if (!target || target.blocked === 'maximized') coveredSince = null;
    standing = target && !target.blocked ? target : null;
    send(target);
  }, PERCH_POLL_MS);
  win.on('closed', () => clearInterval(timer));
}

ipcMain.handle(PERCH_TARGET_CHANNEL, () => currentPerchTarget);

ipcMain.on(PERCH_FEET_CHANNEL, (_event, feet: unknown) => {
  if (typeof feet !== 'object' || feet === null) return;
  const { id, from, to } = feet as Record<string, unknown>;
  if (typeof id !== 'string' || typeof from !== 'number' || typeof to !== 'number') return;
  if (!Number.isFinite(from) || !Number.isFinite(to) || to <= from) return;
  perchFeet = { id, halfWidth: (to - from) / 2 };
});

ipcMain.on(CLICK_THROUGH_CHANNEL, (event, ignore: unknown) => {
  if (typeof ignore !== 'boolean') return;
  const win = BrowserWindow.fromWebContents(event.sender);
  win?.setIgnoreMouseEvents(ignore, { forward: true });
});

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (!mainWindow) return;
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
  });

  app.whenReady().then(() => {
    registerAppProtocol();
    createWindow();

    app.on('activate', function () {
      if (BrowserWindow.getAllWindows().length === 0) createWindow();
    });
  });

  app.on('window-all-closed', function () {
    if (process.platform !== 'darwin') app.quit();
  });
}
