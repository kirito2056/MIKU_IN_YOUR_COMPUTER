import { app, BrowserWindow, ipcMain, net, protocol, screen } from 'electron';
import * as path from 'path';
import { pathToFileURL } from 'url';

const isDev =
  process.env.MIKU_DEV === '1' ||
  process.env.NODE_ENV === 'development' ||
  process.argv.includes('--miku-dev');
const DEV_SERVER_URL = 'http://localhost:5173';
const APP_SCHEME = 'app';
const APP_HOST = 'miku';
const APP_INDEX_URL = `${APP_SCHEME}://${APP_HOST}/index.html`;
const DIST_DIR = path.resolve(__dirname, '..');
const CLICK_THROUGH_CHANNEL = 'miku:set-click-through';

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
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;

  const win = new BrowserWindow({
    width: width,
    height: height,
    x: 0,
    y: 0,
    transparent: true,
    frame: false,
    alwaysOnTop: true,
    skipTaskbar: true,
    hasShadow: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
    },
  });
  mainWindow = win;
  win.on('closed', () => {
    if (mainWindow === win) mainWindow = null;
  });

  const keepOnTop = () => win.setAlwaysOnTop(true, 'screen-saver');
  keepOnTop();
  win.on('blur', keepOnTop);
  win.on('show', keepOnTop);

  win.setIgnoreMouseEvents(true, { forward: true });

  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.webContents.on('will-navigate', (event, url) => {
    if (!isAppUrl(url)) event.preventDefault();
  });

  win.webContents.on('console-message', (details) => {
    console.log('[Renderer]', details.message);
  });

  win.loadURL(isDev ? DEV_SERVER_URL : APP_INDEX_URL);
}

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
