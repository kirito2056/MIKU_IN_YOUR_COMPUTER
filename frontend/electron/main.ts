import { app, BrowserWindow, ipcMain, screen } from 'electron';
import * as path from 'path';
import { pathToFileURL } from 'url';

const isDev =
  process.env.NODE_ENV === 'development' ||
  (!app.isPackaged && process.env.MIKU_LOAD_DIST !== '1');
const DEV_SERVER_URL = 'http://localhost:5173';
const INDEX_HTML = path.join(__dirname, '..', 'index.html');
const CLICK_THROUGH_CHANNEL = 'miku:set-click-through';

function isAppUrl(target: string): boolean {
  try {
    const url = new URL(target);
    if (isDev) return url.origin === new URL(DEV_SERVER_URL).origin;
    return url.protocol === 'file:' && url.pathname === pathToFileURL(INDEX_HTML).pathname;
  } catch {
    return false;
  }
}

function createWindow() {
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;

  const mainWindow = new BrowserWindow({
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

  mainWindow.setIgnoreMouseEvents(true, { forward: true });

  mainWindow.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  mainWindow.webContents.on('will-navigate', (event, url) => {
    if (!isAppUrl(url)) event.preventDefault();
  });

  mainWindow.webContents.on('console-message', (details) => {
    console.log('[Renderer]', details.message);
  });

  if (isDev) {
    mainWindow.loadURL(DEV_SERVER_URL);
  } else {
    mainWindow.loadFile(INDEX_HTML);
  }
}

ipcMain.on(CLICK_THROUGH_CHANNEL, (event, ignore: unknown) => {
  if (typeof ignore !== 'boolean') return;
  const win = BrowserWindow.fromWebContents(event.sender);
  win?.setIgnoreMouseEvents(ignore, { forward: true });
});

app.whenReady().then(() => {
  createWindow();

  app.on('activate', function () {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', function () {
  if (process.platform !== 'darwin') app.quit();
});
