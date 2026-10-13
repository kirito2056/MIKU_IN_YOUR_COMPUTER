import koffi from 'koffi';

export interface Strip {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface WindowRect extends Strip {
  id: string;
  maximized: boolean;
}

const DWMWA_EXTENDED_FRAME_BOUNDS = 9;
const DWMWA_CLOAKED = 14;
const GW_HWNDPREV = 3;
const GWL_EXSTYLE = -20;
const WS_EX_TRANSPARENT = 0x20;
const IGNORED_CLASSES = new Set(['Progman', 'WorkerW', 'Shell_TrayWnd', 'Shell_SecondaryTrayWnd']);

const user32 = koffi.load('user32.dll');
const dwmapi = koffi.load('dwmapi.dll');
const RECT = koffi.struct('RECT', { left: 'int32', top: 'int32', right: 'int32', bottom: 'int32' });

const GetForegroundWindow = user32.func('void * __stdcall GetForegroundWindow()');
const GetWindow = user32.func('void * __stdcall GetWindow(void *hWnd, uint32_t cmd)');
const IsWindow = user32.func('bool __stdcall IsWindow(void *hWnd)');
const IsIconic = user32.func('bool __stdcall IsIconic(void *hWnd)');
const IsZoomed = user32.func('bool __stdcall IsZoomed(void *hWnd)');
const IsWindowVisible = user32.func('bool __stdcall IsWindowVisible(void *hWnd)');
const GetWindowLongPtrW = user32.func('intptr_t __stdcall GetWindowLongPtrW(void *hWnd, int index)');
const GetClassNameW = user32.func('int __stdcall GetClassNameW(void *hWnd, _Out_ uint8_t *buf, int maxCount)');
const DwmGetWindowAttribute = dwmapi.func(
  'long __stdcall DwmGetWindowAttribute(void *hWnd, uint32_t attr, _Out_ RECT *out, uint32_t size)',
);
const DwmGetCloaked = dwmapi.func(
  'long __stdcall DwmGetWindowAttribute(void *hWnd, uint32_t attr, _Out_ uint32_t *out, uint32_t size)',
);

function className(hwnd: unknown): string {
  const buf = Buffer.alloc(512);
  const len = GetClassNameW(hwnd, buf, 256);
  return buf.toString('utf16le', 0, len * 2);
}

function isCloaked(hwnd: unknown): boolean {
  const out = [0];
  return DwmGetCloaked(hwnd, DWMWA_CLOAKED, out, 4) === 0 && out[0] !== 0;
}

function frameRect(hwnd: unknown): Strip | null {
  const rect = { left: 0, top: 0, right: 0, bottom: 0 };
  if (DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, rect, koffi.sizeof(RECT)) !== 0) return null;
  if (rect.right <= rect.left || rect.bottom <= rect.top) return null;
  return rect;
}

export function getForegroundWindowRect(ownHwnd: bigint): WindowRect | 'self' | null {
  const hwnd = GetForegroundWindow();
  if (!hwnd) return null;
  const address = koffi.address(hwnd);
  if (address === ownHwnd) return 'self';
  if (IsIconic(hwnd) || !IsWindowVisible(hwnd)) return null;
  if (IGNORED_CLASSES.has(className(hwnd))) return null;
  const rect = frameRect(hwnd);
  if (!rect) return null;
  return { id: address.toString(), ...rect, maximized: IsZoomed(hwnd) };
}

export function isWindowShown(id: string): boolean {
  const hwnd = BigInt(id);
  return IsWindow(hwnd) && IsWindowVisible(hwnd) && !IsIconic(hwnd) && !isCloaked(hwnd);
}

export function coveredRatio(id: string, ownHwnd: bigint, strip: Strip): number {
  const width = strip.right - strip.left;
  if (width <= 0) return 0;
  const spans: [number, number][] = [];
  for (let hwnd = GetWindow(BigInt(id), GW_HWNDPREV); hwnd; hwnd = GetWindow(hwnd, GW_HWNDPREV)) {
    if (koffi.address(hwnd) === ownHwnd) continue;
    if (!IsWindowVisible(hwnd) || IsIconic(hwnd) || isCloaked(hwnd)) continue;
    if (Number(GetWindowLongPtrW(hwnd, GWL_EXSTYLE)) & WS_EX_TRANSPARENT) continue;
    if (IGNORED_CLASSES.has(className(hwnd))) continue;
    const rect = frameRect(hwnd);
    if (!rect || rect.top >= strip.bottom || rect.bottom <= strip.top) continue;
    const left = Math.max(rect.left, strip.left);
    const right = Math.min(rect.right, strip.right);
    if (right > left) spans.push([left, right]);
  }
  spans.sort((a, b) => a[0] - b[0]);
  let covered = 0;
  let end = strip.left;
  for (const [left, right] of spans) {
    if (right <= end) continue;
    covered += right - Math.max(left, end);
    end = right;
  }
  return covered / width;
}
