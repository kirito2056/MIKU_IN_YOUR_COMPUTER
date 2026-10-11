import koffi from 'koffi';

export interface WindowRect {
  id: string;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

const DWMWA_EXTENDED_FRAME_BOUNDS = 9;
const IGNORED_CLASSES = new Set(['Progman', 'WorkerW', 'Shell_TrayWnd', 'Shell_SecondaryTrayWnd']);

const user32 = koffi.load('user32.dll');
const dwmapi = koffi.load('dwmapi.dll');
const RECT = koffi.struct('RECT', { left: 'int32', top: 'int32', right: 'int32', bottom: 'int32' });

const GetForegroundWindow = user32.func('void * __stdcall GetForegroundWindow()');
const IsIconic = user32.func('bool __stdcall IsIconic(void *hWnd)');
const IsWindowVisible = user32.func('bool __stdcall IsWindowVisible(void *hWnd)');
const GetClassNameW = user32.func('int __stdcall GetClassNameW(void *hWnd, _Out_ uint8_t *buf, int maxCount)');
const DwmGetWindowAttribute = dwmapi.func(
  'long __stdcall DwmGetWindowAttribute(void *hWnd, uint32_t attr, _Out_ RECT *out, uint32_t size)',
);

function className(hwnd: unknown): string {
  const buf = Buffer.alloc(512);
  const len = GetClassNameW(hwnd, buf, 256);
  return buf.toString('utf16le', 0, len * 2);
}

export function getForegroundWindowRect(ownHwnd: bigint): WindowRect | 'self' | null {
  const hwnd = GetForegroundWindow();
  if (!hwnd) return null;
  const address = koffi.address(hwnd);
  if (address === ownHwnd) return 'self';
  if (IsIconic(hwnd) || !IsWindowVisible(hwnd)) return null;
  if (IGNORED_CLASSES.has(className(hwnd))) return null;
  const rect = { left: 0, top: 0, right: 0, bottom: 0 };
  if (DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, rect, koffi.sizeof(RECT)) !== 0) return null;
  if (rect.right <= rect.left || rect.bottom <= rect.top) return null;
  return { id: address.toString(), ...rect };
}
