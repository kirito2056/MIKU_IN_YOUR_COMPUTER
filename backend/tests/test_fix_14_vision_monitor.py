from pathlib import Path
import shutil
import subprocess

import pytest


HTML = Path(__file__).parents[1] / "static" / "vision_monitor.html"
HARNESS = r"""
import assert from 'node:assert/strict';
import vm from 'node:vm';
import fs from 'node:fs';
const html = fs.readFileSync(process.argv[1], 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
class Element {
  constructor(tag = 'div') {
    this.tagName = tag.toUpperCase();
    this.style = {};
    this.children = [];
    this.listeners = {};
    this.textContent = '';
    this.classList = {
      values: new Set(),
      contains(value) { return this.values.has(value); },
      add(value) { this.values.add(value); },
      remove(value) { this.values.delete(value); },
    };
  }
  addEventListener(name, listener) { this.listeners[name] = listener; }
  append(...children) { this.children.push(...children); }
  appendChild(child) { this.children.push(child); }
  prepend(child) { this.children.unshift(child); }
  removeChild(child) { this.children.splice(this.children.indexOf(child), 1); }
  get lastChild() { return this.children.at(-1); }
  hasAttribute(name) { return Object.hasOwn(this, name); }
  removeAttribute(name) { delete this[name]; }
}
const elements = {};
const element = id => elements[id] ||= new Element();
const timers = [];
let resolveInitialState;
let fetchImpl = () => new Promise(resolve => { resolveInitialState = resolve; });
const requests = [];
const sandbox = {
  document: { getElementById: element, createElement: tag => new Element(tag) },
  fetch: (...args) => { requests.push(args); return fetchImpl(...args); },
  setTimeout: (callback, delay) => { timers.push({callback, delay}); return timers.length; },
  clearTimeout: () => {},
  setInterval: (callback, delay) => { timers.push({callback, delay, repeat: true}); return timers.length; },
  Date, console,
};
vm.createContext(sandbox);
vm.runInContext(source, sandbox);
const run = code => vm.runInContext(code, sandbox);
const frame = (id, timestamp, events = {}) => ({
  frame_id: id, timestamp,
  faces: {detected: false, count: 0, expressions: [], recognized_user: null},
  gesture: {type: 'none', hand_count: 0, confidence: 0},
  posture: {type: 'normal', head_angle: 0, shoulder_alignment: 0},
  environment: {light: 'normal', light_level: .5, motion: false},
  events,
});
const render = value => { sandbox.data = value; run('render(data)'); };
"""


def run_browser_check(check):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the monitor browser harness")
    result = subprocess.run(
        [node, "--input-type=module", "-e", HARNESS + check, str(HTML)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_null_analysis_clears_previous_display():
    run_browser_check(r"""
render({running: true, eye1: frame(2, 10)});
render({running: true, eye1: null});
for (const name of ['faceMain', 'gestureMain', 'postureMain', 'lightMain']) {
  assert.equal(element(name).textContent, '대기');
}
assert.equal(element('rawJson').textContent, '–');
assert.equal(element('lightFill').style.width, '0%');
assert.equal(element('frameInfo').textContent, 'frame: – / fps: –');
""")


def test_persistent_events_only_log_on_entry():
    run_browser_check(r"""
for (let i = 1; i <= 50; i++) {
  render({running: true, eye1: frame(i, i, {multiple_faces: true, ghost: true})});
}
assert.equal(element('eventLog').children.length, 2);
render({running: true, eye1: frame(51, 51)});
render({running: true, eye1: frame(52, 52, {multiple_faces: true, ghost: true})});
assert.equal(element('eventLog').children.length, 4);
""")


def test_preview_recovers_after_image_error():
    run_browser_check(r"""
render({running: true, eye1: null});
const img = element('previewImg');
assert.ok(img.src);
if (img.onerror) img.onerror();
else await img.listeners.error();
assert.equal(img.style.display, 'none');
render({running: true, eye1: null});
assert.ok(img.src);
assert.equal(img.style.display, '');
render({running: false, eye1: null});
assert.equal(img.src, undefined);
""")


def test_fps_uses_elapsed_time_between_unique_frames():
    run_browser_check(r"""
render({running: true, eye1: frame(1, 10)});
render({running: true, eye1: frame(1, 10)});
render({running: true, eye1: frame(2, 12)});
assert.match(element('frameInfo').textContent, /fps: 0\.5$/);
""")


def test_camera_choice_is_native_button_and_reports_network_failure():
    run_browser_check(r"""
fetchImpl = async () => ({ok: true, json: async () => ({
  cameras: [{index: 1, width: 640, height: 480, brightness: .5, thumbnail_b64: ''}],
  current_index: 0,
})});
await element('btnPickCam').listeners.click();
const choice = element('camList').children[0];
assert.equal(choice.tagName, 'BUTTON');
assert.equal(choice.type, 'button');
fetchImpl = async () => { throw Error('offline'); };
await choice.listeners.click();
assert.match(element('camHint').textContent, /실패|연결/);
assert.doesNotMatch(element('camHint').textContent, /시작하는 중/);
""")


def test_pending_state_response_cannot_restore_running_after_stop():
    run_browser_check(r"""
const dueTimers = timers.splice(0);
for (const timer of dueTimers) timer.callback();
assert.equal(requests.filter(([url]) => url === '/api/vision/state').length, 1);
fetchImpl = async () => ({ok: true, json: async () => ({running: false, eye1: null})});
await element('btnStop').listeners.click();
resolveInitialState({ok: true, json: async () => ({running: true, eye1: frame(1, 1)})});
await new Promise(resolve => setImmediate(resolve));
assert.notEqual(element('statusText').textContent, '실행 중');
assert.equal(element('previewImg').src, undefined);
const nextPoll = timers.find(timer => timer.delay === 500);
assert.ok(nextPoll);
await nextPoll.callback();
assert.equal(element('statusText').textContent, '정지됨 — 캡처 시작을 눌러줘');
assert.equal(element('btnStart').disabled, false);
assert.equal(element('btnStop').disabled, true);
assert.equal(element('previewImg').src, undefined);
""")


def test_failed_stop_is_reported_instead_of_logged_as_stopped():
    run_browser_check(r"""
fetchImpl = async () => ({ok: false, status: 503, json: async () => ({detail: '캡처 스레드가 아직 종료되지 않았습니다.'})});
await element('btnStop').listeners.click();
const messages = element('eventLog').children.map(item => item.children[1].textContent);
assert.equal(messages.length, 1);
assert.match(messages[0], /중지 실패: 캡처 스레드가 아직 종료되지 않았습니다/);
assert.match(element('statusText').textContent, /종료되지 않았습니다/);
""")


def test_camera_probe_failure_shows_server_reason():
    run_browser_check(r"""
fetchImpl = async () => ({ok: false, status: 503, json: async () => ({detail: '카메라 검색 후 캡처 복구 실패: MediaPipe 모델 없음'})});
await element('btnPickCam').listeners.click();
assert.match(element('camHint').textContent, /캡처 복구 실패: MediaPipe 모델 없음/);
assert.equal(element('camList').children.length, 0);
""")


def test_unobserved_posture_is_not_shown_as_normal():
    run_browser_check(r"""
const empty = frame(1, 10);
empty.posture = {type: 'unknown', head_angle: null, shoulder_alignment: null, confidence: 0};
render({running: true, eye1: empty});
assert.equal(element('postureMain').textContent, '관측 불가');
""")
