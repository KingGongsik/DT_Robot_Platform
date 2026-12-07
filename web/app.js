// DT Robot Platform 화면. 원칙: 한 화면에 다 보이게 (세로 스크롤 없음)
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';   // 압축 GLB (EXT_meshopt_compression)

const $ = s => document.querySelector(s);
const esc = t => String(t ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
async function api(url, opt) {
  const r = await fetch(url, opt);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
  return r.json();
}
const post = (url, body) => api(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
let toastT;
function toast(t) { const el = $('#toast'); el.textContent = t; el.classList.remove('hidden'); clearTimeout(toastT); toastT = setTimeout(() => el.classList.add('hidden'), 3500); }

const HIDE = ['020_Building_shell', '021_Overhead', '035_Electrical_distribution', '037_Line_supervision'];
const REASON = { twin_collision: '설비 충돌', timeout: '시간 초과 (20 s)', timeout40: '시간 초과 (40 s)', drop: '물체 떨어뜨림', penalty_limit: '패널 가까이 너무 오래', null: '성공' };
const S = {
  route: 'ws', wsList: [], exports: [], ws: null, robot: null, slot: null, slotMsg: '', busy: false,
  scen: { base: true, noise: true, servo: true }, n: 50, scenAct: { base: true, pos5: true, cam: true, light: true, mass: false }, nAct: 20, runs: [], runId: null, run: null, poll: null,
  ep: null, epData: null, filter: 'fail', hideRoof: true, importing: null,
  // 학습
  lstep: 1, taskSel: null, method: null,
  robots: null, robotCat: null, robotCatWs: null, robotTab: 'mm', robotSel: 'r100_m1013', trainMin: 10, trainRand: { servo: true, noise: true }, trains: [], trainsWs: null,
  trainId: null, train: null, tpoll: null, policySel: 'base',
};

const LITE = new URLSearchParams(location.search).has('lite');   // ?lite=1 → 가벼운 화면
if (LITE) document.querySelector('.foot').insertAdjacentHTML('afterbegin', '<b style="color:#fbbf24">가벼운 화면 (GPU 없음)</b><br>');

/* ================= 3D ================= */
const V = {
  ready: false, wsId: null, robotUrl: null, bodies: {}, bodyNames: [], onPick: null, onFrame: null, loading: '',
  init() {
    const r = this.r = new THREE.WebGLRenderer({ antialias: !LITE });   // LITE: GPU 없는 원격 화면 (소프트웨어 렌더링)
    r.setPixelRatio(LITE ? 1 : Math.min(devicePixelRatio, 2));
    const sc = this.sc = new THREE.Scene();
    sc.background = new THREE.Color(0xdfe4ec);
    this.cam = new THREE.PerspectiveCamera(45, 1, 0.05, 4000);
    this.cam.position.set(30, 40, 50);
    this.ctl = new OrbitControls(this.cam, r.domElement);
    this.ctl.enableDamping = true; this.ctl.dampingFactor = 0.12; this.ctl.screenSpacePanning = true;
    this.ctl.maxPolarAngle = Math.PI * 0.495;
    sc.add(new THREE.HemisphereLight(0xffffff, 0x8a93a8, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(30, 60, 20); sc.add(sun);
    this.twin = new THREE.Group(); sc.add(this.twin);
    this.sim = new THREE.Group(); this.sim.rotation.x = -Math.PI / 2; sc.add(this.sim);   // 시뮬(Z-up) → 화면(Y-up)
    this.slotG = new THREE.Group(); this.slotG.visible = false; this.sim.add(this.slotG);  // 로봇 좌표
    this.marker = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), new THREE.MeshBasicMaterial({ color: 0xff3b30 }));
    this.marker.visible = false; this.sim.add(this.marker);
    this.trailGeo = new THREE.BufferGeometry();
    this.trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(202 * 3), 3));
    this.trail = new THREE.Line(this.trailGeo, new THREE.LineBasicMaterial({ color: 0xf59e0b }));
    this.trail.frustumCulled = false; this.slotG.add(this.trail);
    const el = r.domElement;
    el.addEventListener('pointerdown', e => { this.down = [e.clientX, e.clientY]; });
    el.addEventListener('pointerup', e => {
      if (this.onPick && this.down && Math.hypot(e.clientX - this.down[0], e.clientY - this.down[1]) < 5 && e.button === 0) this.pick(e);
    });
    let last = performance.now();
    const loop = now => {
      requestAnimationFrame(loop);
      const dt = Math.min(0.05, (now - last) / 1000); last = now;
      if (!el.isConnected) return;
      const w = el.parentElement.clientWidth, h = el.parentElement.clientHeight;
      if (w && h && (w !== this.w || h !== this.h)) { this.w = w; this.h = h; r.setSize(w, h, false); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); }
      if (this.onFrame) this.onFrame(dt);
      this.ctl.update();
      r.render(sc, this.cam);
    };
    requestAnimationFrame(loop);
    this.ready = true;
  },
  mount(id) {
    if (!this.ready && !this.noGL) try { this.init(); } catch (e) { this.noGL = true; }
    const host = document.getElementById(id); if (!host) return;
    if (this.noGL) {   // WebGL 을 못 만듦 (원격 접속 화면 등) → 빈 칸 대신 안내
      const el = document.getElementById('vload'); el.classList.remove('hidden');
      el.innerHTML = '<div style="text-align:center;line-height:1.8">' + (LITE
        ? '이 화면에서는 3D 를 그릴 수 없어요.<br>크롬 주소창에 chrome://gpu 를 열어 WebGL 이 꺼져 있는지 확인해 주세요.'
        : '3D 를 그릴 수 없어요 (GPU 없음).<br>DT_Robot_Platform 폴더의 <b>「웹열기_원격용.sh」</b> 로 다시 열어 주세요.') + '</div>';
      return;
    }
    host.prepend(this.r.domElement); this.w = 0;
    this.setLoading(this.loading);
  },
  setLoading(t) { if (this.noGL) return; this.loading = t; const el = document.getElementById('vload'); if (el) { el.textContent = t; el.classList.toggle('hidden', !t); } },
  async loadTwin(meta) {
    if (this.noGL) return;
    if (this.wsId === meta.id) return;
    this.wsId = meta.id;
    while (this.twin.children.length) this.twin.remove(this.twin.children[0]);
    const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder); let done = 0; const zones = meta.zones;
    const files = {}, used = new Set();   // 같은 GLB 는 한 번만 받고 복제 (새 규격: 형상 64종 · 배치 221개)
    this.setLoading(`트윈 3D 불러오는 중 0 / ${zones.length}`);
    const one = async z => {
      try {
        files[z.url] ||= loader.loadAsync(encodeURI(z.url));
        const g = await files[z.url];
        // 첫 배치는 원본, 그다음부터 복제. (전에는 '썼음' 표시를 userData 에 넣었다가 바로 아래 줄이 지워서
        //  같은 형상의 배치들이 한 물체를 돌려 써 → 마지막 자리 하나만 보였다: 남·북 벽, 동·서 벽, 기둥 4개 등)
        const o = used.has(g) ? g.scene.clone() : g.scene; used.add(g);
        o.position.set(...z.position_gltf); o.rotation.set(0, (z.yaw_deg || 0) * Math.PI / 180, 0);   // 시뮬 Z 축 yaw = glTF Y 축
        o.userData = { zone: z.name, group: z.group || '', label: z.label || '' };
        this.twin.add(o);
      } catch (e) { console.warn('GLB 실패', z.name, e); }
      done++; this.setLoading(`트윈 3D 불러오는 중 ${done} / ${zones.length}`);
    };
    const q = [...zones]; await Promise.all(Array.from({ length: 6 }, async () => { while (q.length) await one(q.shift()); }));
    this.setRoof(S.hideRoof); this.setLoading('');
    const box = new THREE.Box3().setFromObject(this.twin); this.box = box;
    if (!this.focused) { const g = Object.keys(this.groups()).find(k => k !== 'site'); g && Object.keys(this.groups()).length > 1 ? this.focusGroup(g) : this.home(); }
  },
  setRoof(hide) { this.twin.children.forEach(z => { z.visible = !(hide && HIDE.some(k => z.userData.zone.includes(k))); }); },
  groups() { const g = {}; this.twin.children.forEach(o => { const k = o.userData.group; if (k) (g[k] ||= []).push(o); }); return g; },
  focusGroup(k) {
    const box = new THREE.Box3(); (this.groups()[k] || []).forEach(o => box.expandByObject(o));
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3()), d = Math.max(s.x, s.z, 4);
    this.focused = true; this.ctl.target.copy(c).setY(0);
    this.cam.position.set(c.x + d * 0.35, d * 0.75, c.z + d * 0.85);
  },
  home() {
    this.focused = false;
    if (!this.box) return;
    const c = this.box.getCenter(new THREE.Vector3()), s = this.box.getSize(new THREE.Vector3());
    this.ctl.target.copy(c).setY(0);
    this.cam.position.set(c.x + s.x * 0.15, Math.max(s.x, s.z) * 0.75, c.z + s.z * 0.95);
  },
  focusSim(p, dist = 4.5, dir = null) {            // 시뮬 좌표 점을 보기
    this.focused = true;
    const t = new THREE.Vector3(p[0], p[2], -p[1]);
    const d = dir ? new THREE.Vector3(dir[0], 0, -dir[1]).normalize() : this.cam.position.clone().sub(this.ctl.target).setY(0).normalize();
    this.ctl.target.copy(t);
    this.cam.position.copy(t).addScaledVector(d, dist * 0.8).add(new THREE.Vector3(0, dist * 0.55, 0));
  },
  topView(p, dist) {
    this.focused = true;
    const t = new THREE.Vector3(p[0], p[2], -p[1]); this.ctl.target.copy(t);
    this.cam.position.set(t.x + dist * 0.15, t.y + dist, t.z + dist * 0.35);
  },
  async loadRobot(url, names) {
    if (this.robotUrl === url) return;
    this.robotUrl = url;
    Object.values(this.bodies).forEach(o => this.slotG.remove(o));
    this.bodies = {}; this.bodyNames = names;
    const g = await new GLTFLoader().loadAsync(url);
    for (const n of names) {
      const o = g.scene.getObjectByName(n);
      if (!o) continue;
      o.removeFromParent(); o.position.set(0, 0, 0); o.quaternion.identity();
      o.traverse(m => {          // MuJoCo 에서 뽑은 GLB 는 법선·재질이 없다 → 여기서 붙인다
        if (!m.isMesh) return;
        m.geometry.computeVertexNormals();
        const panel = n === 'wall';
        m.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.05, flatShading: true,
          transparent: panel, opacity: panel ? 0.55 : 1, side: panel ? THREE.DoubleSide : THREE.FrontSide });
      });
      this.slotG.add(o); this.bodies[n] = o;
    }
  },
  setFrame(f, f2 = null, a = 0) {
    const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
    this.bodyNames.forEach((n, i) => {
      const o = this.bodies[n]; if (!o) return; const k = i * 7;
      o.position.set(f[k], f[k + 1], f[k + 2]);
      qa.set(f[k + 4], f[k + 5], f[k + 6], f[k + 3]);
      if (f2) { o.position.lerp(new THREE.Vector3(f2[k], f2[k + 1], f2[k + 2]), a); qb.set(f2[k + 4], f2[k + 5], f2[k + 6], f2[k + 3]); qa.slerp(qb, a); }
      o.quaternion.copy(qa);
    });
  },
  setSlot(slot) {
    if (!slot || !slot.base) { this.slotG.visible = false; return; }
    this.slotG.position.set(slot.base[0], slot.base[1], slot.floor_z || 0); this.slotG.rotation.set(0, 0, slot.yaw); this.slotG.visible = true;
  },
  setTrail(pts, n = pts.length) {
    const a = this.trailGeo.attributes.position.array, m = Math.min(201, pts.length);
    for (let i = 0; i < m; i++) { a[i * 3] = pts[i][0]; a[i * 3 + 1] = pts[i][1]; a[i * 3 + 2] = pts[i][2]; }
    this.trailGeo.setDrawRange(0, Math.min(n, m)); this.trailGeo.attributes.position.needsUpdate = true;
  },
  pick(e) {
    const rc = this.r.domElement.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((e.clientX - rc.left) / rc.width * 2 - 1, -(e.clientY - rc.top) / rc.height * 2 + 1), this.cam);
    const vis = o => { for (; o; o = o.parent) if (!o.visible) return false; return true; };
    const hit = ray.intersectObject(this.twin, true).find(h => h.face && vis(h.object));
    if (!hit) return;
    let mw = hit.object.matrixWorld;
    if (hit.object.isInstancedMesh && hit.instanceId != null) { const m = new THREE.Matrix4(); hit.object.getMatrixAt(hit.instanceId, m); mw = mw.clone().multiply(m); }
    const n = hit.face.normal.clone().transformDirection(mw);
    if (n.dot(ray.ray.direction) > 0) n.negate();          // 카메라 쪽 면
    const p = hit.point;
    this.onPick({ point: [p.x, -p.z, p.y], normal: [n.x, -n.z, n.y], node: hit.object.name });
  },
};
// WebGL 을 못 만들면(noGL) 나머지 3D 함수는 아무것도 안 함 → 화면의 다른 부분은 그대로 동작
for (const k of Object.keys(V)) if (typeof V[k] === "function" && !["init", "mount"].includes(k)) {
  const f = V[k]; V[k] = function (...a) { return this.noGL ? undefined : f.apply(this, a); };
}

/* ================= 화면 공통 ================= */
function go(route) {
  if (S.tele && route !== 'learn') teleStop();
  S.route = route; if (location.hash !== '#' + route) history.replaceState(null, '', '#' + route); render();
}
document.querySelectorAll('.side>button').forEach(b => b.onclick = () => {
  const r = b.dataset.go;
  if (r !== 'ws' && !S.ws) { toast('먼저 워크스페이스를 여세요'); return; }
  go(r);
});
function crumb(t) { return `<div class="crumb">워크스페이스${S.ws ? ' / ' + esc(S.ws.name) : ''} / ${t}</div>`; }
function sideUpdate() {
  document.querySelectorAll('.side>button').forEach(b => b.classList.toggle('on', b.dataset.go === S.route));
  $('#wsbox').innerHTML = S.ws ? `<b>${esc(S.ws.name)}</b>환경 ${S.ws.version} · 잠김 ${S.ws.hash.slice(0, 6)}` : '';
}
function render() {
  V.onPick = null; V.onFrame = null;
  const main = $('#main');
  main.innerHTML = ({ ws: vWs, twin: vTwin, validate: vValidate, report: vReport, learn: vLearn }[S.route] || vWs)();
  sideUpdate();
  if ($('#v3d')) { V.mount('v3d'); if (S.ws) V.loadTwin(S.ws); }
  if (V.placeG) V.placeG.visible = S.route === 'learn' && S.lstep === 4 && S.taskSel !== 'align';
  ({ ws: afterWs, twin: afterTwin, validate: afterValidate, report: afterReport, learn: afterLearn }[S.route] || (() => {}))();
}
const statusTag = s => `<span class="tag ${s === 'ok' ? 'ok' : s === 'warn' ? 'warn' : 'bad'}">${s === 'ok' ? '통과' : s === 'warn' ? '경고' : '실패'}</span>`;

/* ================= 1. 워크스페이스 ================= */
function vWs() {
  const imp = S.importing;
  return `<div class="hd">${crumb('목록')}<h1>워크스페이스</h1><div class="sub">디지털트윈 Export(.zip)를 불러와 워크스페이스로 엽니다. 불러올 때 검사하고 해시로 잠급니다.</div></div>
  <div class="page">
    <div class="col" style="width:460px;flex:none">
      <div class="card"><h3>트윈 Export 불러오기</h3>
        <label class="drop" id="drop"><div class="ico">⇪</div><b>.zip 을 여기에 끌어다 놓거나 눌러서 고르기</b>
          <div class="mini">규격: docs/02_트윈_Export_규격.md · 이전 Export(placements.json)도 읽음</div>
          <input type="file" id="zipIn" accept=".zip" hidden></label>
        ${imp ? `<div class="note info" style="margin-top:10px">⏳ ${esc(imp)} 불러오는 중…</div>` : ''}
      </div>
      <div class="card grow scroll"><h3>twin_exports 폴더 <span class="r mini">프로젝트 안 .zip (git 에 안 올라감)</span></h3>
        ${S.exports.length ? S.exports.map(x => `<div class="li"><span>📦 ${esc(x.name)}</span><span class="v">${x.size_mb} MB <button class="btn sm" ${imp ? 'disabled' : ''} data-local="${esc(x.name)}">불러오기</button></span></div>`).join('')
        : '<div class="mini">비어 있음. 디지털트윈 Export .zip 을 twin_exports/ 에 넣으세요.</div>'}
      </div>
    </div>
    <div class="col grow">
      <div class="card grow scroll"><h3>내 워크스페이스 <span class="r mini">${S.wsList.length}개</span></h3>
        ${S.wsList.length ? `<table><tr><th>이름</th><th>형식</th><th>구역 · 부품</th><th>불러온 때</th><th>잠금</th><th></th></tr>
        ${S.wsList.map(w => `<tr class="click ${S.ws && S.ws.id === w.id ? 'sel' : ''}" data-open="${w.id}"><td><b>${esc(w.name)}</b></td>
          <td>${w.format === 'dtp-sim-export' ? '<span class="tag ok">새 규격</span>' : '<span class="tag warn">이전 Export</span>'}</td>
          <td>${w.counts.zones} · ${w.counts.nodes.toLocaleString()}</td><td class="mini">${w.imported}</td><td><code>${w.hash.slice(0, 8)}</code></td>
          <td><button class="btn sm pri" data-open="${w.id}">열기 →</button></td></tr>`).join('')}</table>`
        : '<div class="note info">아직 없습니다. 왼쪽에서 .zip 을 불러오세요.</div>'}
      </div>
      ${S.ws ? `<div class="card"><h3>받을 때 검사 · ${esc(S.ws.name)} <span class="r">${S.ws.passed ? '<span class="tag ok">사용 가능</span>' : '<span class="tag bad">확인 필요</span>'}</span></h3>
        <div class="grid2" style="gap:0 18px">${S.ws.checks.map(c => `<div class="li">${statusTag(c.status)}<span>${esc(c.label)}</span><span class="v">${esc(c.detail)}</span></div>`).join('')}</div></div>` : ''}
    </div>
  </div>`;
}
async function afterWs() {
  const drop = $('#drop'), inp = $('#zipIn');
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) uploadZip(f); });
  inp.onchange = () => inp.files[0] && uploadZip(inp.files[0]);
  document.querySelectorAll('[data-local]').forEach(b => b.onclick = () => importLocal(b.dataset.local));
  document.querySelectorAll('[data-open]').forEach(b => b.onclick = e => { e.stopPropagation(); openWs(b.dataset.open); });
  if (!S.loadedLists) { S.loadedLists = true; await refreshLists(); }
}
async function refreshLists() {
  [S.wsList, S.exports] = await Promise.all([api('/api/workspaces'), api('/api/twin_exports')]);
  if (S.route === 'ws') render();
}
async function doImport(name, fn) {
  S.importing = name; render();
  try { const m = await fn(); S.ws = m; toast(`불러왔습니다: ${m.name}`); }
  catch (e) { toast('실패: ' + e.message); }
  S.importing = null; await refreshLists();
}
function uploadZip(f) { const fd = new FormData(); fd.append('file', f); doImport(f.name, () => api('/api/workspaces/upload', { method: 'POST', body: fd })); }
function importLocal(name) { doImport(name, () => post('/api/workspaces/local', { name })); }
async function openWs(id) { S.ws = await api('/api/ws/' + id); localStorage.setItem('dtp.ws', id); S.slot = null; S.runId = null; S.run = null; S.runs = []; S.trains = []; S.trainsWs = null; S.trainId = null; S.train = null; S.policySel = 'base'; go('twin'); }

/* ================= 2. 트윈 보기 ================= */
function view3d(extra = '') {
  return `<div class="view" id="v3d"><div class="vload hidden" id="vload"></div>${extra}</div>`;
}
function roofChip() {
  const gs = S.ws ? [...new Set(S.ws.zones.map(z => z.group).filter(Boolean))] : [];
  return `<button class="chip ${S.hideRoof ? 'on' : ''}" id="roofBtn">천장·지붕 숨기기</button><button class="chip" id="homeBtn">전체 보기</button>`
    + (gs.length > 1 ? gs.map(g => `<button class="chip" data-group="${esc(g)}">${esc(g === 'site' ? '사이트 전체' : g)}</button>`).join('') : '');
}
function bindRoof() {
  const rb = $('#roofBtn'); if (rb) rb.onclick = () => { S.hideRoof = !S.hideRoof; V.setRoof(S.hideRoof); rb.classList.toggle('on', S.hideRoof); };
  const hb = $('#homeBtn'); if (hb) hb.onclick = () => V.home();
  document.querySelectorAll('[data-group]').forEach(b => b.onclick = () => V.focusGroup(b.dataset.group));
}
function vTwin() {
  const w = S.ws, c = w.counts;
  return `<div class="hd">${crumb('트윈 보기')}<h1>${esc(w.name)}</h1><div class="sub">불러온 트윈을 그대로 3D 로 봅니다 · 끌어서 돌리기, 오른쪽 끌기로 옮기기, 휠로 확대</div></div>
  <div class="page">
    ${view3d(`<div class="vtools">${roofChip()}</div>`)}
    <div class="col side3">
      <div class="card"><h3>환경 정보 <span class="r"><span class="tag blue">환경 ${w.version} · 잠김</span></span></h3>
        <div class="kv"><span>형식</span><span>${w.format === 'dtp-sim-export' ? '새 규격 (dtp-sim-export)' : '이전 Export (placements.json)'}</span>
        <span>구역</span><span>${c.zones}개 · 부품 노드 ${c.nodes.toLocaleString()}개</span>
        <span>삼각형</span><span>${c.tris ? c.tris.toLocaleString() + '개' : '-'}</span><span>파일</span><span>${c.files}개 · ${esc(w.zip)}</span>
        <span>해시</span><span><code>${w.hash.slice(0, 16)}</code></span><span>불러온 때</span><span>${w.imported}</span></div></div>
      <div class="card grow scroll"><h3>받을 때 검사</h3>${w.checks.map(c => `<div class="li">${statusTag(c.status)}<span>${esc(c.label)}</span><span class="v">${esc(c.detail)}</span></div>`).join('')}</div>
      <div class="card"><h3>다음</h3><div class="row"><button class="btn" id="toLearn" style="flex:1">이 트윈에서 학습하기 →</button><button class="btn pri" id="toVal" style="flex:1">정책 검증하기 →</button></div></div>
    </div></div>`;
}
function afterTwin() { bindRoof(); if (V.focused) V.home(); $('#toVal').onclick = () => go('validate'); $('#toLearn').onclick = () => go('learn'); V.slotG.visible = false; V.marker.visible = false; }

/* ================= 3. 검증 ================= */
function polOptions() {
  const done = S.trains.filter(t => t.has_policy);
  const acts = (S.actJobsV || []).filter(j => j.has_policy && j.final);
  const packs = (S.packs || []).filter(p => p.passed);
  if (S.policySel !== 'base' && !done.some(t => 'train:' + t.id === S.policySel) && !acts.some(j => 'act:' + j.id === S.policySel) && !packs.some(p => 'pack:' + p.id === S.policySel)) S.policySel = 'base';
  return `<option value="base" ${S.policySel === 'base' ? 'selected' : ''}>Step 1 정렬 정책 (SAC) · 기본</option>` + done.map(t => {
    const b = t.progress.best;
    return `<option value="train:${t.id}" ${S.policySel === 'train:' + t.id ? 'selected' : ''}>이 트윈에서 이어서 학습 · ${t.created.slice(5, 16)} · 평가 ${Math.round(b.mean * 100)}%</option>`;
  }).join('') + (acts.length ? `<optgroup label="모방학습 (ACT) · 이 트윈에서 학습">${acts.map(j => `<option value="act:${j.id}" ${S.policySel === 'act:' + j.id ? 'selected' : ''}>${esc(j.robot_name)} ${TASK_NAME[j.task] || j.task} · 시연 ${j.n_eps}개 · ${j.hours}시간 · 학습 때 ${Math.round(100 * j.final.success / j.final.n)}%</option>`).join('')}</optgroup>` : '')
    + (packs.length ? `<optgroup label="외부 정책 (불러옴)">${packs.map(p => `<option value="pack:${p.id}" ${S.policySel === 'pack:' + p.id ? 'selected' : ''}>${esc(p.name)}${p.source && p.source.project ? ' · ' + esc(p.source.project) : ''}</option>`).join('')}</optgroup>` : '');
}
function curPack() { return (S.policySel || '').startsWith('pack:') ? (S.packs || []).find(p => 'pack:' + p.id === S.policySel) : null; }
function polImportPanel() {     // 외부 정책 꾸러미 불러오기 (검증 화면 위에 뜨는 창)
  const P = S.polImp, busy = P.busy, last = P.last;
  const row = p => `<div class="li" style="align-items:flex-start;gap:8px"><span style="min-width:0"><b>${esc(p.name)}</b> <span class="tag ${p.passed ? 'ok' : 'bad'}">${p.passed ? '통과' : '실패'}</span><br>
      <span class="mini">${esc(p.robot || '-')} · 관측 ${p.obs_dim ?? '-'} · ${esc(p.framework || '')}${p.source && p.source.project ? ' · 출처 ' + esc(p.source.project) : ''}${p.reported && p.reported.success ? ' · 학습 때 ' + esc(p.reported.success) : ''} · ${esc(p.imported)}</span></span>
      ${p.passed ? `<button class="btn sm pri" data-usepack="${p.id}" style="flex:none">이 정책으로 검증</button>` : ''}</div>`;
  return `<div class="ovl" id="ovl"><div class="card" style="width:880px;max-width:94vw;max-height:88vh;display:flex;flex-direction:column">
    <h3>외부 정책 불러오기 <span class="r"><button class="btn sm" id="ovlX">닫기</button></span></h3>
    <div class="mini" style="margin-bottom:8px">다른 곳에서 학습한 정책을 <b>정책 꾸러미(.zip = policy.json + 가중치)</b>로 가져와 이 트윈에서 검증해요. 받을 때 입출력 약속·가중치·크기를 검사합니다 · 규격 docs/04_정책_꾸러미_규격.md</div>
    <div style="display:grid;grid-template-columns:1fr 1.25fr;gap:12px;min-height:0;flex:1">
      <div style="min-width:0;overflow:auto">
        <label class="drop" style="padding:12px;margin-bottom:8px">⇪ 정책 꾸러미 .zip 고르기<input type="file" id="packIn" accept=".zip" hidden></label>
        <div class="mini" style="margin:4px 0"><b>policy_exports 폴더</b> (프로젝트 안, git 에 안 올라감)</div>
        ${(P.exports || []).length ? P.exports.map(x => `<div class="li"><span>📦 ${esc(x.name)}</span><span class="v">${x.size_kb} KB <button class="btn sm" ${busy ? 'disabled' : ''} data-packlocal="${esc(x.name)}">불러오기</button></span></div>`).join('')
          : '<div class="mini">비어 있음. scripts/make_policy_pack.py 로 만든 .zip 을 넣으세요.</div>'}
        ${busy ? `<div class="mini" style="margin-top:8px">⏳ ${esc(busy)} 불러오는 중…</div>` : ''}
        ${last ? `<div style="margin-top:10px"><div class="mini"><b>받을 때 검사 · ${esc(last.name)}</b></div>${(last.checks || []).map(c => `<div class="li"><span><span class="tag ${c.status === 'ok' ? 'ok' : c.status === 'warn' ? 'warn' : 'bad'}">${c.status === 'ok' ? '통과' : c.status === 'warn' ? '경고' : '실패'}</span> ${esc(c.label)}</span><span class="v mini">${esc(c.detail)}</span></div>`).join('')}</div>` : ''}
        ${P.error ? `<div class="mini" style="color:var(--bad);margin-top:8px">${esc(P.error)}</div>` : ''}
      </div>
      <div style="min-width:0;overflow:auto"><div class="mini" style="margin-bottom:4px"><b>불러온 정책</b> ${(S.packs || []).length}개</div>
        ${(S.packs || []).length ? S.packs.map(row).join('') : '<div class="mini">아직 없어요</div>'}</div>
    </div></div></div>`;
}
async function packImport(label, fn) {
  S.polImp.busy = label; S.polImp.error = null; render();
  try { const m = await fn(); S.polImp.last = m; S.packs = (await api('/api/policies')).packs; }
  catch (e) { S.polImp.error = e.message; }
  S.polImp.busy = null; render();
}
function bindPolImport() {
  const ob = $('#polImpBtn'); if (ob) ob.onclick = async () => { S.polImp = { busy: null }; const r = await api('/api/policies'); S.packs = r.packs; S.polImp.exports = r.exports; render(); };
  if (!S.polImp || !$('#ovl')) return;
  $('#ovlX').onclick = () => { S.polImp = null; render(); };
  $('#ovl').onclick = e => { if (e.target.id === 'ovl') { S.polImp = null; render(); } };
  document.querySelectorAll('[data-packlocal]').forEach(b => b.onclick = () => packImport(b.dataset.packlocal, () => post('/api/policies/local', { name: b.dataset.packlocal })));
  const fi = $('#packIn'); if (fi) fi.onchange = () => { const f = fi.files[0]; if (!f) return; const fd = new FormData(); fd.append('file', f); packImport(f.name, () => api('/api/policies/upload', { method: 'POST', body: fd })); };
  document.querySelectorAll('[data-usepack]').forEach(b => b.onclick = () => { S.policySel = 'pack:' + b.dataset.usepack; S.polImp = null; S.run = null; S.vtry = null; render(); });
}
const TASK_NAME = { pick_place: '픽앤플레이스', reach: '리칭', push: '밀기', screw: '나사' };
const ACT_SCEN_UI = { base: '기본 (학습 때와 같은 흔들기)', pos5: '물체 위치 ±5 cm', cam: '카메라 장착 오차 (1 cm · 2°)', light: '조명 밝기 50~150 %', mass: '물체 무게 2~3 배' };
function vValidateAct() {
  const j = (S.actJobsV || []).find(x => 'act:' + x.id === S.policySel), A = S.vact, running = S.run && S.run.status === 'running';
  const prog = S.run ? (S.run.total ? Math.round(S.run.done / S.run.total * 100) : 0) : 0;
  const on = Object.entries(S.scenAct).filter(([, v]) => v).map(([k]) => k);
  const moved = A && ['object', 'goal'].filter(k => A.setup[k] && j.setup[k] && A.setup[k].p.join() !== j.setup[k].p.join());
  const pos = v => v ? `x ${v.p[0].toFixed(2)} · y ${v.p[1].toFixed(2)}` : '-';
  const T = S.vtry, ep = T && T.ep;
  const hud = ep ? `<span class="tag ${ep.success ? 'ok' : 'bad'}">${ep.success ? '성공' : '실패'}</span> 한 번 돌려 보기 · <b id="tryT">0.0</b> / ${ep.time} s<br><span id="tryEnd">… 진행 중</span>`
    : T && T.status === 'running' ? `⏳ ${esc(T.stage || '돌리는 중')}… (5~10초)`
    : A && A.pick ? `🖱 트윈 바닥·선반 윗면을 클릭해 <b>${A.pick === 'object' ? '물체' : '놓을 곳'}</b>을 옮기세요` : '학습한 배치 · 물체(주황)와 놓을 곳(초록)을 옮겨서 다른 자리에서도 되는지 볼 수 있어요';
  const bar = `<div class="player"><button class="btn sm pri" id="tryBtn" ${T && T.status === 'running' ? 'disabled' : ''}>▶ ${ep ? '다시 ' : '한 번 '}돌려 보기</button>
    ${ep ? `<button class="btn sm" id="tryPlay">${TPL.playing ? '⏸' : '▶'}</button><input type="range" id="trySl" min="0" max="1000" value="0"><button class="chip" id="tryBack">배치 보기</button>`
      : `<span class="mini">지금 배치로 정책을 한 번 돌려서 여기서 바로 재생해요 (리포트는 안 남아요)${T && T.status === 'error' ? ` · <span style="color:var(--bad)">오류</span>` : ''}</span>`}</div>`;
  return `<div class="hd">${crumb('검증')}<h1>검증</h1><div class="sub">학습한 정책을 트윈 위에서 MuJoCo 로 여러 번 돌립니다 · 결과는 리포트와 3D 재생으로</div></div>
  <div class="page">
    ${view3d(`<div class="hud">${hud}</div><div class="vtools">${roofChip()}</div>${bar}`)}
    <div class="col side3">
      <div class="card"><div class="step done"><div class="n">1</div><div style="flex:1;min-width:0"><b>정책</b>
        <select id="polSel" style="width:100%;margin:5px 0 3px">${polOptions()}</select>
        ${j ? `<div class="mini">${esc(j.robot_name)}${j.tool ? ' + 2지 그리퍼' : ''} · 관절 + 상단·손목 카메라 → 관절 목표 · 20 Hz<span class="more"> · ${(j.step || 0).toLocaleString()}번 학습 · 학습 때 검증 ${j.final.success}/${j.final.n}</span></div>` : ''}</div></div></div>
      <div class="card"><div class="step done"><div class="n">2</div><div style="flex:1;min-width:0"><b>배치</b>
        ${A ? `<div class="kv" style="margin-top:5px"><span>로봇</span><span>${pos(A.setup.robot)} · 학습 자리</span><span>물체</span><span>${pos(A.setup.object)}${moved.includes('object') ? ' <span class="tag warn">옮김</span>' : ''}</span><span>놓을 곳</span><span>${pos(A.setup.goal)}${moved.includes('goal') ? ' <span class="tag warn">옮김</span>' : ''}</span></div>
        <div class="row" style="gap:6px;margin-top:6px;flex-wrap:wrap"><button class="chip nw ${A.pick === 'object' ? 'on' : ''}" data-vpick="object">물체 옮기기</button><button class="chip nw ${A.pick === 'goal' ? 'on' : ''}" data-vpick="goal">놓을 곳 옮기기</button>${moved.length ? '<button class="chip nw" data-vreset>학습 때로</button>' : ''}</div>
        ${moved.length ? '<div class="mini" style="margin-top:4px">학습 때와 다른 배치 → 처음 보는 자리에서도 되는지 시험</div>' : ''}` : '<div class="mini">불러오는 중…</div>'}</div></div></div>
      <div class="card"><div class="step ${running ? '' : 'cur'}"><div class="n">3</div><div style="flex:1"><b>시나리오 · 횟수</b>
        <div style="margin:6px 0">${Object.entries(ACT_SCEN_UI).map(([k, t]) => `<label class="li" style="cursor:pointer"><input type="checkbox" data-scena="${k}" ${S.scenAct[k] ? 'checked' : ''}> <span>${esc(t)}</span></label>`).join('')}</div>
        <div class="row"><span class="mini">시나리오마다</span>${[10, 20, 50].map(x => `<button class="chip ${S.nAct === x ? 'on' : ''}" data-na="${x}">${x}회</button>`).join('')}</div></div></div></div>
      <div class="card"><div class="step ${running ? 'cur' : ''}"><div class="n">4</div><div style="flex:1"><b>실행</b>
        ${running ? `<div class="mini" style="margin:4px 0">${esc(S.run.stage || '')} · ${S.run.done || 0} / ${S.run.total || '?'}회</div><div class="bar"><i style="width:${prog}%"></i></div>`
        : `<div class="mini" style="margin:4px 0">${on.length * S.nAct}회 · 약 ${Math.max(1, Math.round(on.length * S.nAct * 3.5 / 60))}분 ${S.run && S.run.status === 'error' ? `<br><span style="color:var(--bad)">오류: ${esc(S.run.error)}</span>` : ''}</div>`}
        <button class="btn pri" id="runBtn" style="width:100%;margin-top:6px" ${A && on.length && !running ? '' : 'disabled'}>검증 시작</button></div></div></div>
    </div></div>`;
}
const TPL = { t: 0, playing: true };
function tryPlayer() {           // 한 번 돌려 보기 재생 (10 Hz 자세를 부드럽게 이어 붙임)
  const ep = S.vtry.ep, F = ep.frames, dt = 0.1, T = (F.length - 1) * dt;
  V.onFrame = d => {
    if (TPL.playing) { TPL.t += d; if (TPL.t > T + 1.5) TPL.t = 0; }
    const t = Math.min(TPL.t, T), x = t / dt, i = Math.min(F.length - 1, Math.floor(x));
    V.setFrame(F[i], F[Math.min(F.length - 1, i + 1)], x - i); V.setTrail(ep.tip, i + 1);
    const sl = $('#trySl'); if (sl && document.activeElement !== sl) sl.value = T ? Math.round(t / T * 1000) : 0;
    const a = $('#tryT'); if (a) a.textContent = t.toFixed(1);
    const e = $('#tryEnd'); if (e) e.textContent = TPL.t >= T ? (ep.success ? `✅ 놓을 곳에 들어갔어요 · 오차 ${ep.lateral_mm} mm` : `❌ ${REASON[ep.reason] || ep.reason}`) : '… 진행 중';
  };
}
async function afterValidateAct() {
  const j = (S.actJobsV || []).find(x => 'act:' + x.id === S.policySel);
  if (!j) return;
  if (!S.vact || S.vact.job !== j.id) { S.vact = { job: j.id, setup: JSON.parse(JSON.stringify(j.setup)), pick: null }; S.vactFocus = null; S.vtry = null; render(); return; }
  const A = S.vact, T = S.vtry;
  if (V.marker) V.marker.visible = false;
  { const q = new URLSearchParams(location.search).get('vtry'); if (q && !S._vtQ) { S._vtQ = 1; const st = await api(`/api/ws/${S.ws.id}/act_try/${q}`); S.vtry = { id: q, glb: `/api/ws/${S.ws.id}/act_try/${q}/robot.glb`, ...st }; TPL.t = 6; render(); return; } }   // 시험용: ?vtry=<id>
  const tb = $('#tryBtn'); if (tb) tb.onclick = async () => {
    try {
      const r = await post(`/api/ws/${S.ws.id}/act_try`, { policy: S.policySel, setup: A.setup });
      S.vtry = { id: r.try, glb: r.glb, status: 'running', stage: '정책 불러오는 중' }; A.pick = null; render();
      const poll = async () => {
        if (!S.vtry || S.vtry.id !== r.try) return;
        const st = await api(`/api/ws/${S.ws.id}/act_try/${r.try}`);
        Object.assign(S.vtry, st);
        if (st.status === 'running') { setTimeout(poll, 700); if (S.route === 'validate') { const h = document.querySelector('#v3d .hud'); if (h) h.textContent = `⏳ ${st.stage}… (5~10초)`; } return; }
        if (st.status === 'error') { toast('돌려 보기 실패'); console.log(st.error); }
        TPL.t = 0; TPL.playing = true; render();
      };
      setTimeout(poll, 700);
    } catch (e) { toast(e.message); }
  };
  if (T && T.ep) {                 // 재생 중: 놓은 것 대신 실제 로봇 몸
    if (V.placeG) V.placeG.visible = false;
    if (T.loaded !== T.id) { V.setSlot(T.slot); await V.loadRobot(T.glb, T.bodies); T.loaded = T.id; }
    V.setSlot(T.slot); tryPlayer();
    $('#tryPlay').onclick = () => { TPL.playing = !TPL.playing; $('#tryPlay').textContent = TPL.playing ? '⏸' : '▶'; };
    $('#tryBack').onclick = () => { S.vtry = null; V.setSlot(null); V.setTrail([], 0); render(); };
    const sl = $('#trySl'); sl.oninput = () => { TPL.t = sl.value / 1000 * (T.ep.frames.length - 1) * 0.1; TPL.playing = false; $('#tryPlay').textContent = '▶'; };
  } else {
    V.setSlot(null); V.setTrail([], 0);
    await drawPlace(A.setup, j.robot_id, `/api/robots/${j.robot_id}/preview.glb${j.tool ? '?tool=' + j.tool : ''}`, null);
  }
  if (S.route !== 'validate') return;
  if (S.vactFocus !== j.id) {
    S.vactFocus = j.id; const q = [A.setup.robot, A.setup.object, A.setup.goal].filter(Boolean).map(v => v.p);
    const c = [0, 1, 2].map(i => q.reduce((a, v) => a + v[i], 0) / q.length); c[2] += 0.5;
    setTimeout(() => V.topView(c, Math.max(2.6, Math.max(...q.map(v => Math.hypot(v[0] - c[0], v[1] - c[1]))) * 2.6)), 50);
  }
  document.querySelectorAll('[data-vpick]').forEach(b => b.onclick = () => { A.pick = A.pick === b.dataset.vpick ? null : b.dataset.vpick; if (A.pick && S.vtry) { S.vtry = null; V.setSlot(null); V.setTrail([], 0); } render(); });
  document.querySelectorAll('[data-vreset]').forEach(b => b.onclick = () => { A.setup = JSON.parse(JSON.stringify(j.setup)); A.pick = null; S.vtry = null; render(); });
  document.querySelectorAll('[data-scena]').forEach(c => c.onchange = () => { S.scenAct[c.dataset.scena] = c.checked; render(); });
  document.querySelectorAll('[data-na]').forEach(c => c.onclick = () => { S.nAct = +c.dataset.na; render(); });
  V.onPick = async hit => {
    if (!A.pick) return;
    try {
      const r = await post(`/api/ws/${S.ws.id}/spot`, { ...hit, k: A.pick });
      if (!r.ok) { toast(r.reason); return; }
      A.setup[A.pick] = r; A.pick = null; S.vtry = null; render();
    } catch (e) { toast(e.message); }
  };
}
function vValidate() {
  if ((S.policySel || '').startsWith('act:')) return vValidateAct();
  const s = S.slot, pol = S.robot && S.robot.policy, running = S.run && S.run.status === 'running';
  const n1 = true, n2 = s && s.ok && s.free, scenOn = Object.entries(S.scen).filter(([, v]) => v).map(([k]) => k);
  const slotInfo = slotKv(s);
  const prog = S.run ? (S.run.total ? Math.round(S.run.done / S.run.total * 100) : 0) : 0;
  return `<div class="hd">${crumb('검증')}<h1>검증</h1><div class="sub">정책을 트윈 위에 세워 MuJoCo 로 여러 번 돌립니다 · 결과는 리포트와 3D 재생으로</div></div>
  <div class="page">
    ${view3d(`<div class="hud" id="vhud">${!s || !s.ok ? '🖱 설비 옆면을 클릭해 로봇을 세울 곳을 고르세요' : s.free ? '✓ 여기에 세웠습니다 · 다른 곳을 클릭하면 옮깁니다' : '✕ 로봇 자리가 막혔어요 · 다른 면을 클릭하세요'}</div><div class="vtools">${roofChip()}</div>`)}
    <div class="col side3">
      <div class="card"><div class="step done"><div class="n">1</div><div style="flex:1;min-width:0"><b>정책</b> <button class="chip" id="polImpBtn" style="float:right">＋ 외부 정책 불러오기</button>
        ${pol ? `<select id="polSel" style="width:100%;margin:5px 0 3px">${polOptions()}</select>${(pk => pk
          ? `<div class="mini">${esc(pk.robot)} · 관측 ${pk.obs_dim} · ${pk.hz} Hz<span class="more"> · 출처 ${esc((pk.source && pk.source.project) || '외부')}${pk.reported && pk.reported.success ? ' · 학습 때 ' + esc(pk.reported.success) : ''} · ${pk.sha}</span></div>`
          : `<div class="mini">${esc(pol.robot)}<span class="more"> · 관측 ${esc(pol.obs)} · 행동 ${esc(pol.action)} · ${pol.hz} Hz</span></div>`)(curPack())}` : '<div class="mini">불러오는 중…</div>'}
</div></div></div>
      <div class="card"><div class="step ${n2 ? 'done' : 'cur'}"><div class="n">2</div><div style="flex:1;min-width:0"><b>로봇 자리 · 작업 지점</b>
        <div style="margin-top:5px">${slotInfo}</div></div></div></div>
      <div class="card"><div class="step ${n2 ? 'cur' : ''}"><div class="n">3</div><div style="flex:1"><b>시나리오 · 횟수</b>
        <div style="margin:6px 0">${Object.entries((S.robot && S.robot.scenarios) || {}).map(([k, t]) => `<label class="li" style="cursor:pointer"><input type="checkbox" data-scen="${k}" ${S.scen[k] ? 'checked' : ''}> <span>${esc(t)}</span></label>`).join('')}</div>
        <div class="row"><span class="mini">시나리오마다</span>${[20, 50, 100].map(x => `<button class="chip ${S.n === x ? 'on' : ''}" data-n="${x}">${x}회</button>`).join('')}</div></div></div></div>
      <div class="card"><div class="step ${running ? 'cur' : ''}"><div class="n">4</div><div style="flex:1"><b>실행</b>
        ${running ? `<div class="mini" style="margin:4px 0">${esc(S.run.stage || '')} · ${S.run.done || 0} / ${S.run.total || '?'}회</div><div class="bar"><i style="width:${prog}%"></i></div>`
        : `<div class="mini" style="margin:4px 0">${scenOn.length * S.n}회 · 이 PC 의 MuJoCo ${S.run && S.run.status === 'error' ? `<br><span style="color:var(--bad)">오류: ${esc(S.run.error)}</span>` : ''}</div>`}
        <button class="btn pri" id="runBtn" style="width:100%;margin-top:6px" ${n2 && scenOn.length && !running ? '' : 'disabled'}>검증 시작</button></div></div></div>
    </div></div>${S.polImp ? polImportPanel() : ''}`;
}
async function afterValidate() {
  bindRoof();
  if (S.actJobsVWs !== S.ws.id) { S.actJobsVWs = S.ws.id; S.actJobsV = (await api(`/api/ws/${S.ws.id}/act`)).jobs; render(); return; }
  if (!S.packs) { S.packs = (await api('/api/policies')).packs; render(); return; }
  { const q = new URLSearchParams(location.search).get('pol'); if (q && !S._polQ) { S._polQ = 1; S.policySel = q; render(); return; } }   // 시험용: ?pol=act:<job>
  bindPolImport();
  { const q = new URLSearchParams(location.search).get('polimp'); if (q && !S._piQ && $('#polImpBtn')) { S._piQ = 1; $('#polImpBtn').click(); return; } }   // 시험용: ?polimp=1
  { const ps = $('#polSel'); if (ps) ps.onchange = () => { S.policySel = ps.value; S.run = null; S.vtry = null; render(); }; }
  { const rb = $('#runBtn'); if (rb) rb.onclick = startRun; }
  if ((S.policySel || '').startsWith('act:')) return afterValidateAct();
  if (V.placeG) V.placeG.visible = false;
  document.querySelectorAll('[data-scen]').forEach(c => c.onchange = () => { S.scen[c.dataset.scen] = c.checked; render(); });
  document.querySelectorAll('[data-n]').forEach(c => c.onclick = () => { S.n = +c.dataset.n; render(); });
  if (!S.robot) { S.robot = await api('/api/robot'); render(); return; }
  await showRobot();
  bindSlotPick();
  if (S.trainsWs !== S.ws.id) { await loadTrains(); render(); }
}
async function showRobot() {
  if (!S.robot) S.robot = await api('/api/robot');
  await V.loadRobot(S.robot.glb, S.robot.bodies);
  V.setFrame(S.robot.frame); V.setTrail([], 0);
  V.setSlot(S.slot && S.slot.ok ? S.slot : null);
}
function bindSlotPick() {      // 트윈 설비 면 클릭 → 로봇 자리 (검증·학습 같이 씀)
  V.onPick = async hit => {
    V.marker.position.set(...hit.point); V.marker.visible = true;
    try {
      S.slot = await post(`/api/ws/${S.ws.id}/slot`, hit);
      if (S.slot.ok) { V.setSlot(S.slot); { const [nx, ny] = hit.normal; V.focusSim(S.slot.panel_center, 4.2, [nx - 0.6 * ny, ny + 0.6 * nx]); } }
    } catch (e) { toast(e.message); }
    render();
  };
}
async function loadTrains() { S.trainsWs = S.ws.id; S.trains = await api(`/api/ws/${S.ws.id}/train`); }
function slotKv(s) {
  return !s ? `<div class="note info">트윈에서 <b>설비의 세로 면</b>(옆면·벽)을 클릭하세요. 그 면에 시험 패널을 붙이고, 0.766 m 앞에 로봇을 세웁니다.</div>`
    : !s.ok ? `<div class="note warn">${esc(s.reason)}</div>`
    : `<div class="kv"><span>클릭한 곳</span><span>${esc((s.node || '').replace(/^CF_1F_/, '').slice(0, 38)) || '-'}</span>
        <span>로봇 위치</span><span>x ${s.base[0].toFixed(2)} · y ${s.base[1].toFixed(2)} m · 방향 ${s.yaw_deg}°</span>
        <span class="more">주변 충돌체</span><span class="more">부품 ${s.n_parts}개 → 볼록 조각 ${s.n_hulls}개</span></div>
      <div style="margin-top:6px">${s.free ? '<span class="tag ok">✓ 로봇 자리 비어 있음</span>' : `<span class="tag bad">✕ 로봇 자리에 설비 ${s.n_blocking}개</span> <span class="mini">${esc(s.blocking.slice(0, 2).map(b => b.replace(/^CF_1F_/, '')).join(', '))}</span>`}</div>`;
}
async function startRun() {
  const act = (S.policySel || '').startsWith('act:'), n = act ? S.nAct : S.n;
  const scen = Object.entries(act ? S.scenAct : S.scen).filter(([, v]) => v).map(([k]) => k);
  try {
    const r = await post(`/api/ws/${S.ws.id}/runs`, act ? { slot: {}, n, scenarios: scen, policy: S.policySel, setup: S.vact.setup } : { slot: S.slot, n, scenarios: scen, policy: S.policySel });
    S.runId = r.run; S.run = { status: 'running', stage: '준비', done: 0, total: n * scen.length }; render();
    clearInterval(S.poll);
    S.poll = setInterval(async () => {
      const st = await api(`/api/runs/${S.ws.id}/${S.runId}`);
      S.run = st;
      if (st.status !== 'running') { clearInterval(S.poll); S.poll = null; if (st.status === 'done') { toast('검증 끝 → 리포트'); S.ep = null; S.epData = null; S.runs = []; S.filter = 'fail'; go('report'); return; } }
      if (S.route === 'validate') render();
    }, 400);
  } catch (e) { toast(e.message); }
}

/* ================= 4. 리포트 ================= */
const SHORT = { base: '기본', noise: '목표 잡음 σ3mm', servo: '서보 감쇠 2000', pos5: '물체 ±5 cm', cam: '카메라 오차', light: '조명', mass: '무게 2~3배' };
function rateRow(sc, compact) {
  const r = sc.rate, cls = r >= 0.9 ? 'ok' : r >= 0.7 ? 'mid' : 'low', fr = compact ? [] : Object.entries(sc.fail_reasons);
  return `<tr><td title="${esc(sc.label)}">${esc(SHORT[sc.key] || sc.label)}</td><td><div class="row" style="gap:6px"><div class="bar rbar" style="width:54px"><i class="${cls}" style="width:${r * 100}%"></i></div><b>${Math.round(r * 100)}%</b></div></td>
    <td>${sc.time_mean ?? '-'} s</td><td>${sc.lateral_mean_mm ?? '-'} mm</td></tr>${fr.length ? `<tr class="fr"><td colspan="4">실패 ${sc.n - sc.success}회: ${fr.map(([k, v]) => `${REASON[k] || k} ${v}`).join(', ')}</td></tr>` : ''}`;
}
function hintAct(sum) {
  const b = sum.base, pct = x => Math.round(x.rate * 100) + '%', out = [];
  if (b && b.fail_reasons.twin_collision) out.push(['bad', '설비 충돌', `기본에서도 팔이 트윈 설비에 ${b.fail_reasons.twin_collision}번 닿았어요. 설비에서 먼 쪽으로 움직이는 시연을 더 녹화하세요.`]);
  const drop = (k, t, fix) => { const x = sum[k]; if (x && b && b.rate - x.rate >= 0.15) out.push(['warn', `${t}에 약함`, `기본 ${pct(b)} → ${pct(x)}. ${fix}`]); };
  drop('pos5', '물체 위치 변화', '물체를 여러 자리(±5 cm 이상)에 놓고 시연을 녹화하면 나아져요.');
  drop('cam', '카메라 장착 오차', '실물 카메라를 학습 때와 똑같이 달기 어려워요. 학습 때 카메라 위치를 조금씩 흔들어 녹화·학습하세요.');
  drop('light', '조명 변화', '현장 조명이 다르면 떨어질 수 있어요. 영상 밝기를 흔들어 학습하세요.');
  drop('mass', '무거운 물체', '더 무거운 물체로 시연을 녹화하세요.');
  if (b && b.rate < 0.7) out.push(['warn', '기본 성공률이 낮음', `학습 때와 같은 조건에서도 ${pct(b)}. 학습을 더 오래 하거나 시연을 늘리세요.`]);
  return out.length ? out.slice(0, 2).map(([c, t, d]) => `<div class="note ${c}" style="margin-bottom:6px"><b>${t}</b> — ${d}</div>`).join('') : '<div class="note ok">시나리오 사이 큰 차이 없음.</div>';
}
function hint(sum) {
  if (S.run && S.run.kind === 'act') return hintAct(sum);
  const b = sum.base, s = sum.servo, n = sum.noise;
  if (s && b && b.rate - s.rate >= 0.15) return `<div class="note warn"><b>의심 원인: 서보(관절 감쇠) 차이</b> — 기본 ${Math.round(b.rate * 100)}% → ${Math.round(s.rate * 100)}%, 주로 시간 초과. 실기 감쇠를 학습 때와 맞추거나 감쇠를 흔들어 다시 학습 (근거 4-4)<div style="margin-top:6px"><button class="btn sm" id="hintLearn">이 자리에서 감쇠 흔들어 학습하기 →</button></div></div>`;
  if (b && b.fail_reasons.twin_collision) return `<div class="note bad"><b>설비 충돌</b> — 이 자리에서는 팔이 트윈 설비에 닿습니다. 로봇 자리·패널 위치를 옮기세요.</div>`;
  if (n && b && b.rate - n.rate >= 0.08) return `<div class="note warn"><b>목표 추정에 민감</b> — 잡음 σ 3 mm 에서 ${Math.round(n.rate * 100)}%. 카메라 추정 정밀도를 높이거나 잡음을 넣어 학습하세요.</div>`;
  return `<div class="note ok">시나리오 사이 큰 차이 없음.</div>`;
}
function vReport() {
  const run = S.run && S.run.report ? S.run : null;
  const sel = `<select id="runSel">${S.runs.map(r => `<option value="${r.id}" ${r.id === S.runId ? 'selected' : ''}>${r.created} · ${r.n}회 × ${r.scenarios.length} ${r.status === 'done' ? '' : '(' + r.status + ')'}</option>`).join('')}</select>`;
  if (!run) return `<div class="hd">${crumb('리포트')}<h1>리포트</h1></div><div class="page"><div class="card grow">${S.runs.length ? `<div class="row">기록 ${sel}</div>` : '<div class="note info">아직 검증 기록이 없습니다. 검증에서 실행하세요.</div>'}</div></div>`;
  const rep = run.report, sum = rep.summary;
  let eps = rep.episodes;
  if (S.filter === 'fail') eps = eps.filter(e => !e.success);
  else if (S.filter !== 'all') eps = eps.filter(e => e.scenario === S.filter);
  const tot = rep.episodes.length, ok = rep.episodes.filter(e => e.success).length;
  return `<div class="hd">${crumb('리포트')}<div class="row"><h1>검증 리포트</h1><span class="mini" style="margin-left:auto">기록</span>${sel}</div>
    <div class="sub">${esc(run.policy.name)} · ${esc(run.policy.robot)} · ${esc(run.env.name)} 환경 ${run.env.version} · ${esc(run.engine)} · 전체 ${ok}/${tot} 성공 · 계산 ${rep.seconds} s</div></div>
  <div class="page">
    ${view3d(`<div class="hud" id="rhud">회차를 고르면 트윈 위에서 다시 재생합니다</div><div class="vtools">${roofChip()}</div>
      <div class="player"><button class="btn sm" id="playBtn">⏸</button><input type="range" id="tSlider" min="0" max="1000" value="0"><span class="mini" id="tLbl" style="width:62px">0.0 s</span>
      ${[0.5, 1, 2].map(x => `<button class="chip ${PL.speed === x ? 'on' : ''}" data-speed="${x}">${x}×</button>`).join('')}<button class="chip" id="focusBtn">로봇 보기</button></div>`)}
    <div class="col side3">
      <div class="card"><h3>시나리오별 성공률</h3><table class="rt"><tr><th>시나리오</th><th>성공</th><th>평균</th><th>${rep.err_label || '옆 오차'}</th></tr>${Object.entries(sum).map(([key, v]) => rateRow({ ...v, key }, Object.keys(sum).length > 3)).join('')}</table></div>
      ${hint(sum)}
      <div class="card grow" style="display:flex;flex-direction:column;min-height:120px"><h3>회차 <span class="r">${[['fail', '실패만'], ['all', '전체'], ...Object.keys(sum).map(k => [k, { base: '기본', noise: '잡음', servo: '서보', pos5: '위치', cam: '카메라', light: '조명', mass: '무게' }[k] || k])].map(([k, t]) => `<button class="chip ${S.filter === k ? 'on' : ''}" data-filter="${k}">${t}</button>`).join(' ')}</span></h3>
        <div class="scroll grow"><table><tr><th>회차</th><th>결과</th><th>시간</th><th>${rep.err_label || '옆 오차'}</th></tr>
        ${eps.slice(0, 300).map(e => `<tr class="click ${S.ep === e.id ? 'sel' : ''}" data-ep="${e.id}"><td>${e.id}</td><td>${e.success ? '<span class="tag ok">성공</span>' : `<span class="tag bad">${REASON[e.reason] || e.reason}</span>`}</td><td>${e.time} s</td><td>${e.lateral_mm ?? '-'} mm</td></tr>`).join('') || '<tr><td colspan="4" class="mini">없음</td></tr>'}</table></div></div>
      <div class="card"><h3>재현 정보</h3><div class="kv"><span>환경</span><span>${run.env.version} · <code>${run.env.hash.slice(0, 12)}</code></span>
        <span>정책</span><span><code>${run.policy.sha256}</code> (${esc(run.policy.file.split('/').pop())})</span>
        <span>로봇 자리</span><span>x ${run.slot.base[0].toFixed(2)} · y ${run.slot.base[1].toFixed(2)} · ${run.slot.yaw_deg ?? ''}°</span><span class="more">시드</span><span class="more">${esc(run.seeds)}</span></div></div>
    </div></div>`;
}
const PL = { t: 0, playing: true, speed: 1 };
async function afterReport() {
  bindRoof();
  if (!S.runs.length || S.runsWs !== S.ws.id) { S.runsWs = S.ws.id; S.runs = await api(`/api/ws/${S.ws.id}/runs`); if (!S.runId && S.runs.length) S.runId = (S.runs.find(r => r.status === 'done') || S.runs[0]).id; if (S.runs.length) { render(); return; } }
  const rs = $('#runSel'); if (rs) rs.onchange = async () => { S.runId = rs.value; S.run = null; S.ep = null; render(); };
  if (S.runId && (!S.run || S.run.id !== S.runId || !S.run.report)) { S.run = await api(`/api/runs/${S.ws.id}/${S.runId}`); render(); return; }
  if (!S.run || !S.run.report) return;
  document.querySelectorAll('[data-filter]').forEach(b => b.onclick = () => { S.filter = b.dataset.filter; render(); });
  document.querySelectorAll('[data-ep]').forEach(r => r.onclick = () => loadEp(r.dataset.ep));
  document.querySelectorAll('[data-speed]').forEach(b => b.onclick = () => { PL.speed = +b.dataset.speed; document.querySelectorAll('[data-speed]').forEach(x => x.classList.toggle('on', x === b)); });
  $('#playBtn').onclick = () => { PL.playing = !PL.playing; $('#playBtn').textContent = PL.playing ? '⏸' : '▶'; };
  $('#focusBtn').onclick = () => focusRun();
  const hl = $('#hintLearn'); if (hl) hl.onclick = () => { S.slot = S.run.slot; S.trainRand = { servo: true, noise: true }; S.trainId = null; S.train = null; go('learn'); };
  const sl = $('#tSlider'); sl.oninput = () => { if (S.epData) { PL.t = sl.value / 1000 * (S.epData.frames.length - 1) * 0.1; PL.playing = false; $('#playBtn').textContent = '▶'; } };
  const run = S.run;
  await V.loadRobot(`/api/runs/${S.ws.id}/${run.id}/robot.glb`, run.report.bodies);
  V.setSlot(run.slot); V.marker.visible = false;
  if (!S.ep) {
    const eps = run.report.episodes, f = eps.find(e => !e.success) || eps[0];
    if (f) { focusRun(); return loadEp(f.id); }
  } else if (S.epData) startPlayer();
}
function focusRun() { const s = S.run.slot; const c = s.panel_center || [s.base[0] + Math.cos(s.yaw) * 0.766, s.base[1] + Math.sin(s.yaw) * 0.766, 0.6]; V.focusSim(c, 4.2, [-Math.cos(s.yaw) + Math.sin(s.yaw) * 0.6, -Math.sin(s.yaw) - Math.cos(s.yaw) * 0.6]); }
async function loadEp(id) {
  S.ep = id; S.epData = await api(`/api/runs/${S.ws.id}/${S.runId}/ep/${id}`); PL.t = 0; PL.playing = true;
  render();
}
function startPlayer() {
  const ep = S.epData, F = ep.frames, dt = 0.1, T = (F.length - 1) * dt;
  V.setTrail(ep.tip, 1);
  V.onFrame = d => {
    if (PL.playing) { PL.t += d * PL.speed; if (PL.t > T + 1.2) PL.t = 0; }
    const t = Math.min(PL.t, T), x = t / dt, i = Math.min(F.length - 1, Math.floor(x)), a = x - i;
    V.setFrame(F[i], F[Math.min(F.length - 1, i + 1)], a); V.setTrail(ep.tip, i + 1);
    const sl = $('#tSlider'); if (sl && document.activeElement !== sl) sl.value = T ? Math.round(t / T * 1000) : 0;
    const lb = $('#tLbl'); if (lb) lb.textContent = `${t.toFixed(1)} s`;
    const end = PL.t >= T, hud = $('#rhud');
    if (hud) hud.innerHTML = `<b>회차 ${ep.id}</b> · ${esc(S.run.report.summary[ep.scenario].label)}<br>시간 ${t.toFixed(1)} / ${ep.time} s<br>` +
      (end ? (ep.success ? `✅ 성공 · ${S.run.report.err_label || '옆 오차'} ${ep.lateral_mm} mm` : `❌ ${REASON[ep.reason] || ep.reason}${ep.hit ? ' · ' + esc(ep.hit.replace(/^CF_1F_/, '').slice(0, 34)) : ''}`) : '… 진행 중');
  };
}

/* ================= 학습 ================= */
function robotIcon(t){
  const c='#4b5876', a='#2f6fed';
  const arm=(x,y,s=1)=>`<rect x="${x-9*s}" y="${y-5*s}" width="${18*s}" height="${5*s}" rx="1.5" fill="${c}"/>
    <path d="M${x} ${y-5*s} L${x} ${y-22*s} L${x+20*s} ${y-34*s} L${x+34*s} ${y-24*s}" stroke="${c}" stroke-width="${5*s}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="${x}" cy="${y-22*s}" r="${3.5*s}" fill="${a}"/><circle cx="${x+20*s}" cy="${y-34*s}" r="${3.5*s}" fill="${a}"/>
    <path d="M${x+34*s} ${y-24*s} l${4*s} ${6*s} M${x+34*s} ${y-24*s} l${-2*s} ${7*s}" stroke="${c}" stroke-width="${2*s}"/>`;
  const base=(x,y,w,h,lidar=true)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" fill="${c}"/>
    <circle cx="${x+9}" cy="${y+h}" r="5" fill="#222"/><circle cx="${x+w-9}" cy="${y+h}" r="5" fill="#222"/>
    ${lidar?`<rect x="${x+w/2-4}" y="${y-5}" width="8" height="5" rx="1" fill="${a}"/>`:''}`;
  let g='';
  if(t==='arm') g=arm(40,52);
  if(t==='base') g=base(18,26,64,18);
  if(t==='small') g=`<rect x="34" y="20" width="32" height="24" rx="10" fill="${c}"/><circle cx="38" cy="45" r="5" fill="#222"/><circle cx="62" cy="45" r="5" fill="#222"/><rect x="45" y="14" width="10" height="6" rx="2" fill="${a}"/>`;
  if(t==='mm') g=base(14,34,60,14,false)+arm(36,34,.72);
  if(t==='up') g=`<rect x="30" y="6" width="40" height="42" rx="8" fill="none" stroke="#9aa3b5" stroke-width="2" stroke-dasharray="5 4"/><path d="M50 17v20M40 27h20" stroke="${a}" stroke-width="3" stroke-linecap="round"/>`;
  if(t==='twin') g=`<path d="M32 18 L50 9 L68 18 L68 40 L50 49 L32 40 Z M32 18 L50 27 L68 18 M50 27 L50 49" fill="none" stroke="${c}" stroke-width="2.5" stroke-linejoin="round"/>`;
  return `<svg viewBox="0 0 100 56">${g}</svg>`;
}
const ICON_OF = { arm: 'arm', mobile: 'base', mm: 'mm', twin: 'twin' };
function allRobots() { const c = S.robotCat; return c ? [...c.robots, ...c.twin] : []; }
function robotPick() {
  const c = S.robotCat;
  if (!c) return `<div class="card"><h3>① 로봇 고르기</h3><div class="mini">불러오는 중…</div></div>`;
  const tabs = [...Object.entries(c.kinds), ['twin', '이 트윈(.zip)의 로봇']];
  const list = (S.robotTab === 'twin' ? c.twin : c.robots.filter(r => r.kind === S.robotTab));
  const sel = allRobots().find(r => r.id === S.robotSel);
  const status = r => !r.available ? ['', '모델 없음'] : r.trainable ? ['ok', '학습 가능'] : r.kind === 'twin' ? ['warn', '형상만'] : ['blue', '모델 있음'];
  const cards = list.map(r => { const [cls, t] = status(r);
    return `<button class="rb ${r.id === S.robotSel ? 'on' : ''}" data-rb="${esc(r.id)}" ${r.available ? '' : 'disabled'}><span class="tag ${cls}">${t}</span>${robotIcon(ICON_OF[r.kind] === 'base' && r.id.startsWith('tb3') ? 'small' : ICON_OF[r.kind])}<b>${esc(r.name)}</b><span>${esc(r.desc)}</span></button>`; }).join('')
    || `<div class="mini" style="padding:18px 6px">${S.robotTab === 'twin' ? '이 트윈(.zip)에는 로봇으로 표시된 형상이 없어요' : '없음'}</div>`;
  const detail = !sel ? '로봇을 고르세요'
    : sel.kind === 'twin' ? `<b>${esc(sel.name)}</b> · 트윈 형상 (관절 없음)${sel.size ? ` · ${sel.size.map(v => v.toFixed(2)).join(' × ')} m` : ''}${sel.maps_to ? ` → ${esc(sel.maps_to)} 모델로 바꿔 씀` : ' · 맞는 로봇 모델이 없어 학습에는 못 씀'}`
    : `<b>${esc(sel.name)}</b> · ${esc(c.kinds[sel.kind])} · ${sel.dof}자유도 · ${esc(sel.format)}${sel.source ? ` · <code>${esc(sel.source)}</code>` : ''}${sel.trainable ? ` · 학습된 정책: ${esc(sel.policy)}` : ''}`;
  return `<div class="card"><h3>① 로봇 고르기 <span class="rtabs">${tabs.map(([k, t]) => `<button class="${S.robotTab === k ? 'on' : ''}" data-rtab="${k}">${esc(t)} <small>${(k === 'twin' ? c.twin : c.robots.filter(r => r.kind === k)).length}</small></button>`).join('')}</span></h3>
    <div class="strip" id="rstrip">${cards}</div><div class="mini rdetail">${detail}</div></div>`;
}

const SC_COL = { base: '#16a34a', noise: '#2f6fed', servo: '#dc2626' };
function trainChart(t) {
  const W = 760, H = 150, L = 34, B = 128, T = 8, p = t && t.progress, tmax = ((t && t.minutes) || S.trainMin) * 60;
  const X = v => L + (W - L - 6) * Math.min(1, v / tmax), Y = r => B - (B - T) * r;
  let g = [0, 0.5, 1].map(r => `<line x1="${L}" x2="${W - 6}" y1="${Y(r)}" y2="${Y(r)}" stroke="#eef0f4"/><text x="${L - 4}" y="${Y(r) + 4}" font-size="10" text-anchor="end" fill="#6b7280">${r * 100}%</text>`).join('');
  g += `<text x="${W - 6}" y="${H - 6}" font-size="10" text-anchor="end" fill="#6b7280">학습 시간 →  ${Math.round(tmax / 60)}분</text>`;
  if (!p) return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%">${g}<text x="${(W + L) / 2}" y="${H / 2}" font-size="12" text-anchor="middle" fill="#9aa3b5">${t ? '학습 준비 중 (처음 평가)…' : '학습을 시작하면 평가 성공률이 그려집니다'}</text></svg>`;
  if (p.curve.length > 1) g += `<polyline points="${p.curve.map(c => `${X(c.t)},${Y(c.train_rate)}`).join(' ')}" fill="none" stroke="#9aa3b5" stroke-width="1.2" stroke-dasharray="3 3"/>`;
  for (const k of ['base', 'noise', 'servo']) {
    const pts = p.evals.map(e => `${X(e.t)},${Y(e[k])}`);
    g += `<polyline points="${pts.join(' ')}" fill="none" stroke="${SC_COL[k]}" stroke-width="2.2"/>` + p.evals.map(e => `<circle cx="${X(e.t)}" cy="${Y(e[k])}" r="2.6" fill="${SC_COL[k]}"/>`).join('');
  }
  if (t.status === 'running') g += `<line x1="${X(p.elapsed)}" x2="${X(p.elapsed)}" y1="${T}" y2="${B}" stroke="#c5cddb" stroke-dasharray="2 3"/>`;
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%">${g}</svg>`;
}
function trainSummary(t) {
  const p = t.progress, e0 = p.evals[0], b = p.best;
  return `<table class="rt"><tr><th>평가 (40회씩)</th><th>학습 전</th><th>가장 좋을 때</th></tr>` + ['base', 'noise', 'servo'].map(k =>
    `<tr><td><span style="color:${SC_COL[k]}">●</span> ${SHORT[k]}</td><td>${Math.round(e0[k] * 100)}%</td><td><b>${Math.round(b[k] * 100)}%</b>${b[k] > e0[k] ? ` <span class="tag ok">+${Math.round((b[k] - e0[k]) * 100)}</span>` : ''}</td></tr>`).join('') + '</table>';
}
function vLearnTwin() {
  const R = S.robots, s = S.slot, t = S.train, running = t && (t.status === 'running' || t.status === 'starting');
  const robot = allRobots().find(r => r.id === S.robotSel), slotOk = s && s.ok && s.free;
  const canStart = R && R.trainer.ok && robot && robot.trainable && slotOk && !running;
  const sel = S.trains.length ? `<select id="trainSel">${S.trains.map(x => `<option value="${x.id}" ${x.id === S.trainId ? 'selected' : ''}>${x.created.slice(5, 16)} · ${x.minutes}분 ${x.status === 'done' ? '' : '(' + ({ running: '진행 중', starting: '준비', error: '오류' }[x.status] || x.status) + ')'}</option>`).join('')}</select>` : '';
  const pr = t && t.progress, pct = pr ? Math.min(100, Math.round(pr.elapsed / (t.minutes * 60) * 100)) : 0;
  return `${learnHead(sel)}
  <div class="page">
    ${view3d(`<div class="hud">${!s || !s.ok ? '🖱 설비 옆면을 클릭해 로봇을 세울 곳을 고르세요' : s.free ? '✓ 이 자리에서 학습합니다 · 다른 곳을 클릭하면 옮깁니다' : '✕ 로봇 자리가 막혔어요 · 다른 면을 클릭하세요'}</div><div class="vtools">${roofChip()}</div>
      <div class="tchart"><div class="row mini" style="gap:12px"><b style="color:var(--ink)">평가 성공률</b>${['base', 'noise', 'servo'].map(k => `<span><span style="color:${SC_COL[k]}">●</span> ${SHORT[k]}</span>`).join('')}<span>┄ 학습 중 회차 성공률</span>
        ${pr ? `<span style="margin-left:auto">${Math.floor(pr.elapsed / 60)}분 ${Math.round(pr.elapsed % 60)}초 · 회차 ${pr.episodes} · 업데이트 ${pr.updates.toLocaleString()} · ${esc(pr.device)}</span>` : ''}</div>
        <div style="flex:1;min-height:0">${trainChart(t)}</div></div>`)}
    <div class="col side3">
      <div class="card"><div class="step ${slotOk ? 'done' : 'cur'}"><div class="n">2</div><div style="flex:1;min-width:0"><b>작업 · 로봇 자리</b>
        <div class="mini more" style="margin:3px 0 5px">${R ? `${esc(R.task.name)} — ${esc(R.task.desc)}` : ''}</div>${slotKv(s)}</div></div></div>
      <div class="card"><div class="step ${slotOk && !t ? 'cur' : t ? 'done' : ''}"><div class="n">3</div><div style="flex:1;min-width:0"><b>학습 방식</b>
        <div class="mini more" style="margin:3px 0 4px">강화학습 SAC · Step 1 정책에서 이어서</div>
        ${R ? Object.entries(R.randomize).map(([k, v]) => `<label class="li" style="cursor:pointer"><input type="checkbox" data-rand="${k}" ${S.trainRand[k] ? 'checked' : ''} ${running ? 'disabled' : ''}> <span>${esc(v)}</span></label>`).join('') : ''}
        <div class="row" style="margin-top:4px"><span class="mini">학습 시간</span>${[5, 10, 20].map(x => `<button class="chip ${S.trainMin === x ? 'on' : ''}" data-min="${x}" ${running ? 'disabled' : ''}>${x}분</button>`).join('')}</div></div></div></div>
      <div class="card"><div class="step ${running ? 'cur' : t && t.status === 'done' ? 'done' : ''}"><div class="n">4</div><div style="flex:1;min-width:0"><b>실행 ${running ? '<span class="tag blue">진행 중</span>' : t && t.status === 'done' ? '<span class="tag ok">완료</span>' : t && t.status === 'error' ? '<span class="tag bad">오류</span>' : ''}</b>
        ${pr && running ? `<div class="bar" style="margin:6px 0"><i style="width:${pct}%"></i></div>` : ''}
        ${!t ? `<div class="mini" style="margin:4px 0">이 PC 의 GPU · 학습 중 평가는 기본·잡음·서보 40회씩 (검증 회차와 다른 목표)</div>` : ''}
        ${t && t.status === 'done' ? trainSummary(t) : ''}
        ${t && t.status === 'error' ? `<div class="note bad" style="margin:4px 0">${esc(t.error)}</div>` : ''}
        ${robot && !robot.trainable ? `<div class="note warn" style="margin:4px 0">${esc(robot.name)} 은(는) 아직 학습 환경이 없어요. 지금 학습할 수 있는 로봇: R100 + M1013</div>` : ''}
        ${R && !R.trainer.ok ? `<div class="note warn" style="margin:4px 0">학습 환경을 찾지 못했어요 (torch · LeRobot): ${esc(R.trainer.python)}</div>` : ''}
        <div class="row" style="margin-top:6px">${running ? `<button class="btn" id="stopTrain" style="flex:1">멈추고 지금까지 결과 저장</button>`
          : `<button class="btn ${t && t.status === 'done' ? '' : 'pri'}" id="startTrain" style="flex:1" ${canStart ? '' : 'disabled'}>학습 시작 (${S.trainMin}분)</button>`}
          ${t && t.has_policy ? `<button class="btn pri" id="toValTrained" style="flex:1">이 정책으로 검증 →</button>` : ''}</div>
      </div></div></div>
    </div></div>`;
}
/* 학습 단계: 1 로봇 · 2 동작 (한 화면) → 3 학습 방식 → 4 트윈에서 학습 → 검증 */
const METHODS = [
  { id: 'rl', name: '강화학습', desc: '보상으로 스스로 익힘 · SAC · 픽앤플레이스는 사람이 끼어들어 고침 (HIL-SERL)' },
  { id: 'il', name: '모방학습', desc: '시연을 따라 하기 · ACT · 시연 데이터 필요' },
];
function curRobot() { return allRobots().find(r => r.id === S.robotSel); }
function curTasks() { const r = curRobot(), c = S.robotCat; if (!r || !c) return []; const k = r.kind === 'twin' ? (c.robots.find(x => x.id === r.maps_to) || {}).kind : r.kind; return (k && c.tasks[k]) || []; }
function learnHead(right = '') {
  const steps = [[1, '로봇'], [2, '동작'], [4, S.taskSel === 'align' ? '트윈에서 학습' : '트윈에 놓기 · 녹화'], ...(S.taskSel === 'align' ? [] : [[5, '학습']])];
  const at = (S.act || S.hil) ? 5 : S.lstep === 1 ? (S.taskSel ? 2 : 1) : S.lstep;
  const done = k => (k === 1 && S.robotSel) || (k === 2 && S.taskSel) || (k === 4 && (S.act || S.hil));
  return `<div class="hd">${crumb('학습')}<div class="row"><h1>학습</h1>
    <div class="lsteps">${steps.map(([k, t]) => `<button class="${at === k ? 'cur' : done(k) ? 'done' : ''}" data-lstep="${k}" ${k === 5 && at !== 5 ? 'disabled' : ''}><i>${done(k) && at !== k ? '✓' : steps.findIndex(x => x[0] === k) + 1}</i>${t}</button>`).join('<span>›</span>')}<span>›</span><button data-lstep="v"><i>✓</i>검증</button></div>
    ${right ? `<span class="mini" style="margin-left:auto">기록</span>${right}` : ''}</div></div>`;
}
function vLearn() {
  if (S.tele) return vTele();
  if (S.hil && S.lstep === 4) return vHil();
  if (S.act && S.lstep === 4) return vAct();
  if (S.lstep === 4) return S.taskSel === 'align' ? vLearnTwin() : vLearnPlace();
  const r = curRobot(), tasks = curTasks(), c = S.robotCat;
  const prev = `<div class="view" id="pv"><div class="vload hidden" id="pvload"></div>
    ${r ? `<div class="hud"><b>${esc(r.name)}</b><br>${r.kind === 'twin' ? '트윈 형상 (관절 없음)' : `${esc(c.kinds[r.kind])} · ${r.dof}자유도 · ${esc(r.format)}`}${curTool() ? `<br>핸드: ${esc(c.tools[curTool()].name)}` : ''}</div>` : ''}</div>`;
  if (S.lstep === 3) S.lstep = 4;
  if (false) {
    const tk = tasks.find(t => t.id === S.taskSel);
    return `${learnHead()}<div class="page">${prev}<div class="col side3">
      <div class="card"><h3>선택</h3><div class="kv"><span>로봇</span><span>${esc(r ? r.name : '-')}</span><span>동작</span><span>${esc(tk ? tk.name : '-')}</span>${curTool() ? `<span>로봇 핸드</span><span>${esc(c.tools[curTool()].name)}</span>` : ''}</div></div>
      <div class="card grow"><h3>③ 학습 방식</h3><div class="stack">${METHODS.map(m => `<button class="opt ${S.method === m.id ? 'on' : ''}" data-method="${m.id}"><b>${m.name}</b><span>${esc(m.desc)}</span></button>`).join('')}</div></div>
      <div class="row"><button class="btn" data-lstep="1" style="flex:1">← 동작</button><button class="btn pri" data-lstep="4" style="flex:1" ${S.method ? '' : 'disabled'}>트윈에서 학습 →</button></div>
    </div></div>`;
  }
  const status = r && (r.kind === 'twin' && !r.maps_to ? '이 형상은 관절이 없고 맞는 로봇 모델도 없어 동작을 고를 수 없어요' : '');
  const jobs = (S.actAll || []).slice(0, 3);
  const jobCard = jobs.length ? `<div class="card"><h3>이 트윈에서 학습한 정책 <span class="r mini">눌러서 결과 보기</span></h3>${jobs.map(j => { const [c, t] = ACT_STATUS[j.status] || ['info', j.status];
    return `<button class="opt prow" data-ojob="${j.id}" style="margin-bottom:4px"><b>${esc(j.robot_name)} ${TASK_NAME[j.task] || j.task} · 모방학습</b><span><span class="tag ${c}">${t}</span> ${j.final ? `성공 ${Math.round(100 * j.final.success / j.final.n)}%` : ''} <span class="mini">${hhmm(j.created)}</span></span></button>`; }).join('')}</div>` : '';
  return `${learnHead()}${robotPick()}
  <div class="page">${prev}<div class="col side3">
    ${jobCard}
    <div class="card grow scroll"><h3>② 동작 ${r ? `<span class="r mini">${esc(r.name)}</span>` : ''}</h3>
      ${!r ? '<div class="mini">위에서 로봇을 고르세요</div>' : status ? `<div class="note warn">${esc(status)}</div>`
      : `<div class="stack">${tasks.map(t => `<button class="opt ${S.taskSel === t.id ? 'on' : ''}" data-task="${t.id}"><b>${esc(t.name)}${(t.trained || []).includes(r.maps_to || r.id) ? ' <span class="tag ok">학습된 정책 있음</span>' : ''}</b><span>${esc(t.desc)}</span>${S.taskSel === t.id ? `<span class="mini">트윈에서 놓을 것: ${t.place.map(p => esc(p.n)).join(' · ')}</span>` : ''}</button>`).join('')}</div>`}</div>
    ${handCard(tasks.find(t => t.id === S.taskSel))}
    <div class="row"><button class="btn pri" data-lstep="4" style="flex:1" ${S.taskSel ? '' : 'disabled'}>트윈에 놓기 →</button></div>
  </div></div>`;
}
/* 로봇 미리보기 3D (트윈과 따로) */
const PV = {
  init() {
    const r = this.r = new THREE.WebGLRenderer({ antialias: !LITE }); r.setPixelRatio(LITE ? 1 : Math.min(devicePixelRatio, 2));
    const sc = this.sc = new THREE.Scene(); sc.background = new THREE.Color(0xeef1f6);
    this.cam = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
    this.ctl = new OrbitControls(this.cam, r.domElement); this.ctl.enableDamping = true; this.ctl.autoRotate = true; this.ctl.autoRotateSpeed = 1.2;
    sc.add(new THREE.HemisphereLight(0xffffff, 0x8a93a8, 1.7)); const sun = new THREE.DirectionalLight(0xffffff, 1.3); sun.position.set(2, 4, 3); sc.add(sun);
    sc.add(new THREE.GridHelper(4, 40, 0xc5cddb, 0xdde2ea));
    this.g = new THREE.Group(); sc.add(this.g); this.cache = {};
    const loop = () => { requestAnimationFrame(loop); const h = this.r.domElement.parentElement; if (!h) return;
      const w = h.clientWidth, hh = h.clientHeight; if (w && (w !== this.w || hh !== this.h)) { this.w = w; this.h = hh; r.setSize(w, hh, false); this.cam.aspect = w / hh; this.cam.updateProjectionMatrix(); }
      this.ctl.update(); r.render(sc, this.cam); };
    loop(); this.ok = true;
  },
  async show(hostId, rid) {
    const host = document.getElementById(hostId); if (!host) return;
    if (!this.ok && !this.noGL) try { this.init(); } catch (e) { this.noGL = true; }
    if (this.noGL) { const el = document.getElementById('pvload'); el.classList.remove('hidden'); el.textContent = '3D 를 그릴 수 없어요 (GPU 없음)'; return; }
    host.prepend(this.r.domElement); this.w = 0;
    if (this.rid === rid) return; this.rid = rid; this.g.clear();    // rid = 미리보기 주소 (로봇 + 손)
    if (!rid) return;
    const ld = document.getElementById('pvload'); ld.textContent = '로봇 불러오는 중…'; ld.classList.remove('hidden');
    try {
      this.cache[rid] ||= new GLTFLoader().loadAsync(rid);
      const g = (await this.cache[rid]).scene.clone(); if (this.rid !== rid) return;
      g.rotation.x = -Math.PI / 2;    // Z-up → Y-up
      g.traverse(o => { if (o.isMesh) { o.geometry.computeVertexNormals(); o.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, metalness: 0.1 }); } });
      this.g.add(g);
      const b = new THREE.Box3().setFromObject(g), c = b.getCenter(new THREE.Vector3()), sz = b.getSize(new THREE.Vector3()), d = Math.max(sz.x, sz.y, sz.z);
      this.ctl.target.copy(c); this.cam.position.set(c.x + d * 1.3, c.y + d * 0.7, c.z + d * 1.5);
    } catch (e) { ld.textContent = '모델을 불러오지 못했어요'; return; }
    ld.classList.add('hidden');
  },
};
async function afterLearn() {
  const q = new URLSearchParams(location.search);    // 시험용: ?rtab=arm&rb=m1013&task=reach&lstep=3
  if (q.get('rtab') && !S._q) { S._q = 1; S.robotTab = q.get('rtab'); S.robotSel = q.get('rb') || S.robotSel; S.taskSel = q.get('task'); S.lstep = +(q.get('lstep') || 1); if (q.get('method')) S.method = q.get('method'); if (q.get('tool')) { S.toolSel = q.get('tool'); S.toolPicked = true; } render(); return; }
  document.querySelectorAll('[data-lstep]').forEach(b => b.onclick = () => {
    const k = b.dataset.lstep; if (b.disabled) return;
    if (k === 'v') { go('validate'); return; }
    if (+k >= 2 && !S.robotSel) { toast('먼저 로봇을 고르세요'); return; }
    if (+k >= 3 && !S.taskSel) { toast('먼저 동작을 고르세요'); return; }
    if (+k === 5) return;
    S.act = null; hilClose(); S.lstep = +k === 2 ? 1 : +k === 3 ? 4 : +k; render();
  });
  if (S.robotCatWs !== S.ws.id) { S.robotCatWs = S.ws.id; S.robotCat = await api(`/api/ws/${S.ws.id}/robots`); render(); return; }
  if (S.actAllWs !== S.ws.id) { S.actAllWs = S.ws.id; S.actAll = (await api(`/api/ws/${S.ws.id}/act`)).jobs; render(); return; }
  document.querySelectorAll('[data-ojob]').forEach(b => b.onclick = () => {     // 학습한 정책 → 바로 결과 화면
    const j = S.actAll.find(x => x.id === b.dataset.ojob), rb = S.robotCat.robots.find(x => x.id === j.robot_id);
    S.robotTab = rb ? rb.kind : S.robotTab; S.robotSel = j.robot_id; S.taskSel = j.task; S.toolSel = j.tool; S.toolPicked = true;
    S.lstep = 4; S.setupSaved = j.key; actOpen('job', j.id);
  });
  { const q = new URLSearchParams(location.search).get('ojob'); if (q && !S._ojQ) { S._ojQ = 1; const el = document.querySelector(`[data-ojob="${q}"]`); if (el) { el.click(); return; } } }   // 시험용: ?ojob=<job>
  if (S.taskSel && !S.toolSel && hasHand()) { const tk = curTasks().find(t => t.id === S.taskSel); if (tk && tk.tool) { S.toolSel = tk.tool; render(); return; } }
  document.querySelectorAll('[data-task]').forEach(b => b.onclick = () => {
    S.taskSel = b.dataset.task; const tk = curTasks().find(t => t.id === S.taskSel);
    if (tk && tk.tool && (!S.toolSel || (tk.tools_ok && !tk.tools_ok.includes(S.toolSel)) || !S.toolPicked)) S.toolSel = tk.tool;   // 동작에 맞는 손 자동 (직접 고른 게 맞으면 그대로)
    render();
  });
  document.querySelectorAll('[data-tool]').forEach(b => b.onclick = () => { S.toolSel = b.dataset.tool; S.toolPicked = true; render(); });
  document.querySelectorAll('[data-method]').forEach(b => b.onclick = () => { S.method = b.dataset.method; render(); });
  if (S.lstep !== 4) {
    document.querySelectorAll('[data-rtab]').forEach(b => b.onclick = () => { S.robotTab = b.dataset.rtab; render(); });
    document.querySelectorAll('[data-rb]').forEach(b => b.onclick = () => { if (S.robotSel !== b.dataset.rb) { S.taskSel = null; S.toolSel = null; S.toolPicked = false; } S.robotSel = b.dataset.rb; render(); });
    const r = curRobot();
    PV.show('pv', modelUrl());
    return;
  }
  if (S.tele) {
    if (V.placeG) V.placeG.visible = false; V.slotG.visible = !!S.tele.episode_s; V.onPick = null;
    const b = (id, f) => { const el = $(id); if (el) el.onclick = f; };
    const fin = () => { const n = (S.tele.f && S.tele.f.n) ?? S.tele.n ?? 0; teleStop(); if (n > 0) actOpen('setup'); };
    b('#teleEnd', fin); b('#teleDone', fin); b('#teleMore', () => teleSend({ type: 'continue' }));
    document.querySelectorAll('[data-omv]').forEach(x => x.onclick = () => { teleSend({ type: 'obj', mode: x.dataset.omv }); x.blur(); });
    document.querySelectorAll('[data-onudge]').forEach(x => x.onclick = () => { const [dx, dy] = x.dataset.onudge.split(',').map(Number); teleSend({ type: 'obj', mode: 'nudge', dx, dy }); x.blur(); });
    { const el = $('#objAuto'); if (el) el.onchange = () => { teleSend({ type: 'auto', on: el.checked }); el.blur(); }; }
    return;
  }
  if (S.hil) return afterHil();
  if (S.act) return afterAct();
  return S.taskSel === 'align' ? afterLearnTwin() : afterLearnPlace();
}
function hasHand() { const c = S.robotCat, id = robotModelId(); return !!(c && id && c.tool_robots.includes(id)); }
function curTool() { return hasHand() ? S.toolSel : null; }
function modelUrl() { const id = robotModelId(), t = curTool(); return id ? `/api/robots/${id}/preview.glb${t ? '?tool=' + t : ''}` : null; }
const TOOL_ICON = {
  gripper2f: '<path d="M44 6h12v10H44z M36 16h28v8H36z M38 24h6v22h-6z M56 24h6v22h-6z" fill="#64748b"/>',
  suction: '<path d="M44 6h12v12H44z M47 18h6v18h-6z M36 36h28l-4 8H40z" fill="#64748b"/>',
  screw: '<path d="M40 4h20v24H40z" fill="#d97706"/><path d="M47 28h6v8h-6z M49 36h2v12h-2z" fill="#64748b"/>',
  pointer: '<path d="M48 4h4v38h-4z" fill="#2563eb"/><circle cx="50" cy="44" r="3" fill="#2563eb"/>',
};
function handCard(tk) {
  const c = S.robotCat; if (!hasHand()) return '';
  return `<div class="card"><h3>로봇 핸드 <span class="r mini">팔 끝에 붙일 손</span></h3><div class="hands">${Object.entries(c.tools).map(([id, t]) => {
    const bad = tk && tk.tools_ok && !tk.tools_ok.includes(id), rec = tk && tk.tool === id;
    return `<button class="hb ${S.toolSel === id ? 'on' : ''}" data-tool="${id}" ${bad ? 'disabled' : ''} title="${esc(t.desc)}"><svg viewBox="0 0 100 50">${TOOL_ICON[id] || ''}</svg><b>${esc(t.name)}</b>${rec ? '<span class="tag ok">추천</span>' : bad ? '<span class="mini">안 맞음</span>' : ''}</button>`; }).join('')}</div>
    ${S.toolSel && c.tools[S.toolSel] ? `<div class="mini" style="margin-top:6px">${esc(c.tools[S.toolSel].desc)}</div>` : ''}</div>`;
}
function robotModelId() { const r = curRobot(); return r && r.kind !== 'twin' && r.available ? r.id : r && r.maps_to ? r.maps_to : null; }
function robotSpec() { const id = robotModelId(); return S.robotCat && S.robotCat.robots.find(x => x.id === id); }

/* ---- [4] 트윈에 놓기: 로봇 자리 · 물체 · 놓을 곳 · 목표 점 · A/B · 지점들 ---- */
const PLACE_HELP = {
  robot: '바닥을 클릭하면 그 자리에 로봇이 생겨요', object: '물체를 올려 둘 윗면(바닥·탁자·선반)을 클릭하세요',
  goal: '놓을 곳(윗면)을 클릭하세요', target: '닿을 점을 클릭하세요 (아무 면)', points: '바닥을 차례로 클릭해 지점을 더하세요',
  face: '설비의 세로 면(옆면·벽)을 클릭하세요',
};
function objSizes() {     // 손이 집을 수 있는 크기만 (2지 그리퍼 벌림 85 mm → 3·5·7 cm)
  const t = curTool() && S.robotCat.tools[curTool()];
  return ((t && t.obj_sizes) || [0.05, 0.1, 0.2]).map(v => [v, `${Math.round(v * 100)} cm`]);
}
const MOUNTS = [[0, '바닥'], [0.4, '0.4 m'], [0.7, '0.7 m']];
function mountOf(st) { return robotModelId() === 'm1013' ? (st.mount ?? 0.4) : 0; }
function placeKey() { return `${S.robotSel}/${S.taskSel}`; }
function placeItems() { const t = curTasks().find(t => t.id === S.taskSel); return t ? t.place : []; }
function placeSetup() { S.setups ||= {}; return (S.setups[placeKey()] ||= { objSize: 0.05, mount: 0.4 }); }
function placeDone(it, st) { const v = st[it.k]; return it.k === 'points' ? v && v.length >= 2 : !!(v && v.ok !== false && (it.k !== 'robot' || v.free)); }
function placeChecks(st) {
  const out = [], sp = robotSpec(), rb = st.robot;
  if (rb && !rb.free) out.push(['bad', `로봇 자리에 설비가 있어요: ${rb.blocking.slice(0, 2).join(', ')}`]);
  const tl = curTool() && S.robotCat.tools[curTool()];
  if (st.object && tl && tl.obj_max && (st.objSize || 0.05) > tl.obj_max)
    out.push(['bad', `물체(${Math.round((st.objSize || 0.05) * 100)} cm)가 ${tl.name}로 집을 수 있는 크기(${Math.round(tl.obj_max * 100 * 10) / 10} cm)보다 커요. 물체 크기를 줄이세요`]);
  if (rb && sp && sp.reach && S.robotCat.kinds[sp.kind] && sp.kind === 'arm')
    for (const k of ['object', 'goal', 'target']) if (st[k]) {
      const d = Math.hypot(st[k].p[0] - rb.p[0], st[k].p[1] - rb.p[1], st[k].p[2] - rb.p[2] - 0.15 - mountOf(st));
      if (d > sp.reach) out.push(['warn', `${placeItems().find(i => i.k === k).n} 이(가) 팔이 닿는 거리(${sp.reach} m)보다 멀어요: ${d.toFixed(2)} m`]);
    }
  return out;
}
function vLearnPlace() {
  const r = curRobot(), tk = curTasks().find(t => t.id === S.taskSel), st = placeSetup(), items = placeItems();
  S.placeAt = items.some(i => i.k === S.placeAt) ? S.placeAt : (items.find(i => !placeDone(i, st)) || items[0] || {}).k;
  const cur = items.find(i => i.k === S.placeAt), all = items.length > 0 && items.every(i => placeDone(i, st)), checks = placeChecks(st);
  const val = (it) => { const v = st[it.k]; if (!v) return '<span class="mini">아직</span>';
    if (it.k === 'points') return `${v.length}곳`;
    return `<span class="mini">x ${v.p[0].toFixed(2)} · y ${v.p[1].toFixed(2)} · z ${v.p[2].toFixed(2)}</span>`; };
  const meth = METHODS.find(m => m.id === S.method);
  return `${learnHead()}
  <div class="page">
    ${view3d(`<div class="hud">${cur ? `🖱 <b>${esc(cur.n)}</b> — ${PLACE_HELP[cur.k]}` : ''}</div>${roofChip()}`)}
    <div class="col side3">
      <div class="card"><h3>③ 트윈에 놓기 <span class="r mini">${esc(r ? r.name : '')} · ${esc(tk ? tk.name : '')}</span></h3>
        <div class="stack" style="gap:6px">${items.map((it, i) => `<button class="opt prow ${S.placeAt === it.k ? 'on' : ''}" data-pat="${it.k}">
          <b><i class="pn ${placeDone(it, st) ? 'ok' : ''}">${placeDone(it, st) ? '✓' : i + 1}</i>${esc(it.n)}</b>${val(it)}</button>`).join('')}</div>
        ${S.placeAt === 'object' ? `<div class="row" style="margin-top:8px;gap:6px"><span class="mini">물체 크기 (직육면체)</span>${objSizes().map(([v, t]) => `<button class="chip nw ${st.objSize === v ? 'on' : ''}" data-osz="${v}">${t}</button>`).join('')}</div>` : ''}
        ${S.placeAt === 'robot' && st.robot ? `<div class="row" style="margin-top:8px;gap:6px"><span class="mini">로봇 방향 ${Math.round((st.robot.yaw || 0) * 180 / Math.PI)}°</span><button class="chip nw" data-yaw="-15">⟲ 15°</button><button class="chip nw" data-yaw="15">⟳ 15°</button></div>` : ''}
        ${S.placeAt === 'robot' && robotModelId() === 'm1013' ? `<div class="row" style="margin-top:6px;gap:6px"><span class="mini">받침대 높이</span>${MOUNTS.map(([v, t]) => `<button class="chip nw ${(st.mount ?? 0.4) === v ? 'on' : ''}" data-mount="${v}">${t}</button>`).join('')}</div>` : ''}
        ${S.placeAt === 'points' && st.points && st.points.length ? `<div class="row" style="margin-top:8px"><button class="chip nw" data-pclear>지점 지우기</button></div>` : ''}
      </div>
      <div class="card grow"><h3>확인</h3>
        ${checks.map(([c, t]) => `<div class="note ${c === 'bad' ? 'warn' : 'info'}" style="margin-bottom:6px">${esc(t)}</div>`).join('')}
        ${all && !checks.some(c => c[0] === 'bad') ? '<div class="tag ok">✓ 다 놓았어요</div>' : !checks.length ? '<div class="mini">위 목록을 차례로 트윈에 놓으세요. 다시 놓으려면 그 줄을 누르고 클릭</div>' : ''}
        <div class="kv" style="margin-top:8px">${curTool() ? `<span>로봇 핸드</span><span>${esc(S.robotCat.tools[curTool()].name)}</span>` : ''}</div>
      </div>
      ${recCard(all)}
      <div class="row"><button class="btn" data-lstep="1" style="flex:1">← 동작</button><button class="btn ${S.setupSaved === placeKey() ? '' : 'pri'}" id="saveSetup" style="flex:1" ${all && !checks.some(c => c[0] === 'bad') ? '' : 'disabled'}>${S.setupSaved === placeKey() ? '✓ 저장됨' : '배치 저장'}</button></div>
    </div>
  </div>`;
}
const TELE_ROBOTS = ['m1013', 'r100_m1013'];
function recCard(all) {
  if (!TELE_ROBOTS.includes(robotModelId()) || S.taskSel === 'align') return '';
  const dm = S.demo && S.demo.key === placeKey() ? S.demo : null, saved = S.setupSaved === placeKey();
  return `<div class="card"><h3>시연 녹화 <span class="r mini">녹화한 시연 <b>${dm ? dm.n : 0}</b>개</span></h3>
    <div class="mini" style="margin-bottom:6px">키보드로 로봇을 조종해 성공한 시연만 저장해요 · 한 번에 ${40}초</div>
    <div class="row" style="gap:8px"><button class="btn pri" id="recStart" style="flex:1" ${all && saved && !placeChecks(placeSetup()).some(c => c[0] === 'bad') ? '' : 'disabled'}>⏺ 녹화 시작${all && !saved ? ' (배치 저장 먼저)' : ''}</button>
    <button class="btn" id="actOpen" style="flex:1" ${saved && dm && dm.n > 0 ? '' : 'disabled'}>학습 설정 →</button></div>
    <div class="mini" style="margin-top:6px">다 찍으면 학습 설정에서 모방학습(ACT 등) · 강화학습(HIL-SERL) 을 골라요</div></div>`;
}
function hilOk() { return robotModelId() === 'm1013' && S.taskSel === 'pick_place' && (curTool() || 'gripper2f') === 'gripper2f'; }
/* ---- 키보드 조종 녹화 화면 */
const KEYMAP = { KeyW: 'w', KeyA: 'a', KeyS: 's', KeyD: 'd', KeyQ: 'q', KeyE: 'e', ShiftLeft: 'shiftleft', ShiftRight: 'shiftright' };
const TELE_STATE = { ready: ['info', '준비'], rec: ['bad', '● 녹화 중'], saved: ['ok', '저장됨'], failed: ['warn', '실패'], ask: ['info', '확인'] };
function vTele() {
  const T = S.tele, f = T.f || {}, [cls, lab] = TELE_STATE[f.state] || ['info', '연결 중'];
  const key = (k, t) => `<div class="kk"><kbd>${k}</kbd><span>${t}</span></div>`;
  return `${learnHead()}
  <div class="page tele">
    <div class="quad">
      ${view3d(`<div class="hud tele"><span class="tag ${cls}">${lab}</span> <b id="teleT">${(f.t || 0).toFixed(1)}</b> / ${T.episode_s || 40} s · 저장 <b>${f.n ?? T.n ?? 0}</b>개<br><span id="teleMsg">${esc(f.msg || T.msg || '로봇 장면 만드는 중…')}</span></div><div class="qlab">3D 뷰 · 마우스로 돌리기</div>`)}
      ${['top', 'side', 'wrist'].map(k => `<div class="qcam"><img id="cam_${k}" ${T.cams && T.cams[k] ? `src="${T.cams[k]}"` : ''} alt=""><div class="qlab">${CAM_NAME[k]}${k === 'side' ? ' · 높이 보기' : ' · 녹화'}</div>${k !== 'side' ? ['up', 'down', 'left', 'right'].map(d => `<span class="ekey ${d}" id="${k[0]}k_${d}">${esc(((k === 'top' ? T.tkeys : T.wkeys) || {})[d] || '')}</span>`).join('') : ''}</div>`).join('')}
    </div>
    <div class="col side3">
      <div class="card"><h3>키보드 조종</h3><div class="mini" style="margin:-2px 0 6px">화면을 한 번 클릭한 뒤 키를 누르세요</div>
        <div class="keys">${key('Space', '녹화 시작')}${key('W / S', '앞 / 뒤')}${key('A / D', '왼쪽 / 오른쪽')}${key('왼 Shift', '아래로')}${key('오른 Shift', '위로')}${key('Q / E', '손목 돌리기')}${key('G', T.tool === 'suction' ? '흡착 켜기 / 끄기' : '잡기 / 놓기')}${key('R', '이번 회 다시')}</div></div>
      <div class="card grow"><h3>지금</h3>
        <div class="kv"><span>손</span><span id="teleGrip">${f.grip ? (T.tool === 'suction' ? '흡착 중' : '닫힘 (잡는 중)') : '열림'}</span><span>저장한 시연</span><span>${f.n ?? T.n ?? 0}개</span></div>
        ${T.tool !== 'pointer' ? `<div class="objmv"><div class="row" style="gap:6px;align-items:center"><b style="font-size:13px">물체 자리</b><span class="mini">${f.obj_off ? `앞뒤 ${f.obj_off[0] > 0 ? '+' : ''}${f.obj_off[0]} · 좌우 ${f.obj_off[1] > 0 ? '+' : ''}${f.obj_off[1]} cm` : '배치한 자리'}</span></div>
          <div class="row" style="gap:4px;margin-top:5px;flex-wrap:wrap">${[['rand', '🎲 무작위'], ['home', '↺ 처음']].map(([m, t]) => `<button class="chip nw" data-omv="${m}" ${f.state === 'ready' ? '' : 'disabled'}>${t}</button>`).join('')}
            ${[['f', '앞', 0.05, 0], ['b', '뒤', -0.05, 0], ['l', '왼', 0, 0.05], ['r', '오른', 0, -0.05]].map(([k, t, dx, dy]) => `<button class="chip nw" data-onudge="${dx},${dy}" title="5 cm" ${f.state === 'ready' ? '' : 'disabled'}>${t}</button>`).join('')}</div>
          <label class="li" style="cursor:pointer;margin-top:4px"><input type="checkbox" id="objAuto" ${f.auto ? 'checked' : ''}> <span class="mini">저장할 때마다 자동으로 바꾸기</span></label></div>` : ''}
        <div class="mini more" style="margin-top:8px">놓을 곳에 물체가 들어가고 손을 놓으면 자동으로 성공·저장. ${40}초가 지나거나 떨어뜨리면 저장하지 않고 다시 시작해요. ${5}개마다 더 할지 물어봐요.</div>
        ${f.state === 'ask' ? `<div class="note info" style="margin-top:10px"><b>${esc(f.msg)}</b><div class="row" style="margin-top:8px;gap:8px"><button class="btn pri" id="teleMore" style="flex:1">더 녹화</button><button class="btn" id="teleDone" style="flex:1">그만하기</button></div></div>` : ''}
      </div>
      <div class="row"><button class="btn" id="teleEnd" style="flex:1">녹화 끝내기</button></div>
    </div>
  </div>`;
}
const CAM_NAME = { top: '상단 카메라', wrist: '손목 카메라', side: '옆 카메라' };
function camCard() {      // 상단·손목 카메라 화면 (녹화·학습 재생에서 같이 씀). 그림은 #cam_<이름> 에 직접 넣음
  const c = (S.tele && S.tele.cams) || {};
  return `<div class="card"><h3>카메라 <span class="r mini">녹화 영상과 같은 화면</span></h3><div class="cams">${['top', 'wrist'].map(k =>
    `<figure><img id="cam_${k}" ${c[k] ? `src="${c[k]}"` : ''} alt=""><figcaption>${CAM_NAME[k]}</figcaption></figure>`).join('')}</div></div>`;
}
function teleSend(o) { const w = S.tele && S.tele.ws; if (w && w.readyState === 1) w.send(JSON.stringify(o)); }
function teleStop() {
  const T = S.tele; if (!T) return;
  teleSend({ type: 'stop' }); try { T.ws.close(); } catch (e) {}
  window.removeEventListener('keydown', T.kd, true); window.removeEventListener('keyup', T.ku, true); window.removeEventListener('blur', T.bl);
  S.tele = null; S.demoKey = null; if (V.slotG) V.slotG.visible = false; render();
}
function teleStart() {
  const key = placeKey(), T = S.tele = { key, down: new Set(), msg: '로봇 장면 만드는 중…' };
  const ws = T.ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/ws/${S.ws.id}/teleop?key=${encodeURIComponent(key)}`);
  ws.onmessage = async ev => {
    const m = JSON.parse(ev.data);
    if (m.type === 'error') { toast(m.msg); teleStop(); return; }
    if (m.type === 'init') {
      Object.assign(T, { episode_s: m.episode_s, n: m.n, tool: m.tool });
      V.setSlot({ base: m.slot.base, yaw: m.slot.yaw, floor_z: m.slot.floor_z });
      await V.loadRobot(m.glb, m.bodies); V.setFrame(m.frame); V.setTrail([]);
      V.focusSim([m.slot.base[0], m.slot.base[1], m.slot.floor_z + 0.8], 3.2); render(); return;
    }
    if (m.type === 'frame') {
      const prev = T.f; T.f = m; V.setFrame(m.f);
      for (const [f, p] of [['wkeys', 'wk_'], ['tkeys', 'tk_']]) if (m[f]) { T[f] = m[f]; for (const [d, k] of Object.entries(m[f])) { const el = $('#' + p + d); if (el && el.textContent !== k) el.textContent = k; } }
      if (m.cams) { T.cams = m.cams; for (const [k, v] of Object.entries(m.cams)) { const el = $('#cam_' + k); if (el) el.src = v; } }
      if (!prev || prev.state !== m.state || prev.n !== m.n || prev.grip !== m.grip || prev.msg !== m.msg || String(prev.obj_off) !== String(m.obj_off) || prev.auto !== m.auto) render();
      else { const el = $('#teleT'); if (el) el.textContent = m.t.toFixed(1); }
    }
  };
  ws.onclose = () => { if (S.tele === T) { toast('조종 연결이 끊겼어요'); teleStop(); } };
  const sendKeys = () => teleSend({ type: 'keys', down: [...T.down] });
  T.kd = e => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (KEYMAP[e.code]) { e.preventDefault(); if (!T.down.has(KEYMAP[e.code])) { T.down.add(KEYMAP[e.code]); sendKeys(); } return; }
    if (e.repeat) return;
    if (e.code === 'Space') { e.preventDefault(); teleSend({ type: 'start' }); }
    else if (e.code === 'KeyG') teleSend({ type: 'grip' });
    else if (e.code === 'KeyR') teleSend({ type: 'reset' });
  };
  T.ku = e => { if (KEYMAP[e.code]) { T.down.delete(KEYMAP[e.code]); sendKeys(); } };
  T.bl = () => { T.down.clear(); sendKeys(); };     // 창을 벗어나면 키를 다 뗀 것으로
  window.addEventListener('keydown', T.kd, true); window.addEventListener('keyup', T.ku, true); window.addEventListener('blur', T.bl);
  render();
}
/* ---- 모방학습 (ACT): 학습 설정 → 학습 중 → 결과 (재생) */
const ACT_HOURS = [[0.5, '30분'], [1, '1시간'], [3, '3시간'], [6, '6시간'], [8, '8시간']];
const ACT_EVAL = [20, 50, 100];
const ACT_IT_S = 12;           // 이 PC(RTX 4060) 에서 잰 학습 속도 (번/초)
const ACT_STATUS = { starting: ['info', '시작하는 중'], running: ['info', '학습 중'], done: ['ok', '끝'], stopped: ['ok', '멈춤 · 마무리함'], error: ['bad', '멈춤'] };
const hhmm = t => { const d = new Date(t * 1000); return `${d.getHours() < 12 ? '오전' : '오후'} ${(d.getHours() + 11) % 12 + 1}:${String(d.getMinutes()).padStart(2, '0')}`; };
const dur = s => s >= 3600 ? `${Math.floor(s / 3600)}시간 ${Math.round(s % 3600 / 60)}분` : `${Math.round(s / 60)}분`;
function actOpen(view = 'setup', job = null) {
  S.act = { view, job, hours: 6, eval_n: 50, sel: null, eps: null, jobs: null, data: null, play: null };
  render();
}
function vAct() {
  const A = S.act;
  if (A.view === 'job') return vActJob();
  const eps = A.eps || [], sel = A.sel || new Set(), on = eps.filter(e => sel.has(e.name));
  const secs = on.reduce((a, e) => a + e.s, 0), running = A.jobs && A.jobs.running;
  const steps = Math.round(A.hours * 3600 * 0.9 * ACT_IT_S / 1000) * 1000;
  const endT = Date.now() / 1000 + A.hours * 3600 + A.eval_n * 6;
  return `${learnHead()}
  <div class="page">
    <div class="card grow scroll" style="flex:1;min-width:0"><h3>쓸 시연 고르기 <span class="r mini">${on.length} / ${eps.length}개 · ${dur(secs)}</span></h3>
      <div class="row" style="gap:6px;margin:-2px 0 8px"><button class="chip nw" data-asel="all">모두</button><button class="chip nw" data-asel="none">모두 빼기</button>${eps.some(e => e.hits) ? '<button class="chip nw" data-asel="nohit">설비에 닿은 시연 빼기</button>' : ''}
        <span class="mini" style="margin-left:auto">눌러서 넣기 · 빼기</span></div>
      ${!A.eps ? '<div class="mini">녹화 목록 불러오는 중… (처음엔 설비에 닿았는지 세느라 조금 걸려요)</div>' : `<div class="egrid">${eps.map((e, i) => `<button class="ep ${sel.has(e.name) ? 'on' : ''}" data-ep="${e.name}">
        <img src="/api/ws/${S.ws.id}/demos/${A.folder}/${e.name}/thumb.jpg" loading="lazy" alt=""><b class="ck">${sel.has(e.name) ? '✓' : ''}</b>
        <span>#${i + 1} · ${e.s.toFixed(1)} s ${e.hits ? `<i class="tag warn">설비 닿음 ${e.hits}</i>` : ''}</span></button>`).join('')}</div>`}
    </div>
    <div class="col side3">
      ${methodCard('act')}
      <div class="card"><h3>학습 시간</h3><div class="row" style="gap:6px;flex-wrap:wrap">${ACT_HOURS.map(([v, t]) => `<button class="chip nw ${A.hours === v ? 'on' : ''}" data-ahr="${v}">${t}</button>`).join('')}</div>
        <div class="mini" style="margin-top:6px">약 ${(steps / 10000).toFixed(steps < 100000 ? 1 : 0)}만 번 학습 · 중간에 10번 트윈에서 시켜 보고 가장 잘한 정책을 남겨요</div></div>
      <div class="card"><h3>끝나면 트윈에서 검증</h3><div class="row" style="gap:6px">${ACT_EVAL.map(v => `<button class="chip nw ${A.eval_n === v ? 'on' : ''}" data-aev="${v}">${v}회</button>`).join('')}</div>
        <div class="mini" style="margin-top:6px">끝나는 시각 (예상) <b>${hhmm(endT)}</b></div></div>
      <div class="card grow scroll"><h3>자기 전에</h3>
        <div class="note info">노트북 <b>절전을 꺼 두세요</b>. 잠들면 학습이 멈춰요. 서버 창은 닫아도 학습은 계속돼요.</div>
        ${running ? `<div class="note warn" style="margin-top:6px">지금 다른 학습이 돌고 있어요 (${esc(running)})</div>` : ''}
        ${(A.jobs && A.jobs.jobs.length) ? `<div class="mini" style="margin:8px 0 4px">이 배치로 한 학습</div>${A.jobs.jobs.slice(0, 6).map(j => { const [c, t] = ACT_STATUS[j.status] || ['info', j.status];
          return `<button class="opt prow" data-ajob="${j.id}" style="margin-bottom:4px"><b>${hhmm(j.created)} · 시연 ${j.n_eps}개</b><span><span class="tag ${c}">${t}</span>${j.final ? ` 성공 ${j.final.success}/${j.final.n}` : ''}</span></button>`; }).join('')}` : ''}
      </div>
      <div class="row"><button class="btn" data-actback style="flex:1">← 녹화로</button><button class="btn pri" id="actGo" style="flex:1" ${on.length >= 2 && !running ? '' : 'disabled'}>학습 시작</button></div>
    </div>
  </div>`;
}
function actChart(d) {         // 학습 곡선 (손실, 로그) + 중간 평가 성공률 막대
  const W = 1000, H = 440, L = d.loss || [], E = d.evals || [];
  const maxS = Math.max(1, (L.length ? L[L.length - 1][0] : 0), ...E.map(e => e.step));
  const x = s => 40 + (W - 60) * s / maxS;
  const lv = L.map(l => Math.log10(Math.max(l[1], 1e-3))), lo = Math.min(...lv, 0), hi = Math.max(...lv, 1);
  const y = v => 20 + (H - 50) * (1 - (v - lo) / ((hi - lo) || 1));
  const path = L.map((l, i) => `${i ? 'L' : 'M'}${x(l[0]).toFixed(1)},${y(lv[i]).toFixed(1)}`).join('');
  const bars = E.map(e => { const h = (H - 50) * e.success / e.n; return `<rect x="${x(e.step) - 7}" y="${H - 30 - h}" width="14" height="${h}" fill="#16a34a" opacity=".75"><title>${e.step}번: 성공 ${e.success}/${e.n}</title></rect>
    <text x="${x(e.step)}" y="${H - 34 - h}" font-size="14" text-anchor="middle" fill="#166534">${Math.round(100 * e.success / e.n)}%</text>`; }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" class="achart"><line x1="40" y1="${H - 30}" x2="${W - 20}" y2="${H - 30}" stroke="#cbd5e1"/>
    ${bars}<path d="${path}" fill="none" stroke="#2563eb" stroke-width="2"/>
    <text x="40" y="${H - 12}" font-size="14" fill="#64748b">0</text><text x="${W - 20}" y="${H - 12}" font-size="14" text-anchor="end" fill="#64748b">${maxS.toLocaleString()}번</text>
    <text x="44" y="14" font-size="14" fill="#2563eb">— 학습 손실 (작을수록 시연과 비슷)</text><text x="${W - 20}" y="14" font-size="14" text-anchor="end" fill="#16a34a">■ 트윈에서 시켜 본 성공률</text></svg>`;
}
function vActJob() {
  const A = S.act, d = A.data || {}, [cls, lab] = ACT_STATUS[d.status] || ['info', '불러오는 중'];
  const live = d.status === 'starting' || d.status === 'running', fin = d.final, ro = d.rollouts || [];
  const budget = (d.hours || 0) * 3600, el = d.elapsed || (live && d.started ? Date.now() / 1000 - d.started : 0);
  const pct = live ? Math.min(100, 100 * el / (budget || 1)) : 100;
  const pr = ro.find(r => r.id === A.play);
  const left = fin && ro.length ? `<div class="quad">
      ${view3d(`<div class="hud tele">${pr ? `<span class="tag ${pr.ok ? 'ok' : 'bad'}">${pr.ok ? '성공' : '실패'}</span> 재생 ${ro.indexOf(pr) + 1} · <b id="actT">0.0</b> / ${pr.t} s<br>${esc(pr.msg)}${pr.hits ? ` · 설비 닿음 ${pr.hits}번` : ''}` : '재생 불러오는 중…'}</div><div class="qlab">3D 뷰 · 마우스로 돌리기</div>`)}
      ${['top', 'side', 'wrist'].map(k => `<div class="qcam"><img id="acam_${k}" alt=""><div class="qlab">${CAM_NAME[k]}</div></div>`).join('')}
    </div>`
    : `<div class="card grow" style="flex:1;min-width:0"><h3>학습 곡선 <span class="r mini">${d.step ? `${d.step.toLocaleString()}번 학습` : ''}</span></h3>
      ${(d.loss || []).length ? actChart(d) : `<div class="mini">${live ? '첫 기록을 기다리는 중… (1~2분)' : ''}</div>`}
      ${d.status === 'error' ? `<div class="note warn" style="margin-top:8px">${esc(d.error || '')}</div>` : ''}</div>`;
  const evs = d.evals || [];
  return `${learnHead()}
  <div class="page tele">
    ${left}
    <div class="col side3">
      <div class="card"><h3>모방학습 (ACT) <span class="r"><span class="tag ${cls}">${lab}</span></span></h3>
        <div class="bar"><i style="width:${pct.toFixed(1)}%"></i></div>
        <div class="kv" style="margin-top:6px"><span>지금</span><span>${esc(d.phase || '')}</span><span>시작</span><span>${d.created ? hhmm(d.created) : '-'}${live && budget ? ` · 끝 예상 ${hhmm(d.created + budget + d.eval_n * 6)}` : d.finished ? ` · 끝 ${hhmm(d.finished)}` : ''}</span>
          <span>학습</span><span>${(d.step || 0).toLocaleString()}번${d.it_s ? ` · ${d.it_s}번/초` : ''}</span><span>시연</span><span>${d.n_eps || '-'}개</span></div></div>
      ${fin ? `<div class="card"><h3>트윈 검증 (${fin.n}회)</h3><div class="big">${Math.round(100 * fin.success / fin.n)}<small>%</small></div>
        <div class="kv"><span>성공</span><span>${fin.success} / ${fin.n}</span><span>설비 닿음</span><span>${fin.hit_eps}회</span><span>평균 시간</span><span>${fin.mean_t != null ? fin.mean_t + ' s' : '-'}</span></div>
        <div class="row" style="gap:6px;margin-top:8px"><span class="mini">재생</span>${ro.map((r, i) => `<button class="chip nw ${A.play === r.id ? 'on' : ''}" data-aplay="${r.id}">${r.ok ? '✓' : '✗'} ${i + 1}</button>`).join('')}</div></div>` : ''}
      <div class="card grow scroll"><h3>중간 평가 <span class="r mini">트윈에서 ${evs[0] ? evs[0].n : 10}회씩</span></h3>
        ${evs.length ? evs.map(e => `<div class="li"><span>${e.step === d.best_step ? '★ ' : ''}${e.step.toLocaleString()}번</span><span class="v">성공 ${e.success}/${e.n}${e.hit_eps ? ` · 설비 닿음 ${e.hit_eps}` : ''}</span></div>`).join('')
          : '<div class="mini">학습 시간의 10%마다 트윈에서 시켜 봐요. ★ = 지금까지 가장 잘한 정책</div>'}</div>
      <div class="row">${live ? '<button class="btn" id="actStop" style="flex:1">멈추고 마무리</button>' : '<button class="btn" data-actnew style="flex:1">새 학습 설정</button>'}<button class="btn" data-actback style="flex:1">← 녹화로</button></div>
    </div>
  </div>`;
}
async function afterAct() {
  const A = S.act, ws = S.ws.id;
  if (V.placeG) V.placeG.visible = false; V.onPick = null;
  document.querySelectorAll('[data-actback]').forEach(b => b.onclick = () => { S.act = null; S.demoKey = null; render(); });
  document.querySelectorAll('[data-actnew]').forEach(b => b.onclick = () => actOpen('setup'));
  bindMethod();
  document.querySelectorAll('[data-ajob]').forEach(b => b.onclick = () => actOpen('job', b.dataset.ajob));
  if (A.view === 'setup') {
    if (!A.jobs) { A.jobs = await api(`/api/ws/${ws}/act?key=${encodeURIComponent(placeKey())}`); render(); return; }
    if (!A.eps) {
      const dm = await api(`/api/ws/${ws}/demos?key=${encodeURIComponent(placeKey())}`);
      if (!dm.folder) { A.eps = []; render(); return; }
      const r = await api(`/api/ws/${ws}/demos/${dm.folder}/episodes`);
      A.folder = r.folder; A.eps = r.episodes; A.sel = new Set(r.episodes.map(e => e.name)); render(); return;
    }
    document.querySelectorAll('[data-ep]').forEach(b => b.onclick = () => { const n = b.dataset.ep; A.sel.has(n) ? A.sel.delete(n) : A.sel.add(n); render(); });
    document.querySelectorAll('[data-asel]').forEach(b => b.onclick = () => {
      const k = b.dataset.asel; A.sel = new Set(A.eps.filter(e => k === 'all' || (k === 'nohit' && !e.hits)).map(e => e.name));
      if (k === 'nohit') toast('설비에 닿은 시연을 뺐어요'); render();
    });
    document.querySelectorAll('[data-ahr]').forEach(b => b.onclick = () => { A.hours = +b.dataset.ahr; render(); });
    document.querySelectorAll('[data-aev]').forEach(b => b.onclick = () => { A.eval_n = +b.dataset.aev; render(); });
    const g = $('#actGo'); if (g) g.onclick = async () => {
      g.disabled = true;
      try { const j = await post(`/api/ws/${ws}/act`, { key: placeKey(), episodes: [...A.sel], hours: A.hours, eval_n: A.eval_n }); toast('학습을 시작했어요'); S.actAllWs = null; actOpen('job', j.id); }
      catch (e) { toast(e.message); g.disabled = false; }
    };
    return;
  }
  // 학습 중 / 결과
  if (!A.data || A.data.id !== A.job) { A.data = await api(`/api/ws/${ws}/act/${A.job}`); render(); return; }
  const d = A.data, live = d.status === 'starting' || d.status === 'running';
  const st = $('#actStop'); if (st) st.onclick = async () => { await post(`/api/ws/${ws}/act/${A.job}/stop`, {}); toast('멈추는 중 — 가장 잘한 정책으로 마지막 검증을 해요'); };
  clearTimeout(A.poll);
  if (live) A.poll = setTimeout(async () => {
    if (S.act !== A || S.route !== 'learn') return;
    try { A.data = await api(`/api/ws/${ws}/act/${A.job}`); } catch (e) { }
    if (S.act === A && S.route === 'learn') render();
  }, 4000);
  document.querySelectorAll('[data-aplay]').forEach(b => b.onclick = () => { A.play = b.dataset.aplay; A.pdata = null; render(); });
  const ro = d.rollouts || [];
  if (d.final && ro.length) {
    if (!A.play) { A.play = (ro.find(r => r.ok) || ro[0]).id; render(); return; }
    if (!A.pdata || A.pdata.id !== A.play) {
      const base = `/api/ws/${ws}/act/${A.job}/r/${A.play}/`, f = await api(base + 'frames.json');
      A.pdata = { id: A.play, base, ...f }; A.pready = false;
      V.setSlot({ base: f.slot.base, yaw: f.slot.yaw, floor_z: f.slot.floor_z });
      await V.loadRobot(`/api/ws/${ws}/demos/${d.demos_folder}/scene.glb`, f.bodies); V.setTrail([]);
      V.focusSim([f.slot.base[0], f.slot.base[1], f.slot.floor_z + 0.8], 3.2); A.pready = true;
    }
    if (V.slotG) V.slotG.visible = true;
    if (!A.pint) {
      let i = 0;
      A.pint = setInterval(() => {
        const P = S.act && S.act.pdata;
        if (!P || S.route !== 'learn' || S.act.view !== 'job') { clearInterval(A.pint); A.pint = null; return; }
        if (!S.act.pready) return;
        if (i >= P.frames.length + 20) i = 0;                        // 끝에서 1초 쉬고 처음부터
        const k = Math.min(i, P.frames.length - 1);
        V.setFrame(P.frames[k]);
        if (k % P.img_every === 0) for (const c of P.cams) { const el = $('#acam_' + c); if (el) el.src = `${P.base}${c}_${String(k / P.img_every).padStart(4, '0')}.jpg`; }
        const t = $('#actT'); if (t) t.textContent = (k / P.fps).toFixed(1);
        i++;
      }, 50);
    }
  }
}
/* 놓은 것 3D (시뮬 좌표 그룹 V.sim 아래) */
const RGLB = {};
async function drawPlace(st = placeSetup(), rid = robotModelId(), url = modelUrl(), foot = (robotSpec() || {}).foot) {
  if (V.noGL) return;
  if (!V.placeG) { V.placeG = new THREE.Group(); V.sim.add(V.placeG); }
  const G = V.placeG, tok = (V.placeTok = (V.placeTok || 0) + 1); G.clear(); G.visible = true;
  const mat = c => new THREE.MeshStandardMaterial({ color: c, roughness: 0.5 });
  const rb = st.robot;
  if (rb && rid) {
    RGLB[url] ||= new GLTFLoader().loadAsync(url);
    const g = (await RGLB[url]).scene.clone();
    g.traverse(o => { if (o.isMesh) { o.geometry.computeVertexNormals(); o.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6 }); } });
    const w = new THREE.Group(), mh = rid === 'm1013' ? (st.mount ?? 0.4) : 0; g.position.z = mh; w.add(g); w.position.set(...rb.p); w.rotation.set(0, 0, rb.yaw || 0);
    if (mh > 0) { const pd = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.32, mh), mat(0x5a5e6b)); pd.position.z = mh / 2; w.add(pd); }
    if (foot) {   // 받침 자리: 비었으면 초록, 막히면 빨강
      const [x0, x1, y0, y1] = foot, f = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, y1 - y0), new THREE.MeshBasicMaterial({ color: rb.free ? 0x16a34a : 0xdc2626, transparent: true, opacity: 0.35, depthWrite: false }));
      f.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0.01); w.add(f);
    }
    if (tok === V.placeTok) G.add(w);    // 기다리는 동안 다시 그렸으면 버림
  }
  if (st.object) { const a = st.objSize || 0.1, m = new THREE.Mesh(new THREE.BoxGeometry(a, a, a), mat(0xf59e0b)); m.position.set(st.object.p[0], st.object.p[1], st.object.p[2] + a / 2); G.add(m); }
  if (st.goal) { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 0.01, 32), new THREE.MeshBasicMaterial({ color: 0x16a34a, transparent: true, opacity: 0.6 })); m.rotation.x = Math.PI / 2; m.position.set(st.goal.p[0], st.goal.p[1], st.goal.p[2] + 0.006); G.add(m);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.01, 0.01, 0.6, 8), mat(0x16a34a)); pole.rotation.x = Math.PI / 2; pole.position.set(st.goal.p[0], st.goal.p[1], st.goal.p[2] + 0.3); G.add(pole); }
  if (st.target) { const m = new THREE.Mesh(new THREE.SphereGeometry(0.03, 16, 12), new THREE.MeshBasicMaterial({ color: 0xef4444 })); m.position.set(...st.target.p); G.add(m); }
  if (st.face) { const m = new THREE.Mesh(new THREE.SphereGeometry(0.05, 16, 12), new THREE.MeshBasicMaterial({ color: 0x2563eb })); m.position.set(...st.face.panel_center); G.add(m); }
  if (st.points && st.points.length) {
    const pts = st.points.map(q => new THREE.Vector3(q.p[0], q.p[1], q.p[2] + 0.05));
    if (rb) pts.unshift(new THREE.Vector3(rb.p[0], rb.p[1], rb.p[2] + 0.05));
    G.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x2563eb })));
    st.points.forEach(q => { const m = new THREE.Mesh(new THREE.SphereGeometry(0.08, 16, 12), new THREE.MeshBasicMaterial({ color: 0x2563eb })); m.position.set(q.p[0], q.p[1], q.p[2] + 0.08); G.add(m); });
  }
}
async function afterLearnPlace() {
  bindRoof();
  if (S.setupsWs !== S.ws.id) { S.setupsWs = S.ws.id; S.setups = await api(`/api/ws/${S.ws.id}/learn_setup`); render(); return; }
  const st = placeSetup();
  if (V.slotG) V.slotG.visible = false; V.marker && (V.marker.visible = false);
  if (S.demoKey !== placeKey()) {        // 저장된 배치·녹화한 시연 수
    S.demoKey = placeKey(); const d = await api(`/api/ws/${S.ws.id}/demos?key=${encodeURIComponent(placeKey())}`);
    S.demo = { key: placeKey(), n: d.n }; if (d.saved && !S.setupSaved) S.setupSaved = placeKey(); render(); return;
  }
  { const el = $('#recStart'); if (el) el.onclick = teleStart; }
  { const el = $('#actOpen'); if (el) el.onclick = () => actOpen('setup'); }
  { const el = $('#hilOpen'); if (el) el.onclick = () => hilOpen('setup'); }
  { const q = new URLSearchParams(location.search).get('hil'); if (q && !S._hilQ && S.setupSaved === placeKey()) { S._hilQ = 1; hilOpen(q === 'setup' ? 'setup' : 'job', q === 'setup' ? null : q); return; } }   // 시험용: ?hil=setup / ?hil=<job>
  { const q = new URLSearchParams(location.search).get('act'); if (q && !S._actQ && S.setupSaved === placeKey()) { S._actQ = 1; actOpen(q === 'setup' ? 'setup' : 'job', q === 'setup' ? null : q); return; } }   // 시험용: ?act=setup / ?act=<job>
  if (!S._teleQ && new URLSearchParams(location.search).get('tele') && S.setupSaved === placeKey()) { S._teleQ = 1; teleStart(); return; }   // 시험용: ?tele=1
  document.querySelectorAll('[data-mount]').forEach(b => b.onclick = async () => { st.mount = +b.dataset.mount; S.setupSaved = null; render(); });
  drawPlace();
  if (st.robot && S.placeFocus !== placeKey()) {     // 들어올 때 한 번, 놓은 로봇 쪽을 보기
    S.placeFocus = placeKey(); const q = [st.robot, st.object, st.goal, st.target].filter(Boolean).map(v => v.p);
    const c = [0, 1, 2].map(i => q.reduce((a, v) => a + v[i], 0) / q.length); c[2] += 0.5;
    const spread = Math.max(...q.map(v => Math.hypot(v[0] - c[0], v[1] - c[1])));   // 다 보이게 떨어져서
    setTimeout(() => V.topView(c, Math.max(2.6, spread * 2.6)), 50);   // 위에서 비스듬히 내려다보기 (벽·설비에 카메라가 막히지 않게)
  }
  document.querySelectorAll('[data-pat]').forEach(b => b.onclick = () => { S.placeAt = b.dataset.pat; render(); });
  document.querySelectorAll('[data-osz]').forEach(b => b.onclick = () => { st.objSize = +b.dataset.osz; S.setupSaved = null; render(); });
  document.querySelectorAll('[data-pclear]').forEach(b => b.onclick = () => { st.points = []; S.setupSaved = null; render(); });
  const checkRobot = async (p, yaw) => {
    const r = await post(`/api/ws/${S.ws.id}/spot`, { point: p, normal: [0, 0, 1], k: 'robot', robot: robotModelId(), yaw });
    if (r.ok) st.robot = { ...r, yaw };
  };
  document.querySelectorAll('[data-yaw]').forEach(b => b.onclick = async () => {
    await checkRobot(st.robot.p, (st.robot.yaw || 0) + (+b.dataset.yaw) * Math.PI / 180); S.setupSaved = null; render();
  });
  const sv = $('#saveSetup'); if (sv) sv.onclick = async () => {
    await fetch(`/api/ws/${S.ws.id}/learn_setup`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key: placeKey(), setup: { ...st, tool: curTool() } }) });
    S.setupSaved = placeKey(); S.demoKey = null; toast('트윈 배치를 저장했어요'); render();
  };
  V.onPick = async hit => {
    const k = S.placeAt, items = placeItems(); if (!k) return;
    try {
      if (k === 'face') {
        const s = await post(`/api/ws/${S.ws.id}/slot`, hit);
        if (!s.ok) { toast(s.reason); return; } st.face = s;
      } else {
        let yaw = st.robot ? st.robot.yaw || 0 : 0;
        const r = await post(`/api/ws/${S.ws.id}/spot`, { ...hit, k, robot: robotModelId(), yaw });
        if (!r.ok) { toast(r.reason); return; }
        if (k === 'points') (st.points ||= []).push(r);
        else if (k === 'robot') {
          const tgt = st.object || st.target || st.goal;   // 물체·목표가 먼저 있으면 그쪽을 보게
          if (tgt) { yaw = Math.atan2(tgt.p[1] - r.p[1], tgt.p[0] - r.p[0]); await checkRobot(r.p, yaw); } else st.robot = { ...r, yaw };
        } else {
          st[k] = r;            // 물체·놓을 곳을 놓거나 옮겨도 로봇은 그대로 (현실에서 고정된 로봇이 돌지 않듯이)
        }
      }
      S.setupSaved = null;
      if (k !== 'points') { const nx = items.find(i => !placeDone(i, st)); if (nx) S.placeAt = nx.k; }
      render();
    } catch (e) { toast(e.message); }
  };
}
async function afterLearnTwin() {
  bindRoof();
  if (S.robotCatWs !== S.ws.id) { S.robotCatWs = S.ws.id; S.robotCat = await api(`/api/ws/${S.ws.id}/robots`); render(); return; }
  document.querySelectorAll('[data-rand]').forEach(c => c.onchange = () => { S.trainRand[c.dataset.rand] = c.checked; });
  document.querySelectorAll('[data-min]').forEach(c => c.onclick = () => { S.trainMin = +c.dataset.min; render(); });
  const ts = $('#trainSel'); if (ts) ts.onchange = () => { S.trainId = ts.value; S.train = S.trains.find(x => x.id === ts.value); watchTrain(); render(); };
  const sb = $('#startTrain'); if (sb) sb.onclick = startTrain;
  const st = $('#stopTrain'); if (st) st.onclick = async () => { await post(`/api/train/${S.ws.id}/${S.trainId}/stop`, {}); toast('멈추는 중 · 마지막 평가 뒤 저장합니다'); };
  const tv = $('#toValTrained'); if (tv) tv.onclick = () => { S.policySel = 'train:' + S.trainId; if (S.train.slot) S.slot = S.train.slot; go('validate'); };
  if (!S.robots) { S.robots = await api('/api/robots'); render(); return; }
  if (S.trainsWs !== S.ws.id) {
    await loadTrains();
    if (!S.trainId && S.trains.length) { S.train = S.trains[0]; S.trainId = S.train.id; if (!S.slot) S.slot = S.train.slot; watchTrain(); }
    render(); return;
  }
  await showRobot();
  bindSlotPick();
}
async function startTrain() {
  try {
    const r = await post(`/api/ws/${S.ws.id}/train`, { slot: S.slot, minutes: S.trainMin, randomize: Object.keys(S.trainRand).filter(k => S.trainRand[k]), robot: S.robotSel });
    S.trainId = r.job; S.train = { id: r.job, status: 'starting', minutes: S.trainMin, progress: null };
    await loadTrains(); S.train = S.trains.find(x => x.id === r.job) || S.train;
    watchTrain(); render();
  } catch (e) { toast(e.message); }
}
function watchTrain() {
  clearInterval(S.tpoll); S.tpoll = null;
  if (!S.train || !['running', 'starting'].includes(S.train.status)) return;
  S.tpoll = setInterval(async () => {
    const t = await api(`/api/train/${S.ws.id}/${S.trainId}`);
    S.train = t; const i = S.trains.findIndex(x => x.id === t.id); if (i >= 0) S.trains[i] = t;
    if (!['running', 'starting'].includes(t.status)) { clearInterval(S.tpoll); S.tpoll = null; toast(t.status === 'done' ? '학습 끝 · 이 정책으로 검증할 수 있어요' : '학습 오류'); }
    if (S.route === 'learn') render();
  }, 2000);
}

/* ================= 시작 ================= */
(async () => {
  render();
  try {
    await refreshLists();
    const want = location.hash.slice(1), last = new URLSearchParams(location.search).get('ws') || localStorage.getItem('dtp.ws');
    const pickWs = S.wsList.find(w => w.id === last) || (S.wsList.length === 1 ? S.wsList[0] : null);
    if (pickWs && !S.ws) S.ws = await api('/api/ws/' + pickWs.id);
    if (S.ws && ['twin', 'learn', 'validate', 'report'].includes(want)) S.route = want;
    render();
    const q = new URLSearchParams(location.search).get('pick');   // 시험용: ?pick=x,y,z,nx,ny,nz
    if (q && S.route === 'validate') { const v = q.split(',').map(Number); setTimeout(() => V.onPick && V.onPick({ point: v.slice(0, 3), normal: v.slice(3, 6), node: 'test' }), 1500); }
  } catch (e) { toast('서버 연결 실패: ' + e.message); }
})();

// 시험용: ?check=1 → 넘침 검사 결과를 #chk 에 쓴다 (헤드리스 크롬 --dump-dom 으로 읽음)
if (new URLSearchParams(location.search).get('check')) setTimeout(() => {
  const out = [`page ${document.documentElement.scrollHeight}/${innerHeight} main ${$('#main').scrollHeight}/${$('#main').clientHeight}`];
  document.querySelectorAll('.card,.col,.page').forEach(el => {
    if (el.classList.contains('scroll')) return;
    if (el.scrollHeight > el.clientHeight + 2) out.push(`OVF ${el.className} ${el.scrollHeight}>${el.clientHeight} "${el.textContent.trim().slice(0, 30)}"`);
  });
  const p = document.createElement('pre'); p.id = 'chk'; p.textContent = out.join('\n'); document.body.append(p);
}, +new URLSearchParams(location.search).get('check'));

/* ---- 강화학습 HIL-SERL (app/rl, app/train/hil_learner.py)
   설정: 보상 조각 · 시연 섞기 · 학습 시간 → 학습 중: 로봇을 실제 속도로 보며 Space 로 끼어들기 → 끝: 평가 + 한 번 보기 */
const HIL_HOURS = [[0.25, '15분'], [0.5, '30분'], [1, '1시간'], [2, '2시간'], [4, '4시간']];
const HIL_EVAL = [20, 50];
const HIL_STATUS = { starting: ['info', '시작하는 중'], running: ['info', '학습 중'], eval: ['info', '마지막 평가 중'], done: ['ok', '끝'], error: ['bad', '멈춤'] };
const HIL_KEYMAP = { KeyW: 'w', KeyA: 'a', KeyS: 's', KeyD: 'd', ShiftLeft: 'shiftleft', ShiftRight: 'shiftright' };
function hilOpen(view = 'setup', job = null) {
  hilClose();
  S.hil = { view, job, hours: 1, eval_n: 20, use_demos: true, reward: null, info: null, jobs: null, demo: null, data: null, live: null };
  render();
}
function hilClose() {
  const H = S.hil; if (!H) return;
  clearTimeout(H.poll); hilLiveStop(H); S.hil = null;
}
function hilLiveStop(H) {
  const L = H && H.live; if (!L) return;
  try { L.ws.send(JSON.stringify({ type: 'stop' })); } catch (e) {}
  try { L.ws.close(); } catch (e) {}
  window.removeEventListener('keydown', L.kd, true); window.removeEventListener('keyup', L.ku, true); window.removeEventListener('blur', L.bl);
  H.live = null;
}
function hilSend(o) { const L = S.hil && S.hil.live; if (L && L.ws.readyState === 1) L.ws.send(JSON.stringify(o)); }
function hilLiveStart(H) {
  const L = H.live = { down: new Set(), on: false, f: null, cams: {} };
  const ws = L.ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/ws/${S.ws.id}/hil/${H.job}/live`);
  ws.onmessage = async ev => {
    const m = JSON.parse(ev.data);
    if (m.type === 'error') { toast(m.msg); hilLiveStop(H); render(); return; }
    if (m.type === 'init') {
      V.setSlot({ base: m.slot.base, yaw: m.slot.yaw, floor_z: m.slot.floor_z });
      await V.loadRobot(m.glb, m.bodies); V.setTrail([]); L.ready = true;
      V.focusSim([m.slot.base[0], m.slot.base[1], m.slot.floor_z + 0.8], 3.2); render(); return;
    }
    if (m.type === 'idle') { if (L.phase !== m.phase) { L.phase = m.phase; render(); } return; }
    if (m.type === 'frame') {
      const prev = L.f; L.f = m; L.phase = m.phase;
      if (L.ready) V.setFrame(m.f);
      for (const [f, p] of [['wkeys', 'hwk_'], ['tkeys', 'htk_']]) if (m[f]) for (const [d, k] of Object.entries(m[f])) { const el = $('#' + p + d); if (el && el.textContent !== k) el.textContent = k; }
      if (m.cams) { L.cams = m.cams; for (const [k, v] of Object.entries(m.cams)) { const el = $('#hcam_' + k); if (el) el.src = v; } }
      if (!prev || prev.human !== m.human || prev.ep !== m.ep || prev.grip !== m.grip || prev.mode !== m.mode) render();
      else { const el = $('#hilT'); if (el) el.textContent = m.t.toFixed(1); }
    }
  };
  ws.onclose = () => { if (S.hil === H && H.live === L) { H.live = null; render(); } };
  const send = () => hilSend({ type: 'keys', down: [...L.down] });
  L.kd = e => {
    if (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    if (e.code === 'Space') { e.preventDefault(); if (!e.repeat) { L.on = !L.on; if (!L.on) L.down.clear(); hilSend({ type: 'intervene', on: L.on }); send(); render(); } return; }
    if (e.code === 'KeyG') { e.preventDefault(); if (!e.repeat) hilSend({ type: 'grip' }); return; }
    const k = HIL_KEYMAP[e.code]; if (!k) return; e.preventDefault();
    if (!L.down.has(k)) { L.down.add(k); send(); }
  };
  L.ku = e => { const k = HIL_KEYMAP[e.code]; if (k && L.down.delete(k)) send(); };
  L.bl = () => { L.down.clear(); send(); };
  window.addEventListener('keydown', L.kd, true); window.addEventListener('keyup', L.ku, true); window.addEventListener('blur', L.bl);
}
function vHil() { return S.hil.view === 'job' ? vHilJob() : vHilSetup(); }
function vHilSetup() {
  const H = S.hil, I = H.info, w = H.reward || (I && I.reward) || {}, jobs = (H.jobs && H.jobs.jobs) || [];
  const fl = (H.demo && H.demo.folders) || [], dm = fl.find(x => x.folder === H.folder) || null;
  const busy = jobs.some(j => ['starting', 'running', 'eval'].includes(j.status));
  const flow = [['1', '정책이 로봇을 움직여요', '처음엔 시연을 흉내 내는 정도 · 트윈 설비와 같은 장면'],
    ['2', '보상으로 스스로 고쳐요', 'SAC · 매 배치 절반은 시연(RLPD)에서 뽑아 빨리 배워요'],
    ['3', '사람이 끼어들어 고쳐요', '화면을 보다 Space → 키보드로 조종. 고친 행동은 좋은 예로 따로 모아요'],
    ['4', '끝나면 트윈에서 평가', '마지막 정책과 가장 잘하던 때 정책을 같은 조건으로 비교해 나은 쪽을 남겨요']];
  return `${learnHead()}
  <div class="page">
    <div class="col" style="flex:1;min-width:0">
      <div class="card"><h3>HIL-SERL 이 하는 일 <span class="r mini">강화학습 + 시연 + 사람 개입</span></h3>
        <div class="hflow">${flow.map(([n, t, d]) => `<div><i>${n}</i><b>${t}</b><span>${d}</span></div>`).join('')}</div></div>
      <div class="card grow scroll"><h3>보상 <span class="r mini">숫자를 바꿀 수 있어요 · 0 이면 끔</span></h3>
        ${I ? Object.entries(I.labels).map(([k, t]) => `<div class="li"><span>${esc(t)}</span><span class="v"><input class="num" type="number" step="0.5" data-hrw="${k}" value="${w[k]}"></span></div>`).join('') : '<div class="mini">불러오는 중…</div>'}
        <div class="mini more" style="margin-top:8px">"다가가기·옮기기" 는 가까워진 만큼만 주고 멀어지면 그만큼 빼요 (가만히 있으면 0). 설비에 닿거나 떨어뜨리면 그 판은 끝나요. 한 판 최대 ${I ? I.episode_s : 20}초 · 1초에 ${I ? I.hz : 10}번 결정.</div>
        <div class="kv" style="margin-top:8px"><span>보는 것</span><span>관절 · 손 · 손끝 · 물체 위치(카메라 추정, 잡음 3 mm) · 놓을 곳</span><span>내는 것</span><span>손끝 이동 (앞뒤·좌우·위아래) + 잡기 — 키보드 조종과 같아요</span></div></div>
    </div>
    <div class="col side3">
      ${methodCard('hil')}
      <div class="card"><h3>시연 섞기</h3>
        <label class="li" style="cursor:pointer"><input type="checkbox" id="hilDemo" ${H.use_demos && dm ? 'checked' : ''} ${dm ? '' : 'disabled'}> <span>녹화한 시연 <b>${dm ? dm.n : 0}</b>개를 처음부터 섞기</span></label>
        ${fl.length > 1 || (fl.length && !fl[0].now) ? `<div class="mini" style="margin:6px 0 4px">어느 배치로 학습할까요 (시연과 같은 배치여야 섞을 수 있어요)</div><div class="stack" style="gap:4px">${fl.map(x => `<button class="opt prow ${H.folder === x.folder ? 'on' : ''}" data-hfold="${x.folder}"><b>${x.now ? '지금 배치' : '녹화 때 배치'} · 시연 ${x.n}개</b><span class="mini">${x.goal_up > 0.2 ? `놓을 곳 높이 ${x.goal_up.toFixed(2)} m` : '바닥에 놓기'}</span></button>`).join('')}</div>` : ''}
        ${!fl.length ? '<div class="mini">시연이 없으면 처음엔 아무렇게나 움직여서 오래 걸려요. 몇 개라도 녹화하면 훨씬 빨라요</div>' : ''}</div>
      <div class="card"><h3>학습 시간</h3><div class="row" style="gap:6px;flex-wrap:wrap">${HIL_HOURS.map(([v, t]) => `<button class="chip nw ${H.hours === v ? 'on' : ''}" data-hhr="${v}">${t}</button>`).join('')}</div>
        <div class="row" style="gap:6px;margin-top:8px"><span class="mini">끝나면 평가</span>${HIL_EVAL.map(v => `<button class="chip nw ${H.eval_n === v ? 'on' : ''}" data-hev="${v}">${v}회</button>`).join('')}</div>
        <div class="mini" style="margin-top:6px">화면을 보는 동안엔 실제 속도로 돌고(끼어들기용), 안 보면 빠르게 돌아요</div></div>
      <div class="card grow scroll"><h3>이 배치로 한 강화학습</h3>
        ${jobs.length ? jobs.slice(0, 6).map(j => { const [c, t] = HIL_STATUS[j.status] || ['info', j.status];
          return `<button class="opt prow" data-hjob="${j.id}" style="margin-bottom:4px"><b>${hhmm(j.created)} · ${j.hours < 1 ? Math.round(j.hours * 60) + '분' : j.hours + '시간'}</b><span><span class="tag ${c}">${t}</span>${j.final ? ` 성공 ${j.final.success}/${j.final.n}` : ` 회차 ${j.episodes}`}</span></button>`; }).join('')
          : '<div class="mini">아직 없어요</div>'}
        ${busy ? '<div class="note warn" style="margin-top:6px">지금 돌고 있는 학습이 있어요</div>' : ''}</div>
      <div class="row"><button class="btn" data-hback style="flex:1">← 녹화로</button><button class="btn pri" id="hilGo" style="flex:1" ${I && !busy ? '' : 'disabled'}>학습 시작</button></div>
    </div>
  </div>`;
}
function hilChart(pts) {        // 50회씩: 정책 성공률(파랑) · 사람 개입 비율(주황)
  const W = 600, Hh = 150; if (!pts || pts.length < 2) return '<div class="mini">50회마다 점이 찍혀요</div>';
  const x = i => 30 + (W - 40) * i / (pts.length - 1), y = v => 10 + (Hh - 30) * (1 - v);
  const line = (k, c) => `<polyline fill="none" stroke="${c}" stroke-width="2.5" points="${pts.map((p, i) => `${x(i).toFixed(1)},${y(p[k]).toFixed(1)}`).join(' ')}"/>`;
  return `<svg viewBox="0 0 ${W} ${Hh}" style="width:100%;height:100%">
    ${[0, 0.5, 1].map(v => `<line x1="30" x2="${W - 10}" y1="${y(v)}" y2="${y(v)}" stroke="#e5e7eb"/><text x="0" y="${y(v) + 4}" font-size="11" fill="#94a3b8">${v * 100}%</text>`).join('')}
    ${line('succ', '#2563eb')}${line('human', '#f59e0b')}<text x="30" y="${Hh - 2}" font-size="11" fill="#94a3b8">회차 →  ${pts[pts.length - 1].i + 1}</text></svg>`;
}
function vHilJob() {
  const H = S.hil, d = H.data || {}, [cls, lab] = HIL_STATUS[d.status] || ['info', '불러오는 중'], L = H.live, f = (L && L.f) || {};
  const live = ['starting', 'running'].includes(d.status), pr = d.progress || {}, rc = d.recent || {}, fin = d.final;
  const pct = live ? Math.min(100, 100 * (pr.elapsed || 0) / ((d.hours || 1) * 3600)) : 100;
  const human = L && L.on, res = f.result;
  const hud = !L ? '실시간 화면 연결 중…' : f.mode === 'watch' ? `<span class="tag info">정책 혼자</span> <b id="hilT">${(f.t || 0).toFixed(1)}</b> s${res ? ` · 지난 판 ${res.success ? '성공' : '실패'}` : ''}`
    : L.phase === 'done' ? '학습이 끝났어요 · 오른쪽 "정책이 하는 것 보기"' : L.phase === 'eval' ? '마지막 평가 중이에요 (화면 없이 빠르게)'
    : `<span class="tag ${human ? 'warn' : 'info'}">${human ? '사람 조종 중' : '정책이 조종'}</span> 회차 ${(f.ep ?? 0) + 1} · <b id="hilT">${(f.t || 0).toFixed(1)}</b> / 20 s${res ? `<br>지난 판: ${res.success ? (res.human ? '성공 (사람 도움)' : '성공') : res.reason === 'twin_collision' ? '설비에 닿음' : res.reason === 'drop' ? '떨어뜨림' : '시간 초과'}` : ''}`;
  return `${learnHead()}
  <div class="page tele">
    <div class="quad ${human ? 'hil-h' : ''}">
      ${view3d(`<div class="hud tele">${hud}</div><div class="qlab">3D 뷰 · 마우스로 돌리기</div>`)}
      ${['top', 'side', 'wrist'].map(k => `<div class="qcam"><img id="hcam_${k}" ${L && L.cams[k] ? `src="${L.cams[k]}"` : ''} alt=""><div class="qlab">${CAM_NAME[k]}</div>${k !== 'side' ? ['up', 'down', 'left', 'right'].map(dd => `<span class="ekey ${dd}" id="h${k[0]}k_${dd}"></span>`).join('') : ''}</div>`).join('')}
    </div>
    <div class="col side3">
      <div class="card"><h3>강화학습 HIL-SERL <span class="r"><span class="tag ${cls}">${lab}</span></span></h3>
        <div class="bar"><i style="width:${pct.toFixed(1)}%"></i></div>
        <div class="kv" style="margin-top:6px"><span>시간</span><span>${Math.floor((pr.elapsed || 0) / 60)}분 / ${Math.round((d.hours || 0) * 60)}분${d.created && live ? ` · 끝 예상 ${hhmm(d.created + d.hours * 3600)}` : ''}</span>
          <span>회차 · 경험</span><span>${d.episodes || 0}회 · ${(pr.online || 0).toLocaleString()}걸음</span><span>업데이트</span><span>${(pr.updates || 0).toLocaleString()}번${pr.device ? ` · ${esc(pr.device)}` : ''}</span>
          <span>시연 · 사람</span><span>시연 ${d.n_demo_eps || 0}개 · 사람이 고친 ${(pr.human || 0).toLocaleString()}걸음</span></div>
        ${d.status === 'error' ? `<div class="note warn" style="margin-top:6px">${esc(d.error || '')}</div>` : ''}
        ${d.status === 'eval' && d.eval_progress ? `<div class="mini" style="margin-top:6px">평가 ${d.eval_progress.done} / ${d.eval_progress.total}</div>` : ''}</div>
      ${fin ? `<div class="card"><h3>트윈 평가 (${fin.n}회, 정책 혼자)</h3><div class="big">${Math.round(100 * fin.success / fin.n)}<small>%</small></div>
        <div class="kv"><span>성공</span><span>${fin.success} / ${fin.n}</span><span>설비 닿음</span><span>${fin.hits}회</span><span>평균 시간</span><span>${fin.mean_time != null ? fin.mean_time + ' s' : '-'}</span>
          <span>고른 정책</span><span>${fin.picked === 'best' ? '가장 잘하던 때' : '마지막'}${fin.compare ? ` (마지막 ${fin.compare.last} · 잘하던 때 ${fin.compare.best ?? '-'})` : ''}</span></div>
        <div class="row" style="margin-top:8px"><button class="btn pri" id="hilWatch" style="flex:1" ${L ? '' : 'disabled'}>▶ 정책이 하는 것 보기</button></div></div>`
      : `<div class="card"><h3>끼어들기 <span class="r mini">화면을 한 번 클릭하고</span></h3>
        <div class="keys"><div class="kk"><kbd>Space</kbd><span>${human ? '정책에게 돌려주기' : '내가 조종하기'}</span></div><div class="kk"><kbd>W A S D</kbd><span>앞뒤 · 좌우</span></div><div class="kk"><kbd>Shift</kbd><span>왼 아래 · 오른 위</span></div><div class="kk"><kbd>G</kbd><span>잡기 / 놓기</span></div></div>
        <div class="mini more" style="margin-top:6px">정책이 엉뚱하게 가면 잠깐 잡아서 바로잡고 돌려주세요. 처음 몇 십 회에 자주, 나중엔 가끔이면 충분해요.</div></div>`}
      <div class="card grow"><h3>최근 ${rc.n || 0}회 <span class="r mini"><span style="color:#2563eb">●</span> 정책 성공률 <span style="color:#f59e0b">●</span> 사람 개입</span></h3>
        <div class="row" style="gap:6px;margin-bottom:6px"><span class="tag ok">혼자 성공 ${rc.self || 0}</span><span class="tag info">도움받아 성공 ${rc.helped || 0}</span><span class="tag warn">실패 ${rc.fail || 0}</span>${rc.hit ? `<span class="tag bad">설비 닿음 ${rc.hit}</span>` : ''}</div>
        <div style="flex:1;min-height:70px">${hilChart(d.curve)}</div></div>
      <div class="row">${live ? '<button class="btn" id="hilStop" style="flex:1">멈추고 평가</button>' : '<button class="btn" data-hnew style="flex:1">새 학습 설정</button>'}<button class="btn" data-hback style="flex:1">← 녹화로</button></div>
    </div>
  </div>`;
}
async function afterHil() {
  const H = S.hil, ws = S.ws.id;
  if (V.placeG) V.placeG.visible = false; V.onPick = null;
  document.querySelectorAll('[data-hback]').forEach(b => b.onclick = () => { hilClose(); render(); });
  document.querySelectorAll('[data-hnew]').forEach(b => b.onclick = () => hilOpen('setup'));
  bindMethod();
  document.querySelectorAll('[data-hjob]').forEach(b => b.onclick = () => hilOpen('job', b.dataset.hjob));
  if (H.view === 'setup') {
    if (V.slotG) V.slotG.visible = false;
    if (!H.info) {
      const [info, jobs, demo] = await Promise.all([api('/api/hil/info'), api(`/api/ws/${ws}/hil?key=${encodeURIComponent(placeKey())}`), api(`/api/ws/${ws}/hil_demos?key=${encodeURIComponent(placeKey())}`)]);
      if (S.hil !== H) return;
      const f0 = demo.folders.find(x => x.folder === H.prefFolder) || demo.folders[0];
      Object.assign(H, { info, jobs, demo, reward: { ...info.reward }, use_demos: !!f0, folder: f0 ? f0.folder : null }); render(); return;
    }
    document.querySelectorAll('[data-hrw]').forEach(el => el.onchange = () => { H.reward[el.dataset.hrw] = +el.value || 0; });
    document.querySelectorAll('[data-hhr]').forEach(b => b.onclick = () => { H.hours = +b.dataset.hhr; render(); });
    document.querySelectorAll('[data-hev]').forEach(b => b.onclick = () => { H.eval_n = +b.dataset.hev; render(); });
    { const el = $('#hilDemo'); if (el) el.onchange = () => { H.use_demos = el.checked; }; }
    document.querySelectorAll('[data-hfold]').forEach(b => b.onclick = () => { H.folder = b.dataset.hfold; H.use_demos = true; render(); });
    const g = $('#hilGo'); if (g) g.onclick = async () => {
      g.disabled = true; g.textContent = '장면 만드는 중…';
      try { const j = await post(`/api/ws/${ws}/hil`, { key: placeKey(), hours: H.hours, eval_n: H.eval_n, use_demos: H.use_demos, reward: H.reward, demos_folder: H.folder && (H.use_demos || !(H.demo.folders.find(x => x.folder === H.folder) || {}).now) ? H.folder : null }); toast('강화학습을 시작했어요 · Space 로 끼어들 수 있어요'); hilOpen('job', j.id); }
      catch (e) { toast(e.message); g.disabled = false; g.textContent = '학습 시작'; }
    };
    return;
  }
  if (!H.data || H.data.id !== H.job) { H.data = await api(`/api/ws/${ws}/hil/${H.job}`); if (S.hil === H) render(); return; }
  if (!H.live) hilLiveStart(H);
  if (V.slotG) V.slotG.visible = true;
  const st = $('#hilStop'); if (st) st.onclick = async () => { await post(`/api/ws/${ws}/hil/${H.job}/stop`, {}); toast('멈추는 중 — 지금까지 정책으로 평가해요'); };
  const wb = $('#hilWatch'); if (wb) wb.onclick = () => hilSend({ type: 'watch' });
  clearTimeout(H.poll);
  if (!H.data.final && H.data.status !== 'error') H.poll = setTimeout(async () => {
    if (S.hil !== H || S.route !== 'learn') return;
    try { H.data = await api(`/api/ws/${ws}/hil/${H.job}`); } catch (e) { }
    if (S.hil === H && S.route === 'learn') render();
  }, 3000);
}

/* 학습 설정의 "학습 방법": 모방학습(ACT · Diffusion · 플로우) / 강화학습(HIL-SERL) */
const LEARN_ALGOS = {
  il: { name: '모방학습', algos: [
    { id: 'act', name: 'ACT', desc: '동작 덩어리 예측 · 카메라 2대 + 관절' },
    { id: 'diffusion', name: 'Diffusion Policy', desc: '노이즈를 걷어 내며 동작 생성', soon: true },
    { id: 'flow', name: '플로우 매칭 (SmolVLA)', desc: '언어+비전 · 무거움 (8 GB GPU 빠듯)', soon: true }] },
  rl: { name: '강화학습', algos: [
    { id: 'hil', name: 'HIL-SERL', desc: '시연을 섞어 스스로 익힘 · Space 로 끼어들기' }] },
};
function methodCard(cur) {
  const g = cur === 'hil' ? 'rl' : 'il', hok = hilOk();
  return `<div class="card"><h3>학습 방법</h3>
    <div class="row" style="gap:6px;margin-bottom:6px">${Object.entries(LEARN_ALGOS).map(([k, v]) => `<button class="chip nw ${g === k ? 'on' : ''}" data-lgrp="${k}" ${k === 'rl' && !hok ? 'disabled title="지금은 M1013 + 2지 그리퍼 픽앤플레이스만"' : ''}>${v.name}</button>`).join('')}</div>
    <div class="stack" style="gap:4px">${LEARN_ALGOS[g].algos.map(a => `<button class="opt prow ${cur === a.id ? 'on' : ''}" data-lalgo="${a.id}" ${a.soon ? 'disabled' : ''}><b>${a.name}${a.soon ? ' <span class="tag">준비 중</span>' : ''}</b><span class="mini">${esc(a.desc)}</span></button>`).join('')}</div></div>`;
}
function bindMethod() {
  const to = id => {
    if (id === 'hil' && !S.hil) { const f = S.act && S.act.folder; S.act = null; hilOpen('setup'); if (f) S.hil.prefFolder = f; }
    else if (id === 'act' && !S.act) { hilClose(); actOpen('setup'); }
  };
  document.querySelectorAll('[data-lgrp]').forEach(b => b.onclick = () => { if (!b.disabled) to(LEARN_ALGOS[b.dataset.lgrp].algos[0].id); });
  document.querySelectorAll('[data-lalgo]').forEach(b => b.onclick = () => { if (!b.disabled) to(b.dataset.lalgo); });
}
