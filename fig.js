// The figures. All numbers come from the files in /data, which are made from real laps and real scores.
const NS = 'http://www.w3.org/2000/svg', still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const el = (n, a = {}, p, t) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (t !== undefined) e.textContent = t; if (p) p.append(e); return e; };
const h = (n, c, p, t) => { const e = document.createElement(n); if (c) e.className = c; if (t !== undefined) e.textContent = t; if (p) p.append(e); return e; };
const get = f => fetch('/data/' + f).then(r => r.json());
const poly = (x, y, close) => 'M' + x.map((v, i) => v + ' ' + y[i]).join('L') + (close ? 'Z' : '');
const soft = p => { let s = 'M' + p[0].map(v => v.toFixed(1)).join(' '); for (let i = 1; i < p.length - 1; i++) s += 'Q' + p[i].map(v => v.toFixed(1)).join(' ') + ' ' + ((p[i][0] + p[i + 1][0]) / 2).toFixed(1) + ' ' + ((p[i][1] + p[i + 1][1]) / 2).toFixed(1); return s + 'L' + p[p.length - 1].map(v => v.toFixed(1)).join(' '); };
const GREEN = '#00e676', INK = '#f2f0eb', DIM = '#8f8c85', ROAD = '#1d1d1b', BG = '#0b0b0b';

function road(svg, d) {
  const m = d.cars.mid; el('path', { d: poly(m.x, m.y, true), fill: 'none', stroke: ROAD, 'stroke-width': d.half * 2 * 1.6, 'stroke-linejoin': 'round' }, svg);
  const [ax, ay] = d.left[0], [bx, by] = d.right[0]; el('path', { d: 'M' + ax + ' ' + ay + 'L' + bx + ' ' + by, stroke: '#6b6963', 'stroke-width': 5 }, svg);
}
const frame = (d, pad) => { const x = d.cars.mid.x, y = d.cars.mid.y, a = Math.min(...x) - pad, b = Math.min(...y) - pad; return [a, b, Math.max(...x) + pad - a, Math.max(...y) + pad - b]; };
// where a car is after t seconds
function at(c, t) {
  const n = c.t.length; let lo = 0, hi = n - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (c.t[m] <= t) lo = m; else hi = m - 1; }
  const j = (lo + 1) % n, t1 = j ? c.t[j] : c.lap, k = Math.min(1, Math.max(0, (t - c.t[lo]) / (t1 - c.t[lo]))), mix = a => a[lo] + (a[j] - a[lo]) * k;
  return { x: mix(c.x), y: mix(c.y), v: mix(c.v), f: (lo + k) / n, brake: c.b[lo] === '1' };
}

async function hero(box) {
  const d = await get('line.json'), c = d.cars.fast, [X, Y, W, H] = frame(d, 40), svg = el('svg', { viewBox: [X, Y, W, H].join(' '), role: 'img', 'aria-label': 'The track Aldermoor with the line Apex 2.0 calculated for it, and a car driving it' }, null); box.append(svg); road(svg, d);
  const id = 'draw', mask = el('mask', { id, maskUnits: 'userSpaceOnUse', x: X, y: Y, width: W, height: H }, el('defs', {}, svg)), full = el('path', { d: poly(c.x, c.y, true), fill: 'none', stroke: '#fff', 'stroke-width': 26 }, mask), g = el('g', { mask: 'url(#' + id + ')', fill: 'none', 'stroke-width': 7, 'stroke-linecap': 'butt', 'stroke-linejoin': 'round' }, svg), n = c.x.length, u = W / Math.max(300, box.clientWidth); g.setAttribute('stroke-width', Math.max(7, 3.4 * u));
  for (let i = 0; i < n;) { let j = i; while (j < n && c.b[j] === c.b[i]) j++; const xs = [], ys = []; for (let k = i; k <= j; k++) { xs.push(c.x[k % n]); ys.push(c.y[k % n]); } el('path', { d: poly(xs, ys), stroke: c.b[i] === '1' ? INK : GREEN }, g); i = j; }
  const car = el('g', {}, svg); el('circle', { r: 10.5 * u, fill: BG }, car); const dot = el('circle', { r: 7.5 * u, fill: INK }, car), txt = el('text', { 'font-size': 16 * u + 5, 'font-weight': 600, fill: INK, 'paint-order': 'stroke', stroke: BG, 'stroke-width': 9, 'stroke-linejoin': 'round' }, svg);
  const cx = X + W / 2, cy = Y + H / 2;
  const put = t => { const p = at(c, t % c.lap), q = at(c, (t + .12) % c.lap); car.setAttribute('transform', 'translate(' + p.x + ' ' + p.y + ')'); dot.setAttribute('fill', p.brake ? INK : GREEN); let dx = -(q.y - p.y), dy = q.x - p.x; const l = Math.hypot(dx, dy) || 1; dx /= l; dy /= l; if (dx * (p.x - cx) + dy * (p.y - cy) < 0) { dx = -dx; dy = -dy; } put.dx = (put.dx ?? dx) + (dx - (put.dx ?? dx)) * .08; put.dy = (put.dy ?? dy) + (dy - (put.dy ?? dy)) * .08; txt.setAttribute('x', Math.max(X + 45 * u, Math.min(X + W - 45 * u, p.x + put.dx * 46 * u))); txt.setAttribute('y', p.y + put.dy * 30 * u + 6 * u); txt.setAttribute('text-anchor', 'middle'); txt.textContent = Math.round(p.v) + ' km/h'; };
  if (still) { put(9); return; }
  const L = full.getTotalLength(); full.setAttribute('stroke-dasharray', L); full.setAttribute('stroke-dashoffset', L); full.animate([{ strokeDashoffset: L }, { strokeDashoffset: 0 }], { duration: 1900, easing: 'cubic-bezier(.45,0,.2,1)', fill: 'forwards' });
  let on = true, t = 0, last = 0; new IntersectionObserver(e => { on = e[0].isIntersecting; }).observe(box); const tick = now => { if (on) { t += Math.min(.05, (now - (last || now)) / 1000); put(t); } last = now; requestAnimationFrame(tick); }; requestAnimationFrame(tick);
}

async function race(box) {
  const d = await get('line.json'), KS = [['fast', GREEN], ['curv', INK], ['mid', DIM]], [X, Y, W, H] = frame(d, 40), svg = el('svg', { viewBox: [X, Y, W, H].join(' '), role: 'img', 'aria-label': 'Three cars drive the same track on three different lines' }); box.prepend(svg); road(svg, d); const u = W / Math.max(300, svg.clientWidth || box.clientWidth);
  [...KS].reverse().forEach(([k, col]) => { const c = d.cars[k]; el('path', { d: poly(c.x, c.y, true), fill: 'none', stroke: col, 'stroke-width': Math.max(3, 1.5 * u), opacity: k === 'fast' ? 1 : .8 }, svg); }); const cars = KS.map(([k, col]) => ({ k, col, c: d.cars[k] }));
  const ul = h('ul', 'cars'); svg.after(ul); cars.forEach(q => { const li = h('li', '', ul); li.style.setProperty('--c', q.col); h('b', '', li, q.c.name); q.out = h('span', 't', li, q.c.lap.toFixed(1) + ' s'); q.gap = h('span', 'g', li, ''); });
  [...cars].reverse().forEach(q => { q.dot = el('g', {}, svg); el('circle', { r: 9.5 * u, fill: BG }, q.dot); el('circle', { r: 7 * u, fill: q.col }, q.dot); });
  let speed = 4, t = 0, last = 0, on = false, hold = 0; const ctl = h('div', 'ctl'); ul.after(ctl);
  const again = h('button', '', ctl, 'Start again'); again.onclick = () => { t = 0; hold = 0; }; const bs = [[1, 'Real speed'], [4, '4 times faster']].map(([s, n]) => { const b = h('button', '', ctl, n); b.setAttribute('aria-pressed', s === speed); b.onclick = () => { speed = s; bs.forEach(z => z.setAttribute('aria-pressed', z === b)); }; return b; });
  const draw = () => { const f = Math.min(1, t / cars[0].c.lap >= 1 ? 1 : at(cars[0].c, t).f); cars.forEach(q => { const end = t >= q.c.lap, p = at(q.c, end ? 0 : t); q.dot.setAttribute('transform', 'translate(' + p.x + ' ' + p.y + ')'); q.out.textContent = Math.min(t, q.c.lap).toFixed(1) + ' s'; q.gap.textContent = end ? 'Finished' : q === cars[0] ? Math.round(p.v) + ' km/h' : Math.round((f - p.f) * d.length) + ' m behind'; }); };
  if (still) { cars.forEach(q => { q.out.textContent = q.c.lap.toFixed(1) + ' s'; }); const go = t0 => { t = t0; draw(); cars.forEach(q => { q.out.textContent = q.c.lap.toFixed(1) + ' s'; }); }; go(50); ctl.remove(); return; }
  new IntersectionObserver(e => { on = e[0].isIntersecting; }, { threshold: .15 }).observe(svg);
  const tick = now => { const dt = Math.min(.05, (now - (last || now)) / 1000); last = now; if (on) { if (t < cars[2].c.lap) t = Math.min(cars[2].c.lap, t + dt * speed); else if ((hold += dt) > 5) { t = 0; hold = 0; } draw(); } requestAnimationFrame(tick); }; draw(); requestAnimationFrame(tick);
}

async function uploads(box) {
  const { uploads: U, best } = await get('uploads.json'), small = innerWidth < 700, W = small ? 420 : 1100, H = small ? 420 : 480, L = 44, R = small ? 12 : 20, T = 26, B = 40, x = i => L + (W - L - R) * i / (U.length - 1), y = v => T + (H - T - B) * (100 - v) / 70, fs = small ? 14 : 15;
  const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Score of each of our 59 uploads. A table is below the chart.' }); box.prepend(svg);
  for (const v of [40, 60, 80, 100]) { el('path', { d: 'M' + L + ' ' + y(v) + 'H' + (W - R), stroke: v === 100 ? '#5c5a54' : '#2a2a27', 'stroke-width': 1 }, svg); el('text', { x: L - 10, y: y(v) + 5, 'text-anchor': 'end', 'font-size': fs, fill: DIM }, svg, v); }
  el('text', { x: L, y: y(100) - 9, 'font-size': fs, fill: DIM }, svg, 'A perfect car');
  el('path', { d: 'M' + L + ' ' + y(best) + 'H' + (W - R), stroke: INK, 'stroke-width': 1, 'stroke-dasharray': '2 5' }, svg); el('text', { x: L, y: y(best) - 8, 'font-size': fs, fill: INK }, svg, 'Best bot on the grid today: ' + best);
  const band = el('path', { stroke: GREEN, 'stroke-width': 9, 'stroke-linecap': 'round', opacity: 0 }, svg); el('path', { d: poly(U.map((_, i) => +x(i).toFixed(1)), U.map(u => +y(u[1]).toFixed(1))), fill: 'none', stroke: GREEN, 'stroke-width': 2, 'stroke-linejoin': 'round' }, svg);
  const cross = el('path', { stroke: '#6b6963', 'stroke-width': 1, opacity: 0 }, svg); U.forEach((u, i) => el('circle', { cx: x(i), cy: y(u[1]), r: small ? 2.4 : 4, fill: GREEN, stroke: BG, 'stroke-width': small ? .8 : 2 }, svg));
  const find = n => U.findIndex(u => u[0] === n); [[7, 'start', 34, small ? 'The slow start' : 'The slow start', 0], [37, 'middle', 34, 'New game rules', 0], [62, small ? 'middle' : 'start', small ? 152 : 52, 'A network drives', 0]].forEach(([n, a, dy, s]) => { const i = find(n), yy = y(U[i][1]); el('path', { d: 'M' + x(i) + ' ' + (yy + 9) + 'V' + (yy + dy - 15), stroke: '#6b6963' }, svg); el('text', { x: x(i) - (a === 'start' ? 6 : 0), y: yy + dy, 'text-anchor': a, 'font-size': fs, fill: INK, 'paint-order': 'stroke', stroke: BG, 'stroke-width': 5 }, svg, s); });
  el('text', { x: L, y: H - 8, 'font-size': fs, fill: DIM }, svg, small ? 'Early December' : 'First upload, early December'); el('text', { x: W - R, y: H - 8, 'text-anchor': 'end', 'font-size': fs, fill: DIM }, svg, (small ? '' : 'Upload ' + U[U.length - 1][0] + ', ') + U[U.length - 1][5]);
  const ring = el('circle', { r: 7, fill: GREEN, stroke: INK, 'stroke-width': 2, opacity: 0 }, svg), read = h('div', 'read'); svg.after(read); read.setAttribute('aria-live', 'polite'); let cur = -1;
  const show = i => { if (i === cur) return; cur = i; const u = U[i]; cross.setAttribute('d', 'M' + x(i) + ' ' + T + 'V' + (H - B)); cross.setAttribute('opacity', 1); ring.setAttribute('cx', x(i)); ring.setAttribute('cy', y(u[1])); ring.setAttribute('opacity', 1); read.replaceChildren(); h('b', '', read, 'Upload ' + u[0] + ': ' + u[1]); read.append(', first raced ' + (/\d/.test(u[5]) ? 'around ' : 'in ') + u[5] + ', ' + u[4] + (u[4] === 1 ? ' race.' : ' races.')); if (u[2] !== null) { band.setAttribute('d', 'M' + x(i) + ' ' + y(u[2]) + 'V' + y(u[3])); band.setAttribute('opacity', .28); read.append(' The true score is probably between ' + u[2] + ' and ' + u[3] + '.'); } else band.setAttribute('opacity', 0); };
  const near = e => { const r = svg.getBoundingClientRect(); show(Math.max(0, Math.min(U.length - 1, Math.round(((e.clientX - r.left) / r.width * W - L) / (W - L - R) * (U.length - 1))))); }; svg.addEventListener('pointermove', near); svg.addEventListener('pointerdown', near); svg.setAttribute('tabindex', 0); svg.addEventListener('keydown', e => { const k = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (k) { e.preventDefault(); show(Math.max(0, Math.min(U.length - 1, cur + k))); } }); show(find(78));
  const tb = box.querySelector('tbody'); U.forEach(u => { const r = h('tr', '', tb); [u[0], u[5], u[1], u[2] === null ? '' : u[2] + ' to ' + u[3], u[4]].forEach(v => h('td', '', r, v)); });
}

async function wobble(box) {
  const d = await get('wobble.json'), W = innerWidth < 700 ? 420 : 1100, H = innerWidth < 700 ? 150 : 210, n = d.code[0].length, all = [...d.code, ...d.net].flat(), lo = Math.min(...all) - .5, hi = Math.max(...all) + .5, x = i => W * i / (n - 1), y = v => H * (hi - v) / (hi - lo), pair = box.querySelector('.pair');
  for (const [k, name, col] of [['code', 'Apex 2.0, written code. Four laps on top of each other', INK], ['net', 'Apex 8.0, a neural network. Four laps, four lines', GREEN]]) { const s = h('div', '', pair); h('h3', '', s, name); const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': name }); s.append(svg); el('rect', { width: W, height: H, rx: 6, fill: '#161614' }, svg); d[k].forEach(l => el('path', { d: soft(l.map((v, i) => [x(i), y(v)])), fill: 'none', stroke: col, 'stroke-width': 1.6, opacity: .85, 'stroke-linejoin': 'round' }, svg)); const u = H / (hi - lo), tail = d[k][0].slice(-12), low = tail.reduce((a, b) => a + b) / 12 < (lo + hi) / 2, by = low ? 14 + u : H - 14; el('path', { d: 'M' + (W - 18) + ' ' + by + 'v' + -u, stroke: DIM, 'stroke-width': 2 }, svg); el('text', { x: W - 26, y: by - u / 2 + 5, 'text-anchor': 'end', 'font-size': 14, fill: DIM }, svg, '1 m'); }
}

async function bots(box) {
  const d = await get('wobble.json'), small = innerWidth < 700, W = small ? 420 : 1100, H = 150, L = 12, R = 24, x = v => L + (W - L - R) * v / 26, svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Wobble of 16 bots: written code 0.3 to 4.3 cm, neural networks 8.2 to 24 cm' }); box.prepend(svg);
  for (const v of [0, 5, 10, 15, 20, 25]) { el('path', { d: 'M' + x(v) + ' 34V112', stroke: '#2a2a27' }, svg); el('text', { x: x(v), y: 138, 'text-anchor': v ? 'middle' : 'start', 'font-size': 15, fill: DIM }, svg, v ? v + ' cm' : '0'); }
  el('text', { x: x(0), y: 20, 'font-size': small ? 15 : 17, fill: INK }, svg, small ? '11 written' : '11 with written code'); el('text', { x: x(8.2), y: 20, 'font-size': small ? 15 : 17, fill: INK }, svg, small ? '5 networks' : '5 neural networks');
  const used = []; [...d.sims].sort((a, b) => a[1] - b[1]).forEach(([k, v]) => { let r = 0; const X = x(v), w = small ? 13 : 15; while (used.some(q => q[1] === r && Math.abs(q[0] - X) < w)) r++; used.push([X, r]); const c = el('circle', { cx: X, cy: 100 - r * w, r: small ? 5.5 : 6.5, fill: k === 'nn' ? GREEN : INK }, svg); el('title', {}, c, (k === 'nn' ? 'Neural network: ' : 'Written code: ') + v + ' cm'); });
}
const F = { hero, race, uploads, wobble, bots }; document.querySelectorAll('[data-fig]').forEach(b => F[b.dataset.fig](b).catch(e => { console.error(e); h('p', '', b, 'This figure could not load.'); }));
