{
const $ = id => document.getElementById(id), M = window.MODEL;
const usd = n => '$' + Math.round(n).toLocaleString('en');
const HOODS = { NAmes: 'North Ames', CollgCr: 'College Creek', OldTown: 'Old Town', Edwards: 'Edwards', Somerst: 'Somerset', NridgHt: 'Northridge Heights', Gilbert: 'Gilbert', Sawyer: 'Sawyer', NWAmes: 'Northwest Ames', SawyerW: 'Sawyer West', Mitchel: 'Mitchell', BrkSide: 'Brookside', Crawfor: 'Crawford', IDOTRR: 'Iowa DOT and Rail Road', Timber: 'Timberland', NoRidge: 'Northridge', StoneBr: 'Stone Brook', SWISU: 'South and West of ISU', ClearCr: 'Clear Creek', MeadowV: 'Meadow Village', BrDale: 'Briardale', Blmngtn: 'Bloomington Heights', Veenker: 'Veenker', NPkVill: 'Northpark Villa', Blueste: 'Bluestem', Greens: 'Greens', GrnHill: 'Green Hills', Landmrk: 'Landmark' };

/* ---------- the model: the same steps as the scikit-learn pipeline ---------- */
const GROUP = [
  ['Size', /^(1st Flr SF|2nd Flr SF|Low Qual Fin SF|Gr Liv Area|TotalSF|TotRms AbvGrd|Bedroom AbvGr|Kitchen AbvGr|House Style|MS SubClass|Bldg Type)$/],
  ['Quality and condition', /^(Overall|Exter |Kitchen Qual|Functional|Heating|Central Air|Electrical|Exterior|Roof|Mas Vnr)/],
  ['Neighborhood', /^(Neighborhood|MS Zoning|Condition|Street|Alley)/],
  ['Age', /^(Year|HouseAge|RemodAge|Foundation)/],
  ['Basement', /^(Bsmt|Total Bsmt)/],
  ['Bathrooms', /^(Full Bath|Half Bath|TotalBath)/],
  ['Garage and drive', /^(Garage|HasGarage|Paved)/],
  ['Land', /^(Lot|Land)/]
];
const groupOf = c => (GROUP.find(g => g[1].test(c)) || ['Porch, fireplace and sale'])[0];
function predict(h) {
  let log = M.intercept; const parts = {};
  const add = (col, now, average) => { log += now; const g = groupOf(col); parts[g] = (parts[g] || 0) + now - average; };
  for (const [c, [fill, ln, mean, scale, w]] of Object.entries(M.num)) {
    let v = h[c] ?? fill; if (ln) v = Math.log1p(Math.max(v, 0)); add(c, w * (v - mean) / scale, 0);
  }
  for (const [c, [order, fill, mean, scale, w]] of Object.entries(M.ord)) {
    const i = order.indexOf(h[c]); add(c, w * ((i < 0 ? fill : i) - mean) / scale, 0);
  }
  for (const [c, cats] of Object.entries(M.nom)) {
    const avg = Object.values(cats).reduce((s, [w, share]) => s + w * share, 0); add(c, cats[h[c]] ? cats[h[c]][0] : 0, avg);
  }
  return { price: Math.expm1(log), parts };
}

/* ---------- editing a house ---------- */
let real, H, edited = false, at = 0;
const set = (c, v) => { H[c] = v; };
function derive() {
  set('Gr Liv Area', H['1st Flr SF'] + H['2nd Flr SF'] + H['Low Qual Fin SF']);
  set('TotalSF', H['Total Bsmt SF'] + H['1st Flr SF'] + H['2nd Flr SF']);
  set('HouseAge', Math.max(H['Yr Sold'] - H['Year Built'], 0)); set('RemodAge', Math.max(H['Yr Sold'] - H['Year Remod/Add'], 0));
  set('TotalBath', H['Full Bath'] + .5 * H['Half Bath'] + H['Bsmt Full Bath'] + .5 * H['Bsmt Half Bath']);
  set('HasGarage', H['Garage Area'] > 0 ? 1 : 0);
}
const or = (c, v) => H[c] === 'None' ? v : H[c];
const F = [
  { id: 'hood', name: 'Neighborhood', get: h => h.Neighborhood, put: v => set('Neighborhood', v), options: Object.keys(M.nom.Neighborhood).map(k => [k, HOODS[k] || k]).sort((a, b) => a[1].localeCompare(b[1])) },
  { id: 'qual', name: 'Materials and finish', col: 'Overall Qual', min: 1, max: 10, step: 1, show: v => v + ' of 10' },
  { id: 'cond', name: 'Condition', col: 'Overall Cond', min: 1, max: 9, step: 1, show: v => v + ' of 9' },
  { id: 'f1', name: 'Ground floor', col: '1st Flr SF', min: 400, max: 2600, step: 20, unit: 1 },
  { id: 'f2', name: 'Upper floor', col: '2nd Flr SF', min: 0, max: 1400, step: 20, unit: 1, put: v => {
      const was = H['2nd Flr SF'] > 0; set('2nd Flr SF', v);
      if (was !== v > 0) { set('House Style', v ? '2Story' : '1Story'); set('MS SubClass', v ? '60' : '20'); } } },
  { id: 'base', name: 'Basement', col: 'Total Bsmt SF', min: 0, max: 2400, step: 20, unit: 1, put: v => {
      const was = H['Total Bsmt SF'], k = was ? v / was : 0; set('Total Bsmt SF', v);
      if (!v) { for (const c of ['BsmtFin SF 1', 'BsmtFin SF 2', 'Bsmt Unf SF', 'Bsmt Full Bath', 'Bsmt Half Bath']) set(c, 0); for (const c of ['Bsmt Qual', 'Bsmt Cond', 'Bsmt Exposure', 'BsmtFin Type 1', 'BsmtFin Type 2']) set(c, 'None'); }
      else if (!was) { set('Bsmt Unf SF', v); set('Bsmt Qual', 'TA'); set('Bsmt Cond', 'TA'); set('Bsmt Exposure', 'No'); set('BsmtFin Type 1', 'Unf'); set('BsmtFin Type 2', 'Unf'); }
      else for (const c of ['BsmtFin SF 1', 'BsmtFin SF 2', 'Bsmt Unf SF']) set(c, H[c] * k); } },
  { id: 'year', name: 'Year built', col: 'Year Built', min: 1880, max: 2010, step: 1, put: v => { set('Year Built', v); if (H['Year Remod/Add'] < v) set('Year Remod/Add', v); } },
  { id: 'remod', name: 'Last remodelled', col: 'Year Remod/Add', min: 1950, max: 2010, step: 1, put: v => set('Year Remod/Add', Math.max(v, H['Year Built'])) },
  { id: 'kit', name: 'Kitchen quality', get: h => h['Kitchen Qual'], put: v => set('Kitchen Qual', v), options: [['Fa', 'Fair'], ['TA', 'Average'], ['Gd', 'Good'], ['Ex', 'Excellent']] },
  { id: 'bath', name: 'Full bathrooms', col: 'Full Bath', min: 0, max: 4, step: 1 },
  { id: 'half', name: 'Half bathrooms', col: 'Half Bath', min: 0, max: 2, step: 1 },
  { id: 'gar', name: 'Garage', col: 'Garage Cars', min: 0, max: 3, step: 1, show: v => v ? v + (v === 1 ? ' car' : ' cars') : 'None', put: v => {
      set('Garage Cars', v); set('Garage Area', [0, 288, 506, 808][v]);
      if (!v) for (const c of ['Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond']) set(c, 'None');
      else { set('Garage Type', or('Garage Type', 'Attchd')); set('Garage Finish', or('Garage Finish', 'Unf')); set('Garage Qual', or('Garage Qual', 'TA')); set('Garage Cond', or('Garage Cond', 'TA')); } } },
  { id: 'fire', name: 'Fireplaces', col: 'Fireplaces', min: 0, max: 3, step: 1, put: v => { set('Fireplaces', v); set('Fireplace Qu', v ? or('Fireplace Qu', 'TA') : 'None'); } },
  { id: 'lot', name: 'Land', col: 'Lot Area', min: 1500, max: 30000, step: 100, unit: 1 },
  { id: 'air', name: 'Central air conditioning', get: h => h['Central Air'], put: v => set('Central Air', v), options: [['Y', 'Yes'], ['N', 'No']] }
];
const sf = v => `${v.toLocaleString('en')} sq ft, ${Math.round(v * .0929).toLocaleString('en')} m²`;
$('edit').innerHTML = F.map(f => `<div class="f"><label for="${f.id}">${f.name}<output id="o-${f.id}"></output></label>${f.options ?
  `<select id="${f.id}">${f.options.map(o => `<option value="${o[0]}">${o[1]}</option>`).join('')}</select>` :
  `<input type="range" id="${f.id}" min="${f.min}" max="${f.max}" step="${f.step}">`}</div>`).join('');
for (const f of F) $(f.id).addEventListener('input', e => { const v = f.options ? e.target.value : +e.target.value; f.put ? f.put(v) : set(f.col, v); derive(); edited = true; draw(f); });
function sync(skip) {
  for (const f of F) {
    const v = f.get ? f.get(H) : H[f.col], input = $(f.id);
    if (f !== skip) { if (!f.options) { input.min = Math.min(f.min, v); input.max = Math.max(f.max, v); } input.value = v; }
    if (!f.options) { const t = f.show ? f.show(v) : f.unit ? sf(v) : String(v); $('o-' + f.id).textContent = t; input.setAttribute('aria-valuetext', t); }
  }
}

/* ---------- the drawing ---------- */
function house() {
  const cl = (v, a, b) => Math.max(a, Math.min(b, v)), q = H['Overall Qual'], two = H['2nd Flr SF'] > 0, cars = Math.round(H['Garage Cars']);
  const W = cl(150 + H['1st Flr SF'] / 9, 190, 390), G = cars * 62, total = W + G, x = 350 - total / 2 + (cars ? 0 : 0), ground = 356, fl = 84, h = fl * (two ? 2 : 1), top = ground - h, y = H['Year Built'];
  const wall = y < 1940 ? ['#f0d9a8', '#d6b87c'] : y < 1975 ? ['#c9734f', '#a75a3b'] : y < 2000 ? ['#f3efe6', '#d3ccbd'] : ['#dbe4ea', '#b5c4cf'], roof = q > 7 ? ['#3a4450', '#28303a'] : ['#6b5648', '#4f3f35'], trim = q > 5 ? '#fff' : '#ece6da';
  const win = (X, Y, w = 34, t = 40) => `<rect x="${X - 3}" y="${Y - 3}" width="${w + 6}" height="${t + 6}" fill="${trim}"/><rect x="${X}" y="${Y}" width="${w}" height="${t}" fill="#5f90ad"/><path d="M${X} ${Y + t}V${Y + t * .35}L${X + w * .6} ${Y}H${X}Z" fill="#a9d0e2"/><path d="M${X + w / 2} ${Y}v${t}M${X} ${Y + t / 2}h${w}" stroke="${trim}" stroke-width="2.5"/>${q > 6 ? `<path d="M${X - 12} ${Y - 3}h8v${t + 6}h-8zM${X + w + 4} ${Y - 3}h8v${t + 6}h-8z" fill="#2f4a5e"/>` : ''}`;
  const n = cl(Math.round((W - 70) / 78), 1, 4), row = (Y, door) => { let s = ''; const slots = n + (door ? 1 : 0), step = W / slots, mid = Math.floor(slots / 2); for (let i = 0; i < slots; i++) { const c = x + step * (i + .5); s += door && i === mid ? `<rect x="${c - 19}" y="${ground - 62}" width="38" height="62" fill="${trim}"/><rect x="${c - 15}" y="${ground - 58}" width="30" height="58" fill="#b3261e"/><rect x="${c + 7}" y="${ground - 30}" width="4" height="4" fill="#ffd76a"/><path d="M${c - 26} ${ground}h52v6h-52z" fill="#c8c4ba"/><path d="M${c - 22} ${ground + 6}l-26 40h96l-26-40z" fill="#d9d5ca"/>` : win(c - 17, Y); } return s; };
  let s = `<path d="M-1600 330H-200q240-54 580-18t320-16q500-20 1600 30V400H-1600z" fill="var(--lawn2)"/><path d="M-1600 352q1900-14 4000 0v48H-1600z" fill="var(--lawn)"/>`;
  const trees = cl(Math.round(H['Lot Area'] / 6000), 0, 4), spots = [48, 652, 112, 598];
  for (let i = 0; i < trees; i++) { const X = spots[i], k = i < 2 ? 1 : .72, b = 350 - (i < 2 ? 0 : 14); if (X > x - 34 && X < x + total + 34) continue; s += `<path d="M${X - 5 * k} ${b}h${10 * k}v${-60 * k}h${-10 * k}z" fill="#6b4a33"/><ellipse cx="${X}" cy="${b - 92 * k}" rx="${40 * k}" ry="${50 * k}" fill="#3f7f45"/><path d="M${X - 40 * k} ${b - 92 * k}a${40 * k} ${50 * k} 0 0 1 ${50 * k} ${-48 * k}q${-32 * k} ${30 * k} ${-12 * k} ${92 * k}a${40 * k} ${50 * k} 0 0 1 ${-38 * k} ${-44 * k}z" fill="#5fa557"/>`; }
  for (let i = 0; i < H.Fireplaces; i++) { const X = x + W * (.2 + .26 * i); s += `<path d="M${X} ${top - 78}h26v80h-26z" fill="#9c5a41"/><path d="M${X + 17} ${top - 78}h9v80h-9z" fill="#7d4530"/><path d="M${X - 3} ${top - 84}h32v8h-32z" fill="#d9d5ca"/>`; }
  s += `<path d="M${x} ${top}h${W}v${h}h${-W}z" fill="${wall[0]}"/><path d="M${x + W - 26} ${top}h26v${h}h-26z" fill="${wall[1]}"/><path d="M${x} ${top}h${W}v10h${-W}z" fill="#0002"/><path d="M${x - 16} ${top + 3}L${x + 34} ${top - 58}H${x + W - 34}L${x + W + 16} ${top + 3}z" fill="${roof[0]}"/><path d="M${x + W - 74} ${top - 58}h40l50 61h-46z" fill="${roof[1]}"/>`;
  if (H['Total Bsmt SF'] > 0) s += `<path d="M${x} ${ground - 7}h${W}v7h${-W}z" fill="#a9a498"/>`;
  if (cars) { const X = x + W; s += `<path d="M${X} ${ground - 72}h${G}v72h${-G}z" fill="${wall[0]}"/><path d="M${X} ${ground - 72}h${G}v8h${-G}z" fill="#0002"/><path d="M${X} ${ground - 70}L${X + 14} ${ground - 104}H${X + G - 14}L${X + G + 12} ${ground - 70}z" fill="${roof[0]}"/><path d="M${X + 6} ${ground}h${G - 12}l24 44h${-G - 12}z" fill="#cfcabf"/>`; for (let i = 0; i < cars; i++) s += `<path d="M${X + 8 + i * 62} ${ground - 50}h46v50h-46z" fill="#fff"/><path d="M${X + 8 + i * 62} ${ground - 38}h46m-46 13h46m-46 12h46" stroke="#c9d1d6" stroke-width="2"/>`; }
  s += (two ? row(top + 24, false) : '') + row(ground - 62, true);
  $('house').innerHTML = s;
}

/* ---------- showing the answer ---------- */
function draw(skip) {
  const { price, parts } = predict(H);
  $('price').textContent = usd(Math.round(price / 100) * 100);
  const off = Math.abs(price / real.sold - 1) * 100;
  $('real').textContent = edited ? `Your version. The real house sold for ${usd(real.sold)}; the model first said ${usd(Math.round(real.check / 100) * 100)}.`
    : `A real house in ${HOODS[H.Neighborhood] || H.Neighborhood}, sold in ${H['Yr Sold']} for ${usd(real.sold)}. The estimate is off by ${off < 1 ? 'less than 1' : Math.round(off)}%.`;
  const rows = Object.entries(parts).map(([g, v]) => [g, Math.expm1(v) * 100]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])), m = Math.max(25, ...rows.map(r => Math.abs(r[1])));
  $('why').innerHTML = rows.map(([g, v]) => { const w = Math.abs(v) / m * 50; return `<div>${g}<span><i class="${v < 0 ? 'd' : ''}" style="width:${w}%;left:${v < 0 ? 50 - w : 50}%"></i></span><b>${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(Math.abs(v) < 10 ? 1 : 0)}%</b></div>`; }).join('');
  sync(skip); house();
}
function load(i) { real = M.houses[i]; H = Object.fromEntries(M.columns.map((c, j) => [c, real.row[j]])); edited = false; draw(); }
$('next').onclick = () => load(at = (at + 1) % M.houses.length);

/* ---------- test results ---------- */
const S = M.stats, pc = v => (v * 100).toFixed(1).replace('.0', '') + '%';
$('s1').textContent = pc(S.medianOff); $('s2').textContent = usd(Math.round(S.baselineMae / 100) * 100); $('s3').textContent = usd(Math.round(S.mae / 100) * 100);
$('nums').innerHTML = [[Math.round(S.within10 * 100) + '%', 'of estimates within 10% of the real price'], [usd(S.mae), 'average error'], [S.r2.toFixed(2), 'R² in dollars']].map(n => `<div><b>${n[0]}</b><span>${n[1]}</span></div>`).join('');
$('big').textContent = `R² rises to ${S.r2Usual.toFixed(2)} without the ${S.big === 1 ? 'one house' : S.big + ' houses'} over 4,000 square feet, a size the model never trained on. It is the dot at the top edge.`;
function chart() {
  const c = $('chart'), w = c.clientWidth, h = c.clientHeight, L = 46, B = 26, max = 650, X = v => L + v / max * (w - L - 8), Y = v => h - B - v / max * (h - B - 8);
  let s = ''; for (let v = 0; v <= 600; v += 200) s += `<path d="M${L} ${Y(v)}H${w}" stroke="var(--rule)"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v ? '$' + v + 'k' : '0'}</text>${v ? `<text x="${X(v)}" y="${h - 8}" text-anchor="middle">$${v}k</text>` : ''}`;
  s += `<path d="M${X(0)} ${Y(0)}L${X(max)} ${Y(max)}" stroke="var(--ink)" stroke-width="1.5"/>`;
  s += M.pairs.map(([a, p]) => `<circle cx="${X(a).toFixed(1)}" cy="${Y(Math.min(p, max)).toFixed(1)}" r="3" fill="var(--barn)" fill-opacity=".45"/>`).join('');
  c.innerHTML = s + `<text x="${w - 6}" y="${h - B - 8}" text-anchor="end">Real price</text><text x="${L + 8}" y="16">Estimate</text>`;
}
const ro = new ResizeObserver(chart); ro.observe($('chart'));
load(0);
window.check = () => Math.max(...M.houses.map(x => Math.abs(predict(Object.fromEntries(M.columns.map((c, j) => [c, x.row[j]]))).price - x.check)));
}
