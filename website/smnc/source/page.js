'use strict';

const el = id => document.getElementById(id);
const values = id => Number(el(id).value);
const letters = ['A', 'B', 'C', 'D'];
const ink = '#284f97', warm = '#a4652c';
const state = {scene: 0, bridge: true, returning: false, focus: 'order', count: 'all', budget: 4, temperature: 0.1, space: 'product', length: 8};
const sceneNames = ['How many walks reach D?', 'Can A reach D?', 'Which route has the strongest gates?', 'How do competing routes contribute?', 'Why normalize long cycles?'];
let playback;

// Rows are sources. Each edge also carries its gate for the weighted illustration.
const baseEdges = [
  [0, 1, .8, 'M47 87L139 36', 89, 50], [1, 3, .9, 'M170 36L263 87', 219, 50],
  [0, 2, .6, 'M47 104L139 154', 89, 145], [2, 3, .5, 'M170 154L263 104', 219, 145],
];
function visibleEdges() {
  const edges = baseEdges.slice();
  if (state.bridge) edges.push([1, 2, .7, 'M155 46V143', 170, 100]);
  if (state.scene === 1 && state.returning) edges.push([3, 0, 1, 'M263 96Q155 85 49 96']);
  return edges;
}
function adjacency(weighted = false) {
  const matrix = letters.map(() => letters.map(() => 0));
  for (const [i, j, gate] of visibleEdges()) matrix[i][j] = weighted ? gate : 1;
  return matrix;
}
function product(left, right, strongest = false) {
  return left.map(row => row.map((_, j) => {
    const terms = row.map((v, k) => v * right[k][j]);
    return strongest ? Math.max(...terms) : terms.reduce((a, b) => a + b, 0);
  }));
}
function combine(a, b, strongest = false) {
  return a.map((row, i) => row.map((v, j) => strongest ? Math.max(v, b[i][j]) : v + b[i][j]));
}
function walks(base, budget, cumulative, strongest = false) {
  let power = base, total = base;
  for (let hop = 2; hop <= budget; hop++) {
    power = product(power, base, strongest);
    total = combine(total, power, strongest);
  }
  return cumulative ? total : power;
}
function softExample(gates, budget, tau) {
  // With H = exp(U / tau), the ideal soft dyadic update is H + H².
  // These powers are safe for this small illustration and its temperature choices.
  const transformed = gates.map(row => row.map(v => v ** (1 / tau)));
  let scan = transformed;
  for (let cap = 1; cap < budget; cap *= 2) scan = combine(scan, product(scan, scan));
  return {
    explicit: walks(transformed, budget, true)[0][3] ** tau,
    dyadic: scan[0][3] ** tau,
    hard: walks(gates, budget, true, true)[0][3]
  };
}

function arrowDefs() {
  return [ink, warm].map((color, n) =>
    '<marker id="tip'+n+'" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="'+color+'"/></marker>').join('');
}
function edge(path, color, animate = false) {
  const base = '<path d="'+path+'" stroke="'+color+'" stroke-width="2" fill="none" marker-end="url(#tip'+(color===warm?1:0)+')"/>';
  return base + (animate ? '<path class="flow" d="'+path+'" fill="none" stroke="#96b3ec" stroke-width="2"/>' : '');
}
function node(x,y,label,r=16) {
  return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="#fbfdff" stroke="'+ink+'" stroke-width="1.6"/>'+
    (label ? '<text x="'+x+'" y="'+(y+5)+'" fill="#183873" text-anchor="middle" font-size="16" font-family="Georgia,serif">'+label+'</text>' : '');
}
function diamond() {
  const weighted = state.scene === 2 || state.scene === 3;
  const paths = visibleEdges().map(([i, j, g, path, x, y]) => {
    const color = i === 3 ? warm : ink;
    const active = !weighted || state.scene === 3 || (i === 0 && j === 1) || (i === 1 && j === 3);
    const label = weighted ? '<text x="'+x+'" y="'+y+'" fill="'+ink+'" font-family="Georgia,serif" font-size="15" text-anchor="middle" stroke="#f2f6fc" stroke-width="3" paint-order="stroke">'+g.toFixed(1)+'</text>' : '';
    return '<g opacity="'+(active ? 1 : .6)+'">'+edge(path, color, active)+label+'</g>';
  }).join('');
  return paths + [[31,96,'A'],[155,28,'B'],[155,162,'C'],[280,96,'D']].map(p=>node(...p)).join('');
}
function ring(length) {
  const positions = Array.from({length},(_,i)=>{
    const angle = -Math.PI/2 + 2*Math.PI*i/length;
    return [154+103*Math.cos(angle), 93+72*Math.sin(angle)];
  });
  const radius = length > 8 ? 5 : 8;
  const arcs = positions.map(([x,y],i)=>{
    const [u,v]=positions[(i+1)%length], dx=u-x, dy=v-y, dist=Math.hypot(dx,dy);
    if(length===2) return edge(i===0?'M164 22Q287 94 163 162':'M144 164Q20 94 144 23',i===1?warm:ink,true);
    return edge('M'+(x+(radius+1)*dx/dist)+' '+(y+(radius+1)*dy/dist)+'L'+(u-(radius+3)*dx/dist)+' '+(v-(radius+3)*dy/dist),i===length-1?warm:ink,true);
  });
  return arcs.join('')+positions.map(([x,y])=>node(x,y,'',radius)).join('')+
    '<text x="154" y="91" text-anchor="middle" font-family="Georgia,serif" fill="#193764" font-size="23">'+length+' edges</text>'+
    '<text x="154" y="111" text-anchor="middle" fill="#52627a" font-family="Arial,sans-serif" font-size="12">equal weight 0.8</text>';
}
function matrixTable(mat, iFocus, jFocus) {
  const heading='<thead><tr><th></th>'+letters.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead>';
  const rows=mat.map((row,i)=>'<tr><th scope="row">'+letters[i]+'</th>'+row.map((v,j)=>{
    const active = i===iFocus && j===jFocus;
    const cls=active?'hit':(state.scene===1 && i===j && v?'cyc':'');
    return '<td class="'+cls+'" title="'+letters[i]+' to '+letters[j]+'">'+v+'</td>';
  }).join('')+'</tr>').join('');
  el('matrix').innerHTML=heading+'<tbody>'+rows+'</tbody>';
}
function metricTable(rows) {
  el('matrix').innerHTML='<tbody class="stats">'+rows.map(([key,val])=>'<tr><th scope="row">'+key+'</th><td>'+val+'</td></tr>').join('')+'</tbody>';
}
function choice(name, label, options, selected) {
  return '<label>'+label+' <select data-choice="'+name+'">'+options.map(([v,t])=>'<option value="'+v+'"'+(String(selected)===String(v)?' selected':'')+'>'+t+'</option>').join('')+'</select></label>';
}
function fmt(x) {return x!==0 && Math.abs(x)<.001 ? x.toExponential(2) : x.toFixed(3);}
function renderFigure(refreshControls=true) {
  const {scene, bridge, budget, returning, focus, length, temperature} = state;
  const b = adjacency(), g = adjacency(true);
  const bridgeControl = '<label><input type="checkbox" data-choice="bridge" '+(bridge?'checked':'')+'> B → C</label>';
  const budgetControl = choice('budget','Maximum edges per walk',[1, 2, 4].map(x=>[x,x]),budget);
  let eq, copy, controls, label;
  el('network').innerHTML = '<defs>'+arrowDefs()+'</defs>'+(scene === 4 ? ring(length) : diamond());
  el('network').setAttribute('aria-label',scene === 4 ? 'Directed cycle of '+length+' equal gates' : 'A connects to B and C, both connect to D'+(bridge?', with B to C':'')+(scene === 1 && returning?', with a return edge D to A':''));
  el('figure-title').textContent = sceneNames[scene];
  if (scene === 0) {
    const cumulative = state.count === 'all';
    const hops = cumulative ? 4 : Number(state.count);
    const counts = walks(b, hops, cumulative);
    el('matrix-name').textContent = cumulative ? 'B + B² + B³ + B⁴' : ['','B','B²','B³'][hops];
    matrixTable(counts, 0, 3);
    eq = cumulative ? 'W[A, D] = 0 + 2 + '+Number(bridge)+' + 0 = '+counts[0][3] : 'Exactly '+hops+' hop'+(hops === 1 ? '' : 's')+' from A to D: '+counts[0][3];
    copy = 'The matrix B records direct edges. W sums walk counts over lengths 1–4. Two A-to-D walks take exactly two edges.'+(bridge ? ' B → C adds one three-edge walk.' : ' Add B → C for a three-edge walk.');
    controls = choice('count','Walk length',[['all','1–4 hops'],['1','exactly 1'],['2','exactly 2'],['3','exactly 3']],state.count)+bridgeControl;
    label = 'Binary walk counts';
  } else if (scene === 1) {
    const reach = walks(b, budget, true, true), j = focus === 'order' ? 3 : 0;
    el('figure-title').textContent = j ? 'Can A reach D?' : 'Can A return to itself?';
    el('matrix-name').textContent = 'R (≤ '+budget+' hops)';
    matrixTable(reach, 0, j);
    eq = 'R[A, '+letters[j]+'] = '+reach[0][j]+'   ·   '+(reach[0][j] ? (j ? 'reachable' : 'cycle detected') : 'no walk within budget');
    copy = 'R marks reachable pairs within the selected length limit. '+(returning ? 'D → A closes a three-edge walk. Select four edges to see the return on the diagonal.' : (bridge ? 'B precedes C. Switch off their edge to make them incomparable.' : 'B and C are incomparable. Either may come first in a topological ordering.'));
    controls = budgetControl+choice('focus','Read',[['order','A → D'],['cycle','A → A']],focus)+bridgeControl+'<label><input type="checkbox" data-choice="returning" '+(returning?'checked':'')+'> D → A</label>';
    label = 'Boolean reachability within the selected hop budget';
  } else if (scene === 2) {
    const score = walks(g, 4, true, true);
    const log = state.space === 'log';
    matrixTable(score.map(row=>row.map(v=>log ? (v ? Math.log(v).toFixed(2) : '−∞') : (v ? v.toFixed(2) : '0'))),0,3);
    el('matrix-name').textContent = log ? 'Max-plus' : 'Max-product';
    eq = log ? 'log 0.8 + log 0.9 = log 0.72 ≈ −0.329' : 'A → B → D wins with 0.8 × 0.9 = 0.72';
    copy = 'Gate products for A → D are 0.72 via B, 0.30 via C'+(bridge ? ', and 0.28 via B then C.' : '.')+' Taking logs preserves their ranking.';
    controls = choice('space','Algebra',[['product','Max-product'],['log','Log-space max-plus']],state.space)+bridgeControl;
    label = 'Strongest weighted walk scores';
  } else if (scene === 3) {
    const scores = softExample(g, budget, temperature);
    el('matrix-name').textContent = 'A → D scores';
    metricTable([['Hard max',fmt(scores.hard)],['Explicit',fmt(scores.explicit)],['Dyadic',fmt(scores.dyadic)]]);
    eq = 'Soft max = τ log ∑ᵣ exp(xᵣ / τ)';
    copy = 'Each xᵣ is a candidate log-score. The table exponentiates the scores. Explicit includes each walk once. Dyadic merges each state with its square. Lower the temperature τ to approach the strongest route.';
    controls = budgetControl+choice('temperature','Temperature τ',[[1,'1'],[.5,'0.5'],[.1,'0.1']],temperature)+bridgeControl;
    label = 'Hard, explicitly summed, and ideal dyadic weighted walk scores after exponentiation';
  } else {
    const logSum = length*Math.log(.8), singleCircuit = .8 ** (2*length);
    el('matrix-name').textContent = 'Isolated cycle';
    metricTable([['Gate product',fmt(.8**length)],['DAGMA h₁',fmt(-Math.log1p(-singleCircuit))],['Raw log U',fmt(logSum)],['U / budget',fmt(logSum/length)]]);
    eq = 'Ũ = (L log 0.8) / L = log 0.8';
    copy = 'The ring has L edges, each of weight 0.8. At barrier parameter s = 1, DAGMA gives h₁ = −log(1 − 0.8²ᴸ). The raw hard-closure log-score U uses gates of 0.8. With normalization exponent γ = 1 and a limit of L edges, its normalized score is Ũ = U/L.';
    controls = choice('length','Cycle length',[2,4,8,16,32].map(x=>[x,x]),length);
    label = 'Equal-edge analytical example of product attenuation and scale normalization';
  }
  el('equation').textContent = eq;
  el('figure-copy').textContent = copy;
  el('matrix').setAttribute('aria-label',label);
  if(refreshControls) el('fig-options').innerHTML=controls;
  document.querySelectorAll('[data-scene]').forEach(btn=>btn.setAttribute('aria-pressed',String(Number(btn.dataset.scene)===scene)));
}
function stop() {
  clearInterval(playback);playback=null;el('play').textContent='▷ Play';el('play').setAttribute('aria-pressed','false');
}
document.querySelectorAll('[data-scene]').forEach(btn=>btn.onclick=()=>{stop();state.scene=Number(btn.dataset.scene);renderFigure();});
el('fig-options').onchange=event=>{
  const input=event.target,key=input.dataset.choice;
  if(!key)return;
  stop();
  if(key==='returning' || key==='bridge') state[key]=input.checked;
  else if(['focus','count','space'].includes(key)) state[key]=input.value;
  else state[key]=Number(input.value);
  renderFigure(false);
};
el('play').onclick=()=>{
  if(playback){stop();return;}
  if(state.scene===sceneNames.length-1)state.scene=0;
  renderFigure();el('play').textContent='Ⅱ Pause';el('play').setAttribute('aria-pressed','true');
  playback=setInterval(()=>{if(state.scene===sceneNames.length-1){stop();return;}state.scene++;renderFigure();},4800);
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});

function modelValues() {
  const g=1/(1+Math.exp(-values('z'))), w=2*Math.tanh(values('m'));
  el('linear-values').textContent='G = '+fmt(g)+'     ·     Wf = '+fmt(w)+'     ·     A = '+fmt(g*w);
  const a=Math.hypot(values('h1'),values('h2'));
  el('nonlinear-values').textContent='θ₁ = '+values('h1').toFixed(1)+'     ·     θ₂ = '+values('h2').toFixed(1)+'     ·     a = '+fmt(a)+'     ·     G = '+fmt(a/(a+.5));
}
document.querySelectorAll('[data-model]').forEach(btn=>btn.onclick=()=>{
  document.querySelectorAll('[data-model]').forEach(x=>{
    x.setAttribute('aria-pressed',String(x===btn));
    el(x.dataset.model+'-panel').hidden=x!==btn;
  });
});
['z','m','h1','h2'].forEach(id=>el(id).oninput=modelValues);

function replay() {
  const n=values('iteration');
  const names={logdet_only:'Log-det',joint_gamma0_same:'Log-det + raw closure',joint_gamma1_same:'Log-det + normalized closure'};
  el('iteration-value').textContent=probe.logdet_only[n][0]+' / 500';
  el('trajectory-rows').innerHTML=Object.entries(names).map(([id,title])=>{
    const [,closing,path]=probe[id][n];
    return '<tr><td>'+title+'</td><td>'+closing.toFixed(4)+'</td><td>'+path.toFixed(4)+'</td></tr>';
  }).join('');
}
function benchmark(model) {
  const pair=(r,i)=>r[i].toFixed(2)+' ± '+r[i+1].toFixed(2);
  el('bench-caption').textContent=(model==='linear'?'Linear · bounded weights and gates':'Nonlinear · induced structure')+' · directed F1 and dSHD';
  el('bench').innerHTML=results[model].map(r=>'<tr><th scope="row">'+r[0]+'</th>'+[1,3,5,7].map(i=>'<td>'+pair(r,i)+'</td>').join('')+'</tr>').join('');
  document.querySelectorAll('[data-result]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.result===model)));
}
document.querySelectorAll('[data-result]').forEach(btn=>btn.onclick=()=>benchmark(btn.dataset.result));
el('iteration').oninput=replay;
renderFigure();modelValues();replay();benchmark('linear');
