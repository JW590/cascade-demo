'use strict';

// Results: saved steady-state comparisons exported beside the runs (runs.js).
// The page reads them as recorded; it never reprices or extrapolates a point.
const resultSeries = [
  {id:'4x4', label:'CASCADE 4×4 · TP4 / PP4', color:'#2a78d6'},
  {id:'6x6', label:'CASCADE 6×6 · TP9 / PP4', color:'#eb6834'},
  {id:'paper', label:'CAL Fig. 5 reading (4×4)', color:'#1baf7a', dashed:true}
];
const ms = x => x===null||x===undefined ? '—' : (x*1e3).toFixed(3);
const ratio = x => x===null||x===undefined ? '—' : x.toFixed(2)+'×';

function resultPoint(results,array,batch,context){
  return results.rows.find(r=>r.array===array&&r.batch===batch&&r.context_tokens===context);
}
function resultValue(results,series,batch,context){
  if(series.id==='paper'){
    const row=results.rows.find(r=>r.array===results.paper_array&&r.batch===batch&&r.context_tokens===context);
    return row?.paper_speedup??null;
  }
  return resultPoint(results,series.id,batch,context)?.speedup??null;
}

function resultsChart(results,arrays,batches){
  const series=resultSeries.filter(s=>s.id==='paper'?batches.some(b=>resultValue(results,s,b,50000)!==null):arrays.includes(s.id));
  const values=series.flatMap(s=>batches.map(b=>resultValue(results,s,b,50000))).filter(v=>v!==null);
  const width=760,height=330,left=56,right=150,top=18,bottom=46,plotW=width-left-right,plotH=height-top-bottom;
  const ymax=Math.max(1.5,Math.ceil(Math.max(...values)*1.1/.5)*.5);
  const x=i=>left+(batches.length===1?plotW/2:i*plotW/(batches.length-1)),y=v=>top+plotH*(1-v/ymax);
  let svg=`<title>Steady-state speedup over one Rubin GPU versus batch, 50K past tokens</title>`;
  for(let v=0;v<=ymax+1e-9;v+=.5){
    svg+=`<line x1="${left}" x2="${left+plotW}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e9e5" stroke-width="1"/><text class="axis-label" x="${left-8}" y="${y(v)+4}" text-anchor="end">${v.toFixed(1)}×</text>`;
  }
  svg+=`<line x1="${left}" x2="${left+plotW}" y1="${y(1)}" y2="${y(1)}" stroke="#7d8f88" stroke-width="1.5" stroke-dasharray="5 4"/><text class="axis-label" x="${left+plotW-4}" y="${y(1)+16}" text-anchor="end">GPU parity (1×)</text>`;
  batches.forEach((b,i)=>{svg+=`<text class="axis-label" x="${x(i)}" y="${top+plotH+20}" text-anchor="middle">${b}</text>`;});
  svg+=`<text class="axis-title" x="${left+plotW/2}" y="${height-6}" text-anchor="middle">Batch (50K past tokens)</text>`;
  const ends=[];
  series.forEach(s=>{
    const points=batches.map((b,i)=>({b,i,v:resultValue(results,s,b,50000)})).filter(p=>p.v!==null);
    if(!points.length)return;
    svg+=`<path d="${points.map((p,k)=>`${k?'L':'M'}${x(p.i)} ${y(p.v)}`).join(' ')}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" ${s.dashed?'stroke-dasharray="6 4"':''}/>`;
    points.forEach(p=>{
      svg+=`<circle cx="${x(p.i)}" cy="${y(p.v)}" r="4.5" fill="${s.dashed?'#fff':s.color}" stroke="${s.dashed?s.color:'#fff'}" stroke-width="2"/>`;
      svg+=`<circle class="result-hit" data-series="${s.id}" data-batch="${p.b}" cx="${x(p.i)}" cy="${y(p.v)}" r="13" fill="transparent" tabindex="0" role="img" aria-label="${esc(s.label)}, batch ${p.b}: ${ratio(p.v)}"/>`;
    });
    const last=points.at(-1);ends.push({s,x:x(last.i),y:y(last.v)});
  });
  // Direct labels at line ends; nudge apart so none overlap.
  ends.sort((a,b)=>a.y-b.y).forEach((e,i,all)=>{if(i&&e.y-all[i-1].y<15)e.y=all[i-1].y+15;});
  ends.forEach(e=>{svg+=`<text class="series-label" x="${e.x+12}" y="${e.y+4}">${esc(e.s.label.replace('CASCADE ','').replace(' (4×4)',''))}</text>`;});
  const legend=series.map(s=>`<span><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="${s.color}" stroke-width="2" ${s.dashed?'stroke-dasharray="6 4"':''}/><circle cx="13" cy="5" r="3.5" fill="${s.dashed?'#fff':s.color}" stroke="${s.color}" stroke-width="1.5"/></svg>${esc(s.label)}</span>`).join('');
  return `<figure class="results-chart"><div class="results-legend">${legend}</div><div class="chart-frame"><svg id="results-svg" viewBox="0 0 ${width} ${height}" role="group" aria-label="Steady-state speedup over one GPU versus batch">${svg}</svg><div id="results-tooltip" class="results-tooltip" hidden></div></div></figure>`;
}

function resultsTable(results,arrays,points,context){
  const head=`<tr><th>${context?'Past tokens':'Batch'}</th><th>GPU (ms)</th>${arrays.map(a=>`<th>${a.replace('x','×')} step (ms)</th><th>${a.replace('x','×')} period (ms)</th><th>${a.replace('x','×')} speedup</th>`).join('')}<th>CAL ${results.paper_array.replace('x','×')} speedup</th>${arrays.map(a=>`<th>${a.replace('x','×')} tokens/J</th>`).join('')}<th>GPU tokens/J</th></tr>`;
  const body=points.map(([batch,ctx])=>{
    const rows=arrays.map(a=>resultPoint(results,a,batch,ctx)),any=rows.find(Boolean);
    const paper=results.rows.find(r=>r.array===results.paper_array&&r.batch===batch&&r.context_tokens===ctx);
    const gpu=any?(any.gpu_latency_s===null?'OOM':ms(any.gpu_latency_s)):'—';
    const cells=rows.map(r=>r?`<td>${ms(r.step_latency_s)}</td><td>${ms(r.period_s)}</td><td><strong>${r.speedup===null?'GPU OOM':ratio(r.speedup)}</strong></td>`:'<td>—</td><td>—</td><td>—</td>').join('');
    const cal=paper?.paper_rubin_oom?'Rubin OOM':ratio(paper?.paper_speedup);
    const energy=rows.map(r=>`<td>${r?r.cascade_tokens_per_joule.toFixed(2):'—'}</td>`).join('');
    return `<tr><td>${context?num(ctx):batch}</td><td>${gpu}</td>${cells}<td>${cal}</td>${energy}<td>${any?.gpu_tokens_per_joule?any.gpu_tokens_per_joule.toFixed(2):'—'}</td></tr>`;
  }).join('');
  return `<div class="results-table-wrap"><table class="results-table"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}

function singleDeviceSection(results){
  const arrays=resultSeries.map(s=>s.id).filter(id=>results.rows.some(r=>r.array===id));
  const batches=[...new Set(results.rows.filter(r=>r.context_tokens===50000).map(r=>r.batch))].sort((a,b)=>a-b);
  const contexts=[...new Set(results.rows.filter(r=>r.batch===32).map(r=>r.context_tokens))].sort((a,b)=>a-b);
  return `<p class="eyebrow">CAL FIG. 5(A)–(D)</p><h2>Steady-state throughput versus one ${esc(results.gpu.replace(/^./,c=>c.toUpperCase()))} GPU</h2>
    <p class="results-lede">GPT-OSS-120B-BF16 decode, BF16 weights and KV on both sides (evaluation specification 2026-11-02). Speedup = GPU step latency / CASCADE steady-state period.</p>
    ${resultsChart(results,arrays,batches)}
    <h3>Batch sweep · 50K past tokens</h3>${resultsTable(results,arrays,batches.map(b=>[b,50000]),false)}
    ${contexts.length?`<h3>Context sweep · batch 32</h3>${resultsTable(results,arrays,contexts.map(c=>[32,c]),true)}`:''}`;
}

function wireSingleDevice(results){
  const tooltip=$('results-tooltip');if(!tooltip)return;
  const frame=tooltip.parentElement,arrays=resultSeries.map(s=>s.id).filter(id=>results.rows.some(r=>r.array===id));
  const show=el=>{
    const s=resultSeries.find(x=>x.id===el.dataset.series),batch=+el.dataset.batch;
    const row=s.id==='paper'?null:resultPoint(results,s.id,batch,50000),gpu=(row||resultPoint(results,arrays[0],batch,50000))?.gpu_latency_s;
    tooltip.innerHTML=`<strong>${esc(s.label)}</strong><br>Batch ${batch} · ${ratio(resultValue(results,s,batch,50000))}`+
      (row?`<br>Period ${ms(row.period_s)} ms · GPU ${ms(gpu)} ms<br>Step latency ${ms(row.step_latency_s)} ms`:'<br>Read from the paper figure');
    placeTooltip(tooltip,frame,el,18);
  };
  frame.querySelectorAll('.result-hit').forEach(el=>hover(el,show,tooltip));
}

function placeTooltip(tooltip,frame,el,offset){
  const box=el.getBoundingClientRect(),outer=frame.getBoundingClientRect();
  tooltip.hidden=false;
  tooltip.style.left=Math.max(0,Math.min(box.left-outer.left+(offset??box.width/2),outer.width-tooltip.offsetWidth-4))+'px';
  tooltip.style.top=Math.max(0,box.top-outer.top-tooltip.offsetHeight-6)+'px';
}
function hover(el,show,tooltip){
  el.onmouseenter=()=>show(el);el.onfocus=()=>show(el);
  el.onmouseleave=()=>{tooltip.hidden=true;};el.onblur=()=>{tooltip.hidden=true;};
}

// Specification sweeps (5.1(a)): both CASCADE mappings of one package against one GPU, per model,
// from sweep_mappings exports (runs.js model_sweeps). Values are as recorded.
const sweepSeries = [{id:'tp',color:'#2a78d6'},{id:'2d',color:'#eb6834'}];
const modelNames = {'qwen3-30b-a3b':'Qwen3-30B-A3B','glm-4.5-air':'GLM-4.5-Air','gpt-oss-120b':'GPT-OSS-120B'};
const modelName = m => modelNames[m]||m;
const gpuName = g => g.replace(/^./,c=>c.toUpperCase());
const sweepLabel = (sweep,id) => {const m=sweep.mappings[id];return m.pp>1?`${m.label} · TP${m.tp} / PP${m.pp}`:`${m.label}${m.tp}`;};
const tps = x => x===null||x===undefined ? '—' : num(Math.round(x));
const tpj = x => x===null||x===undefined ? '—' : x.toFixed(2);

function sweepPanels(sweep){
  const cells=sweep.cells;
  return [
    {kind:'batch',title:`Batch sweep · ${kTokens(sweep.batch_context)} past tokens`,axis:'Batch',
     cells:cells.filter(c=>c.sweeps.includes('batch')).sort((a,b)=>a.batch-b.batch),tick:c=>`${c.batch}`},
    {kind:'context',title:`Context sweep · batch ${sweep.context_batch}`,axis:'Past tokens',
     cells:cells.filter(c=>c.sweeps.includes('context')).sort((a,b)=>a.context_tokens-b.context_tokens),tick:c=>kTokens(c.context_tokens)}
  ].filter(p=>p.cells.length);
}

function sweepChart(sweep,index){
  const panels=sweepPanels(sweep),gpu=gpuName(sweep.gpu);
  const values=panels.flatMap(p=>p.cells.flatMap(c=>sweepSeries.map(s=>c[s.id].speedup))).filter(v=>v!==null&&v!==undefined);
  const width=980,left=48,gap=40,top=30,bottom=50,plotH=250,height=top+plotH+bottom;
  const panelW=(width-left-gap*(panels.length-1)-12)/panels.length;
  const ymax=Math.max(1.5,Math.ceil(Math.max(1,...values)*1.1/.5)*.5),y=v=>top+plotH*(1-v/ymax);
  let svg=`<title>${esc(modelName(sweep.model))}: steady-state speedup over one ${esc(gpu)} GPU</title>`;
  for(let v=0;v<=ymax+1e-9;v+=.5)svg+=`<text class="axis-label" x="${left-8}" y="${y(v)+4}" text-anchor="end">${v.toFixed(1)}×</text>`;
  panels.forEach((panel,pi)=>{
    const x0=left+pi*(panelW+gap),n=panel.cells.length,x=i=>x0+(n===1?panelW/2:18+i*(panelW-36)/(n-1));
    for(let v=0;v<=ymax+1e-9;v+=.5)svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e9e5"/>`;
    svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(1)}" y2="${y(1)}" stroke="#7d8f88" stroke-width="1.5" stroke-dasharray="5 4"/>`;
    // Below the parity line at the right end, away from the first points of each series.
    if(pi===panels.length-1)svg+=`<text class="axis-label" x="${x0+panelW-4}" y="${y(1)+16}" text-anchor="end">${esc(gpu)} parity (1×)</text>`;
    svg+=`<text class="axis-title" x="${x0+panelW/2}" y="${top-12}" text-anchor="middle">${esc(panel.title)}</text>`;
    svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(0)}" y2="${y(0)}" stroke="#7d8f88"/>`;
    panel.cells.forEach((c,i)=>{
      svg+=`<text class="axis-label" x="${x(i)}" y="${top+plotH+18}" text-anchor="middle">${esc(panel.tick(c))}</text>`;
      // An edge cell's label grows inward so it stays inside its panel.
      const anchor=n>1&&i===n-1?'end':n>1&&i===0?'start':'middle',dx=anchor==='end'?6:anchor==='start'?-6:0;
      if(c.gpu.status!=='ok')svg+=`<text class="axis-label" x="${x(i)+dx}" y="${y(0)-8}" text-anchor="${anchor}">${esc(gpu)} ${esc(c.gpu.status)}</text>`;
    });
    sweepSeries.forEach(s=>{
      const points=panel.cells.map((c,i)=>({c,i,v:c[s.id].speedup})).filter(p=>p.v!==null&&p.v!==undefined);
      // Break the line across a GPU OOM cell: there is no speedup to draw there.
      let d='',prev=null;
      points.forEach(p=>{d+=`${prev!==null&&p.i===prev+1?'L':'M'}${x(p.i)} ${y(p.v)}`;prev=p.i;});
      if(d)svg+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`;
      points.forEach(p=>{
        const dse=(p.c.dse||'').toLowerCase()===s.id;
        if(dse)svg+=`<circle cx="${x(p.i)}" cy="${y(p.v)}" r="8.5" fill="none" stroke="${s.color}" stroke-width="1.5"/>`;
        svg+=`<circle cx="${x(p.i)}" cy="${y(p.v)}" r="4.5" fill="${s.color}" stroke="#fff" stroke-width="2"/>`;
        svg+=`<circle class="result-hit" data-panel="${pi}" data-index="${p.i}" data-series="${s.id}" cx="${x(p.i)}" cy="${y(p.v)}" r="13" fill="transparent" tabindex="0" role="img" aria-label="${esc(sweepLabel(sweep,s.id))}, ${esc(panel.axis)} ${esc(panel.tick(p.c))}: ${ratio(p.v)}"/>`;
      });
    });
  });
  const legend=sweepSeries.map(s=>`<span><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="${s.color}" stroke-width="2"/><circle cx="13" cy="5" r="3.5" fill="${s.color}"/></svg>${esc(sweepLabel(sweep,s.id))}</span>`).join('')+
    `<span><svg width="18" height="18" aria-hidden="true"><circle cx="9" cy="9" r="7" fill="none" stroke="#7d8f88" stroke-width="1.5"/></svg>DSE selection</span>`;
  return `<figure class="results-chart"><div class="results-legend">${legend}</div><div class="chart-frame"><svg class="sweep-svg" id="sweep-svg-${index}" viewBox="0 0 ${width} ${height}" role="group" aria-label="${esc(modelName(sweep.model))} speedup over one ${esc(gpu)} GPU">${svg}</svg><div id="sweep-tooltip-${index}" class="results-tooltip" hidden></div></div><figcaption>Speedup = ${esc(gpu)} step latency / CASCADE steady-state period. Ringed points are the specification's DSE selection; ${esc(gpu)} OOM: no speedup.</figcaption></figure>`;
}

function sweepTable(sweep,panel){
  const gpu=gpuName(sweep.gpu),tp=sweepLabel(sweep,'tp'),twoD=sweepLabel(sweep,'2d');
  const head=`<tr><th>${esc(panel.axis)}</th><th>DSE</th><th>Faster</th><th>${esc(tp)} (ms)</th><th>2D step (ms)</th><th>2D period (ms)</th><th>${esc(gpu)} (ms)</th><th>Faster tokens/s</th><th>${esc(gpu)} tokens/s</th><th>${esc(tp)} speedup</th><th>2D speedup</th><th>Faster tokens/J</th><th>${esc(gpu)} tokens/J</th></tr>`;
  const body=panel.cells.map(c=>{
    const best=c.best?c[c.best]:null,ok=c.gpu.status==='ok';
    const faster=c.best?`${esc(sweep.mappings[c.best].label)}${c.dse_agrees===false?' <span title="differs from the DSE selection">(≠ DSE)</span>':''}`:'—';
    const speed=v=>ok?`<strong>${ratio(v)}</strong>`:esc(`${gpu} ${c.gpu.status}`);
    return `<tr><td>${esc(panel.tick(c))}</td><td>${esc(c.dse||'—')}</td><td>${faster}</td><td>${ms(c.tp.period_s)}</td><td>${ms(c['2d'].latency_s)}</td><td>${ms(c['2d'].period_s)}</td><td>${ok?ms(c.gpu.period_s):esc(c.gpu.status)}</td><td>${tps(best?.tokens_per_s)}</td><td>${ok?tps(c.gpu.tokens_per_s):'—'}</td><td>${speed(c.tp.speedup)}</td><td>${speed(c['2d'].speedup)}</td><td>${tpj(best?.tokens_per_joule)}</td><td>${tpj(c.gpu_tokens_per_joule)}</td></tr>`;
  }).join('');
  return `<div class="results-table-wrap"><table class="results-table"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}

function modelSweepSection(sweeps){
  const first=sweeps[0],gpu=gpuName(first.gpu),m=first.mappings;
  const intro=`<p class="eyebrow">EVALUATION SPECIFICATION ${esc(first.specification||'')} · 5.1(A)</p><h2>${esc(new Intl.ListFormat('en',{type:'conjunction'}).format(sweeps.map(s=>modelName(s.model))))} versus one ${esc(gpu)} GPU</h2>
    <p class="results-lede">Batch and sequence sensitivity on one ${esc(m['2d'].array.replace('x','×'))} package (24 GiB 8-Hi chiplets), BF16 weights and KV on both sides. TP${m.tp.tp} splits KV sequences across ranks and runs the whole batch as one microbatch, so its period equals its step latency. The 2D mapping (TP${m['2d'].tp} / PP${m['2d'].pp}) splits the batch into up to ${m['2d'].pp} equal microbatches. Its steady-state period comes from ${m['2d'].steady_state_steps} back-to-back steps. ${esc(gpu)} runs steps in sequence. Tokens/J = batch / (period × TDP), with ${num(first.cascade_tdp_watts)} W for CASCADE-S-128-8Hi and ${num(first.gpu_tdp_watts)} W for ${esc(gpu)}. DSE is the specification's selected parallelism; Faster is the mapping this simulator measured faster.</p>`;
  return intro+sweeps.map((sweep,i)=>`<h3>${esc(modelName(sweep.model))}</h3>${sweepChart(sweep,i)}${sweepPanels(sweep).map(p=>`<h4 class="sweep-table-title">${esc(p.title)}</h4>${sweepTable(sweep,p)}`).join('')}`).join('');
}

function wireModelSweeps(sweeps){
  sweeps.forEach((sweep,index)=>{
    const tooltip=$(`sweep-tooltip-${index}`);if(!tooltip)return;
    const frame=tooltip.parentElement,panels=sweepPanels(sweep),gpu=gpuName(sweep.gpu);
    const show=el=>{
      const panel=panels[+el.dataset.panel],c=panel.cells[+el.dataset.index],id=el.dataset.series,side=c[id];
      tooltip.innerHTML=`<strong>${esc(sweepLabel(sweep,id))}</strong> · ${esc(panel.axis)} ${esc(panel.tick(c))}<br>${ratio(side.speedup)} over ${esc(gpu)}`+
        `<br>Period ${ms(side.period_s)} ms · ${tps(side.tokens_per_s)} tokens/s`+(id==='2d'?`<br>Step latency ${ms(side.latency_s)} ms`:'')+
        `<br>${esc(gpu)} ${ms(c.gpu.period_s)} ms`+(c.dse?`<br>DSE: ${esc(c.dse)}${c.dse_agrees===false?' · measured faster: '+esc(sweep.mappings[c.best].label):''}`:'');
      placeTooltip(tooltip,frame,el,18);
    };
    frame.querySelectorAll('.result-hit').forEach(el=>hover(el,show,tooltip));
  });
}

// Platform charts: absolute throughput (tokens/s) or decode latency (ms per output token) of CASCADE and
// every baseline, one series each. Values are as recorded in runs.js; nothing is repriced.
const platformStyle = {
  cascade:{label:'CASCADE', color:'#2a78d6', width:3}, rubin:{label:'Rubin', color:'#5a6b65', width:2},
  duplex:{label:'Duplex', color:'#1baf7a', width:2}, amma_rubin:{label:'AMMA+Rubin', color:'#e34948', width:2}
};
const metricNames = {throughput:'Throughput (tokens/s)', latency:'Decode latency (ms per output token)'};
const chartMetric = () => state.specMetric==='latency'?'latency':'throughput';
const charts = {};  // chart id -> panels, platforms and metric, for its tooltip
// Throughput = batch / period. Latency = the time between one sequence's tokens: the period on one
// device or a baseline, and each batch's token latency in a CASCADE PP chain with batches in flight.
function platformValue(side,metric){
  if(!side||side.status!=='ok')return null;
  if(metric==='throughput')return side.tokens_per_s??null;
  return side.token_latency_s??(side.batches_in_flight>1?null:side.period_s??null);
}
const metricText = (v,metric) => v==null?'—':metric==='throughput'?num(Math.round(v)):(v*1e3).toFixed(3);
const metricUnit = metric => metric==='throughput'?'tokens/s':'ms per token';
const tickText = (v,metric) => metric==='throughput'?(v>=1000?`${+(v/1000).toFixed(1)}k`:`${+v.toFixed(0)}`):`${+(v*1e3).toFixed(2)}`;
function niceAxis(max){
  const raw=max/5,mag=10**Math.floor(Math.log10(raw)),step=[1,2,2.5,5,10].map(m=>m*mag).find(s=>s>=raw*0.999);
  return {step,top:Math.ceil(max/step-1e-9)*step};
}
// Platforms without a value. One missing at every point of a panel gets one panel note; the rest get
// a short note under their point, e.g. "Rubin, Duplex OOM", wrapped to the point's width.
const shortName = k => platformStyle[k].label;
function panelGaps(panel,platforms){
  const whole={};
  platforms.forEach(k=>{
    const states=panel.rows.map(r=>r[k]?.status).filter(s=>s&&s!=='N/A');
    if(states.length&&states.every(s=>s===states[0]&&s!=='ok'))(whole[states[0]]=whole[states[0]]||[]).push(k);
  });
  return {note:Object.entries(whole).map(([s,ks])=>`${ks.map(shortName).join(', ')}: ${s} at every point`).join(' · '),
          skip:new Set(Object.values(whole).flat())};
}
function pointGap(r,platforms,skip){
  const by={};
  platforms.forEach(k=>{const s=r[k]?.status;if(!skip.has(k)&&s&&s!=='ok'&&s!=='N/A')(by[s]=by[s]||[]).push(shortName(k));});
  return Object.entries(by).map(([s,names])=>`${names.join(', ')} ${s}`).join(' · ');
}
function noteLines(text,x,y,width,anchor){
  const max=Math.max(8,Math.floor(width/5.6)),lines=[];
  text.split(' ').forEach(word=>{if(lines.length&&(lines.at(-1)+' '+word).length<=max)lines[lines.length-1]+=' '+word;else lines.push(word);});
  return lines.slice(0,3).map((line,j)=>`<text class="axis-note" x="${x}" y="${y+13*j}" text-anchor="${anchor}">${esc(line)}</text>`).join('');
}
function metricSwitch(){
  const m=chartMetric();
  return `<div class="metric-switch" role="group" aria-label="Chart metric">${Object.entries(metricNames).map(([k,v])=>`<button type="button" data-metric="${k}" aria-pressed="${k===m}">${esc(v)}</button>`).join('')}</div>`;
}
function wireMetricSwitch(){
  document.querySelectorAll('.metric-switch button[data-metric]').forEach(button=>{button.onclick=()=>{
    const y=window.scrollY,id=button.closest('section')?.id;
    state.specMetric=button.dataset.metric;renderResults();window.scrollTo(0,y);
    document.querySelector(`${id?'#'+id+' ':''}.metric-switch button[data-metric="${button.dataset.metric}"]`)?.focus({preventScroll:true});
  };});
}

function chartFrame(panels,metric,values,plotH){
  const width=980,left=58,gap=34,top=30,bottom=72,height=top+plotH+bottom;
  const {step,top:ymax}=niceAxis(Math.max(...values,metric==='throughput'?1:1e-6)*1.08);
  const panelW=(width-left-gap*(panels.length-1)-8)/panels.length,y=v=>top+plotH*(1-v/ymax);
  let svg='';
  for(let v=0;v<=ymax*(1+1e-9);v+=step)svg+=`<text class="axis-label" x="${left-8}" y="${y(v)+4}" text-anchor="end">${tickText(v,metric)}</text>`;
  svg+=`<text class="axis-title" transform="translate(13 ${top+plotH/2}) rotate(-90)" text-anchor="middle">${esc(metricUnit(metric))}</text>`;
  const x0s=panels.map((panel,pi)=>{
    const x0=left+pi*(panelW+gap);
    for(let v=0;v<=ymax*(1+1e-9);v+=step)svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e9e5"/>`;
    svg+=`<text class="axis-title" x="${x0+panelW/2}" y="${top-12}" text-anchor="middle">${esc(panel.title)}</text>`;
    svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(0)}" y2="${y(0)}" stroke="#7d8f88"/>`;
    return x0;
  });
  return {svg,x0s,panelW,y,top,plotH,width,height};
}

function chartLegend(platforms,label,line){
  return platforms.map(k=>{const s=platformStyle[k];return line
    ?`<span><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="${s.color}" stroke-width="${s.width}"/><circle cx="13" cy="5" r="3.5" fill="${s.color}"/></svg>${esc(label(k))}</span>`
    :`<span><i style="background:${s.color}"></i>${esc(label(k))}</span>`;}).join('');
}

function platformLineChart(id,panels,platforms,label,caption){
  const metric=chartMetric(),values=panels.flatMap(p=>p.rows.flatMap(r=>platforms.map(k=>platformValue(r[k],metric)))).filter(v=>v!=null);
  let {svg,x0s,panelW,y,top,plotH,width,height}=chartFrame(panels,metric,values,250);
  panels.forEach((panel,pi)=>{
    const n=panel.rows.length,x=i=>x0s[pi]+(n===1?panelW/2:18+i*(panelW-36)/(n-1)),gaps=panelGaps(panel,platforms);
    if(gaps.note)svg+=`<text class="axis-note" x="${x0s[pi]+panelW/2}" y="${top+6}" text-anchor="middle">${esc(gaps.note)}</text>`;
    const slot=n>1?(panelW-36)/(n-1):panelW;
    panel.rows.forEach((r,i)=>{
      svg+=`<text class="axis-label" x="${x(i)}" y="${top+plotH+18}" text-anchor="middle">${esc(panel.tick(r))}</text>`;
      const note=pointGap(r,platforms,gaps.skip),anchor=n>1&&i===n-1?'end':n>1&&i===0?'start':'middle';
      if(note)svg+=noteLines(note,x(i)+(anchor==='end'?6:anchor==='start'?-6:0),top+plotH+33,slot,anchor);
    });
    platforms.forEach(k=>{
      const s=platformStyle[k],points=panel.rows.map((r,i)=>({r,i,v:platformValue(r[k],metric)})).filter(p=>p.v!=null);
      let d='',prev=null;
      points.forEach(p=>{d+=`${prev!==null&&p.i===prev+1?'L':'M'}${x(p.i)} ${y(p.v)}`;prev=p.i;});
      if(d)svg+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width}" stroke-linejoin="round"/>`;
      points.forEach(p=>{
        svg+=`<circle cx="${x(p.i)}" cy="${y(p.v)}" r="${s.width>2?5:4}" fill="${s.color}" stroke="#fff" stroke-width="2"/>`;
        svg+=`<circle class="result-hit" data-panel="${pi}" data-index="${p.i}" data-platform="${k}" cx="${x(p.i)}" cy="${y(p.v)}" r="12" fill="transparent" tabindex="0" role="img" aria-label="${esc(label(k))}, ${esc(panel.title)}, ${esc(panel.tick(p.r))}: ${metricText(p.v,metric)} ${esc(metricUnit(metric))}"/>`;
      });
    });
  });
  charts[id]={panels,platforms,label,metric};
  return `<figure class="results-chart"><div class="results-legend">${chartLegend(platforms,label,true)}</div><div class="chart-frame"><svg class="sweep-svg" id="${id}" viewBox="0 0 ${width} ${height}" role="group" aria-label="${esc(metricNames[metric])}">${svg}</svg><div id="${id}-tooltip" class="results-tooltip" hidden></div></div><figcaption>${caption}</figcaption></figure>`;
}

function platformBarChart(id,panels,platforms,label,caption){
  const metric=chartMetric(),values=panels.flatMap(p=>p.rows.flatMap(r=>platforms.map(k=>platformValue(r[k],metric)))).filter(v=>v!=null);
  let {svg,x0s,panelW,y,top,plotH,width,height}=chartFrame(panels,metric,values,240);
  panels.forEach((panel,pi)=>{
    const slot=panelW/panel.rows.length,bar=Math.min(18,(slot-14)/platforms.length-2),space=2,gaps=panelGaps(panel,platforms);
    if(gaps.note)svg+=`<text class="axis-note" x="${x0s[pi]+panelW/2}" y="${top+6}" text-anchor="middle">${esc(gaps.note)}</text>`;
    panel.rows.forEach((r,i)=>{
      const shown=platforms.filter(k=>r[k]&&r[k].status!=='N/A'),center=x0s[pi]+slot*(i+.5),group=shown.length*bar+(shown.length-1)*space;
      svg+=`<text class="axis-label" x="${center}" y="${top+plotH+18}" text-anchor="middle">${esc(panel.tick(r))}</text>`;
      const note=pointGap(r,platforms,gaps.skip);
      if(note)svg+=noteLines(note,center,top+plotH+33,slot-6,'middle');
      shown.forEach((k,j)=>{
        const s=platformStyle[k],bx=center-group/2+j*(bar+space),v=platformValue(r[k],metric);
        if(v!=null){
          const rad=Math.min(3,y(0)-y(v));
          svg+=`<path d="M${bx} ${y(0)}V${y(v)+rad}Q${bx} ${y(v)} ${bx+rad} ${y(v)}H${bx+bar-rad}Q${bx+bar} ${y(v)} ${bx+bar} ${y(v)+rad}V${y(0)}Z" fill="${s.color}"/>`;
        }else svg+=`<line x1="${bx}" x2="${bx+bar}" y1="${y(0)-1}" y2="${y(0)-1}" stroke="${s.color}" stroke-width="2" stroke-dasharray="2 2"/>`;
        const top_=Math.min(y(v??0),y(0)-24);
        svg+=`<rect class="result-hit" data-panel="${pi}" data-index="${i}" data-platform="${k}" x="${bx-1}" y="${top_-4}" width="${bar+2}" height="${y(0)-top_+4}" fill="transparent" tabindex="0" role="img" aria-label="${esc(label(k))}, ${esc(panel.tick(r))}: ${v==null?esc(r[k].status):metricText(v,metric)+' '+esc(metricUnit(metric))}"/>`;
      });
    });
  });
  charts[id]={panels,platforms,label,metric};
  return `<figure class="results-chart"><div class="results-legend breakdown-legend">${chartLegend(platforms,label,false)}</div><div class="chart-frame"><svg class="sweep-svg" id="${id}" viewBox="0 0 ${width} ${height}" role="group" aria-label="${esc(metricNames[metric])}">${svg}</svg><div id="${id}-tooltip" class="results-tooltip" hidden></div></div><figcaption>${caption}</figcaption></figure>`;
}

function wireCharts(){
  Object.entries(charts).forEach(([id,c])=>{
    const tooltip=$(`${id}-tooltip`);if(!tooltip)return;
    const frame=tooltip.parentElement;
    const show=el=>{
      const panel=c.panels[+el.dataset.panel],r=panel.rows[+el.dataset.index],hovered=el.dataset.platform;
      const lines=c.platforms.filter(k=>r[k]&&r[k].status!=='N/A').map(k=>{
        const side=r[k],v=platformValue(side,c.metric),s=platformStyle[k];
        const text=v==null?esc(side.status):`${metricText(v,c.metric)} ${esc(metricUnit(c.metric))}`;
        const extra=k==='cascade'&&side.mapping?` · ${esc(side.mapping)}`+(side.group_size?` · ${side.batches_in_flight} groups of ${side.group_size} circulating`:side.batches_in_flight>1?` · ${side.batches_in_flight} batches in flight`:'')
          :k==='duplex'&&side.placement?` · attention ${side.placement.attention.logic_pim}, MoE ${side.placement.moe.logic_pim} layers on Logic-PIM`:'';
        const row=`<span style="color:${s.color}">●</span> ${esc(c.label(k))}: ${text}${extra}`;
        return k===hovered?`<strong>${row}</strong>`:row;
      });
      tooltip.innerHTML=`<strong>${esc(panel.title)} · ${esc(panel.axis)} ${esc(panel.tick(r))}</strong><br>${lines.join('<br>')}`;
      placeTooltip(tooltip,frame,el,18);
    };
    frame.querySelectorAll('.result-hit').forEach(el=>hover(el,show,tooltip));
  });
}

// CASCADE and the baselines at the evaluation specification's points (runs.js spec, from compare_spec_platforms).
const specStudies = [
  {id:'batch_sweep', title:r=>`5.1(a-1) batch · ${kTokens(r.context_tokens)} past tokens`, axis:'Batch', tick:r=>`${r.batch}`},
  {id:'context_sweep', title:r=>`5.1(a-2) past tokens · batch ${r.batch}`, axis:'Past tokens', tick:r=>kTokens(r.context_tokens)},
  {id:'strong_scaling', title:r=>`5.2 strong scaling · ${kTokens(r.context_tokens)} · batch ${r.batch}`, axis:'Devices', tick:r=>`${r.devices}`},
  {id:'weak_scaling', title:r=>`5.3 weak scaling · ${kTokens(r.context_tokens/r.devices)} per device · batch ${r.batch}`, axis:'Devices', tick:r=>`${r.devices} · ${kTokens(r.context_tokens)}`}
];
const specCategories = {
  norm:['RMSNorm','#2a78d6'], qkv:['QKV projection, RoPE, KV append','#eb6834'], attention:['Attention','#1baf7a'],
  o_projection:['O projection','#eda100'], comm:['TP collectives (D2D all-reduce / C2C)','#e87ba4'],
  router:['Router','#008300'], experts:['Experts (and dense MLP)','#6250d6'], pim_handoff:['Logic-PIM dispatch + combine','#8254a4'],
  residual:['Residual adds','#e34948'], pp:['PP relay + stage broadcast','#3c4a45'], lm_head:['LM head','#7d8f88'], host:['Host input / output','#b0bdb6']
};
const specCategory = id => id==='tp_sum'||id==='c2c'?'comm':id;
const specModels = spec => [...new Set(spec.rows.map(r=>r.model))];
const specPanels = (spec,model,ids) => specStudies.filter(s=>ids.includes(s.id)).map(study=>{
  const rows=spec.rows.filter(r=>r.model===model&&r.study===study.id);
  return rows.length?{...study,rows,title:study.title(rows[0])}:null;
}).filter(Boolean);
const singleLabel = k => ({cascade:'CASCADE · one 4×4 package (faster mapping)', rubin:'Rubin', duplex:'Duplex', amma_rubin:'AMMA+Rubin'})[k];
const multiLabel = k => ({cascade:'CASCADE · N packages (PP)', rubin:'Rubin TP-N', duplex:'Duplex-N (TP)', amma_rubin:'AMMA+Rubin-N'})[k];
const specRate = side => side.status==='ok'?tps(side.tokens_per_s):esc(side.status);
const specMs = side => {const v=platformValue(side,'latency');return v==null?(side.status==='ok'?'—':esc(side.status)):ms(v);};

function specTable(spec,model){
  const panels=specPanels(spec,model,['batch_sweep','context_sweep','strong_scaling','weak_scaling']);
  const sides=['cascade','rubin','duplex','amma_rubin'];
  const cells=r=>sides.map(k=>r[k].status==='N/A'?'<td>—</td><td>—</td>':`<td>${specRate(r[k])}</td><td>${specMs(r[k])}</td>`).join('');
  const over=(r,b)=>r.cascade_over[b]==null?'—':ratio(r.cascade_over[b]);
  const body=panels.flatMap(panel=>panel.rows.map((r,i)=>`<tr><td>${i?'':esc(panel.title)}</td><td>${r.devices}</td><td>${num(r.context_tokens)}</td><td>${r.batch}</td>${cells(r)}<td>${esc(r.cascade.mapping||'—')}</td><td>${over(r,'rubin')}</td><td>${over(r,'duplex')}</td><td>${over(r,'amma_rubin')}</td><td>${tpj(r.cascade.tokens_per_joule)}</td><td>${tpj(r.rubin.tokens_per_joule)}</td><td>${tpj(r.amma_rubin.tokens_per_joule)}</td></tr>`)).join('');
  const head=sides.map(k=>`<th>${esc(platformStyle[k].label)} tokens/s</th><th>${esc(platformStyle[k].label)} ms/token</th>`).join('');
  return `<details class="results-definitions"><summary>Every point (${panels.reduce((s,p)=>s+p.rows.length,0)}): tokens/s, latency, CASCADE ÷ baseline and Tokens/J</summary><div class="results-table-wrap"><table class="results-table"><thead><tr><th>Study</th><th>Devices</th><th>Past tokens</th><th>Batch</th>${head}<th>CASCADE mapping</th><th>CASCADE ÷ Rubin</th><th>÷ Duplex</th><th>÷ AMMA+Rubin</th><th>CASCADE tokens/J</th><th>Rubin tokens/J</th><th>AMMA+Rubin tokens/J</th></tr></thead><tbody>${body}</tbody></table></div></details>`;
}

// 5.4: CASCADE on one package beside the baselines on the fewest devices that fit them.
function specBreakdowns(spec){
  return specModels(spec).map(model=>{
    const rows=spec.rows.filter(r=>r.model===model&&r.study==='breakdown').sort((a,b)=>a.devices-b.devices);
    const cascade=rows.find(r=>r.cascade_breakdown),base=rows.find(r=>r.duplex_categories_s&&r.rubin_categories_s);
    if(!cascade&&!base)return null;
    const fold=s=>{const out={};Object.entries(s||{}).forEach(([k,v])=>{out[specCategory(k)]=(out[specCategory(k)]||0)+v;});return out;};
    const bars=[];
    if(cascade)bars.push({label:'CASCADE · 1 package',seconds:fold(cascade.cascade_breakdown.categories_s),latency:cascade.cascade_breakdown.latency_s,mb:cascade.batch/cascade.cascade_breakdown.microbatch_size});
    if(base){
      bars.push({label:`Duplex × ${base.devices}`,seconds:fold(base.duplex_categories_s),latency:base.duplex.period_s});
      bars.push({label:`Rubin TP${base.devices}`,seconds:fold(base.rubin_categories_s),latency:base.rubin.period_s});
    }
    return {model,row:cascade||base,bars};
  }).filter(Boolean);
}

function specBreakdownChart(groups){
  const bars=groups.flatMap(g=>g.bars.map((b,k)=>({...b,model:g.model,first:k===0})));
  const width=980,left=230,right=70,top=8,row=24,groupGap=14,plotW=width-left-right;
  const height=top+bars.length*row+(groups.length-1)*groupGap+40;
  const totals=bars.map(b=>Math.max(b.latency||0,Object.values(b.seconds).reduce((s,v)=>s+v,0))),max=Math.max(...totals);
  const step=[.5,1,2,2.5,5,10,20,25,50].find(s=>max*1e3/s<=8)||Math.ceil(max*1e3/8),xmax=Math.ceil(max*1e3/step)*step;
  const x=v=>left+plotW*v*1e3/xmax,ids=Object.keys(specCategories);
  let svg='<title>Decode step by category: CASCADE, Duplex and Rubin</title>',yy=top;
  for(let v=0;v<=xmax+1e-9;v+=step)svg+=`<line x1="${x(v/1e3)}" x2="${x(v/1e3)}" y1="${top}" y2="${height-40}" stroke="#e3e9e5"/><text class="axis-label" x="${x(v/1e3)}" y="${height-24}" text-anchor="middle">${+v.toFixed(2)}</text>`;
  svg+=`<text class="axis-title" x="${left+plotW/2}" y="${height-4}" text-anchor="middle">Time (ms)</text>`;
  bars.forEach((b,i)=>{
    if(i&&b.first)yy+=groupGap;
    let start=0;
    svg+=`<text class="axis-label" x="${left-10}" y="${yy+row/2+4}" text-anchor="end">${b.first?esc(modelName(b.model))+' · ':''}${esc(b.label)}</text>`;
    ids.forEach(id=>{
      const value=b.seconds[id];if(!value)return;
      svg+=`<rect class="result-hit" data-bar="${i}" data-category="${id}" x="${x(start)}" y="${yy+3}" width="${Math.max(.5,x(start+value)-x(start))}" height="${row-6}" fill="${specCategories[id][1]}" stroke="#fff" stroke-width="1" tabindex="0" role="img" aria-label="${esc(modelName(b.model))} ${esc(b.label)}, ${esc(specCategories[id][0])}: ${ms(value)} ms"/>`;
      start+=value;
    });
    if(b.latency){
      svg+=`<line x1="${x(b.latency)}" x2="${x(b.latency)}" y1="${yy+1}" y2="${yy+row-1}" stroke="#142b2b" stroke-width="2"/>`;
      svg+=`<text class="axis-label" x="${x(Math.max(b.latency,start))+6}" y="${yy+row/2+4}">${ms(b.latency)}</text>`;
    }
    yy+=row;
  });
  const legend=ids.filter(id=>bars.some(b=>b.seconds[id])).map(id=>`<span><i style="background:${specCategories[id][1]}"></i>${esc(specCategories[id][0])}</span>`).join('');
  return {svg:`<figure class="results-chart"><div class="results-legend breakdown-legend">${legend}</div><div class="chart-frame"><svg class="sweep-svg" id="spec-breakdown-svg" viewBox="0 0 ${width} ${height}" role="group" aria-label="Decode step by category">${svg}</svg><div id="spec-breakdown-tooltip" class="results-tooltip" hidden></div></div><figcaption>Dark tick: step latency. CASCADE's 2D mapping overlaps its microbatches across PP stages, so its category times (each the union of its services' intervals) add up to more than its step; the baselines run their kernels in sequence.</figcaption></figure>`,bars};
}

function specBreakdownTable(groups){
  const cols=groups.flatMap(g=>g.bars.map(b=>({...b,model:g.model}))),ids=Object.keys(specCategories);
  const head=cols.map(c=>`<th>${esc(modelName(c.model))} · ${esc(c.label)} (ms)</th>`).join('');
  const body=ids.filter(id=>cols.some(c=>c.seconds[id])).map(id=>`<tr><td>${esc(specCategories[id][0])}</td>${cols.map(c=>`<td>${c.seconds[id]?ms(c.seconds[id]):'—'}</td>`).join('')}</tr>`).join('');
  return `<div class="results-table-wrap"><table class="results-table"><thead><tr><th>Category (whole step)</th>${head}</tr></thead><tbody>${body}<tr><td><strong>Step latency</strong></td>${cols.map(c=>`<td><strong>${ms(c.latency)}</strong></td>`).join('')}</tr></tbody></table></div>`;
}

function specSection(spec){
  const p=spec.logic_pim,groups=specBreakdowns(spec),breakdown=groups.length?specBreakdownChart(groups):null;
  const ctx=groups[0]?.row.context_tokens;
  const models=specModels(spec).map((model,i)=>{
    const single=specPanels(spec,model,['batch_sweep','context_sweep']),multi=specPanels(spec,model,['strong_scaling','weak_scaling']);
    return `<h3>${esc(modelName(model))}</h3>`+
      (single.length?platformLineChart(`spec-single-${i}`,single,['cascade','rubin','duplex'],singleLabel,
        'One device each: CASCADE = one 4×4 package with the faster of its TP16 and 2D mappings at each point. Notes name platforms without a value (OOM: does not fit; not run: no saved CASCADE run).'):'')+
      (multi.length?platformBarChart(`spec-multi-${i}`,multi,['cascade','rubin','duplex','amma_rubin'],multiLabel,
        'Each platform uses N devices. CASCADE pipelines one batch across N packages over PCIe, circulating sequences in equal groups. Rubin and Duplex use tensor parallelism. AMMA+Rubin splits N devices equally between AMMA and Rubin, starting at two devices. A dashed stub marks a missing value.'):'')+
      specTable(spec,model);
  }).join('');
  return `<section id="spec-section"><p class="eyebrow">EVALUATION SPECIFICATION ${esc(spec.specification)} · 5.1–5.4</p><h2>CASCADE, Rubin, Duplex and AMMA+Rubin</h2>
    <p class="results-lede">CASCADE uses 4×4 CASCADE-S-128-8Hi packages. Each single-device run and each multi-device pipeline uses the faster fitting mapping for that point, TP16 or 2D (TP4 / PP4). The tables show the selected mapping. Rubin TP-N runs N Rubin GPUs with tensor parallelism. Duplex-N runs N Rubin + Duplex devices with tensor parallelism; each pairs a Rubin xPU with Logic-PIM on its HBM stacks (${num(p.tensor_flops/1e12)} TFLOPS, ${num(p.bandwidth_Bps/1e12)} TB/s) and runs each layer's attention and MoE on the faster unit, without co-processing.${spec.rows.every(r=>!r.duplex.placement||(!r.duplex.placement.attention.logic_pim&&!r.duplex.placement.moe.logic_pim))?` At ${num(p.bandwidth_Bps/1e12)} TB/s Logic-PIM reads its stacks no faster than the xPU, so no block runs faster there: every block stays on the xPU and Duplex equals Rubin (its line lies on Rubin's).`:''} AMMA+Rubin-N runs attention on N/2 AMMA devices and MoE on N/2 Rubin GPUs; the specification lists it from two devices (5.2, 5.3). Throughput = batch / period. Decode latency is the time between one sequence's tokens: the period on one device and for every baseline (one batch at a time), and one round of a CASCADE PP chain, which decodes the batch alone with its sequences circulating in groups. Tokens/J (in the tables) = throughput / TDP: ${num(spec.cascade.tdp_watts)} W per CASCADE package, ${num(spec.rubin.tdp_watts)} W per Rubin, ${num(spec.amma.tdp_watts)} W per AMMA; the specification gives no Duplex TDP.</p>
    ${metricSwitch()}${models}
    ${breakdown?`<h3>5.4 decode breakdown · ${kTokens(ctx)} past tokens</h3><p class="results-lede">CASCADE on one package; Rubin and Duplex overflow one device at every 5.4 point, so they are shown on the fewest devices that fit (two).</p>${breakdown.svg}${specBreakdownTable(groups)}`:''}</section>`;
}

function wireSpec(spec){
  const tooltip=$('spec-breakdown-tooltip');if(!tooltip)return;
  const frame=tooltip.parentElement,bars=specBreakdownChart(specBreakdowns(spec)).bars;
  const show=el=>{
    const b=bars[+el.dataset.bar],id=el.dataset.category,seconds=b.seconds[id];
    tooltip.innerHTML=`<strong>${esc(modelName(b.model))} · ${esc(b.label)}</strong><br>${esc(specCategories[id][0])}: ${ms(seconds)} ms<br>Step latency ${ms(b.latency)} ms`;
    placeTooltip(tooltip,frame,el);
  };
  frame.querySelectorAll('.result-hit').forEach(el=>hover(el,show,tooltip));
}

// Multi-device: CASCADE against N Rubin GPUs in one TP group and against AMMA+Rubin, from a
// compare_amma_baseline export (runs.js multi_device). Each bar is CASCADE throughput over a baseline's.
const multiSeries = [
  {id:'rubin', side:'rubin_tp', label:'CASCADE over Rubin TP-N', short:'Rubin TP-N', color:'#2a78d6'},
  {id:'amma', side:'amma_rubin', label:'CASCADE over AMMA+Rubin', short:'AMMA+Rubin', color:'#e34948'}
];
const multiOver = (r,s) => r.cascade.status==='ok'&&r[s.side].status==='ok'?r.cascade.throughput_tokens_per_s/r[s.side].throughput_tokens_per_s:null;
const kTokens = c => `${num(c/1000)}K`;

function multiRows(multi){
  // AMMA+Rubin needs two devices: a one-device point never shows it, whatever the export holds.
  return multi.rows.map(r=>r.devices<2?{...r,amma_rubin:{status:'N/A'},amma_speedup:null}:r);
}

function multiPanels(multi){
  // One sweep: the same batch and context over more devices.
  const rows=multiRows(multi).sort((a,b)=>a.devices-b.devices);
  return rows.length?[{title:`Batch ${rows[0].batch} · ${kTokens(rows[0].context_tokens)} past tokens`,rows,tick:r=>`${r.devices}`}]:[];
}

// A compare_amma_baseline row with the platform keys and tokens_per_s of the shared charts.
function multiSides(r){
  const side=s=>s&&{...s,tokens_per_s:s.throughput_tokens_per_s};
  return {...r,cascade:side(r.cascade),rubin:side(r.rubin_tp),amma_rubin:side(r.amma_rubin)};
}
const calMultiLabel = k => ({cascade:'CASCADE 4×4 · N packages (PP)', rubin:'Rubin TP-N', amma_rubin:'AMMA+Rubin-N'})[k];

function multiChart(multi){
  const panels=multiPanels(multi).map(p=>({...p,axis:'Devices',rows:p.rows.map(multiSides)}));
  return platformBarChart('multi-svg',panels,['cascade','rubin','amma_rubin'],calMultiLabel,
    'N devices each; AMMA+Rubin needs at least two. CASCADE keeps several batches in flight, so its latency is each batch\'s token latency. Dashed stub: no value in this export.');
}

function multiTables(multi){
  const rows=multiRows(multi).sort((a,b)=>a.devices-b.devices);
  const rate=side=>side.status==='N/A'?'—':side.status!=='ok'?esc(side.status):num(Math.round(side.throughput_tokens_per_s));
  const speedup=v=>v===null||v===undefined?'—':ratio(v);
  const tpj=v=>v===null||v===undefined?'—':v.toFixed(2);
  const label=r=>`<td>${r.devices}</td><td>${num(r.context_tokens)}</td>`;
  const speed=`<div class="results-table-wrap"><table class="results-table"><thead><tr><th>Devices</th><th>Past tokens</th><th>CASCADE (tokens/s)</th><th>Batches in flight</th><th>Rubin TP-N (tokens/s)</th><th>AMMA+Rubin (tokens/s)</th><th>AMMA+Rubin comm. share</th><th>CASCADE ÷ Rubin TP-N</th><th>CASCADE ÷ AMMA+Rubin</th><th>Rubin PP-N (tokens/s)</th></tr></thead><tbody>${rows.map(r=>`<tr>${label(r)}<td>${rate(r.cascade)}</td><td>${r.cascade.batches_in_flight??'—'}</td><td>${rate(r.rubin_tp)}</td><td>${rate(r.amma_rubin)}</td><td>${r.amma_rubin.communication_share==null?'—':(100*r.amma_rubin.communication_share).toFixed(1)+'%'}</td>${multiSeries.map(s=>`<td><strong>${speedup(multiOver(r,s))}</strong></td>`).join('')}<td>${rate(r.rubin_pp)}</td></tr>`).join('')}</tbody></table></div>`;
  const energy=`<div class="results-table-wrap"><table class="results-table"><thead><tr><th>Devices</th><th>Past tokens</th><th>CASCADE</th><th>Rubin TP-N</th><th>AMMA+Rubin</th></tr></thead><tbody>${rows.map(r=>`<tr>${label(r)}<td>${tpj(r.cascade.tokens_per_joule)}</td><td>${tpj(r.rubin_tp.tokens_per_joule)}</td><td>${tpj(r.amma_rubin.tokens_per_joule)}</td></tr>`).join('')}</tbody></table></div>`;
  return `<h3>Token throughput</h3>${speed}<h3>Tokens/J</h3><p class="results-lede">Throughput / the TDP of every device: ${esc(multi.amma)} ${num(multi.amma_tdp_watts)} W, ${esc(multi.gpu)} ${num(multi.gpu_tdp_watts)} W.</p>${energy}`;
}

function multiDeviceSection(multi){
  const gpu=esc(multi.gpu.replace(/^./,c=>c.toUpperCase()));
  return `<section id="multi-section"><p class="eyebrow">CAL FIG. 5(E)–(H) · MULTI-DEVICE</p><h2>CASCADE, N ${gpu} GPUs and AMMA+Rubin</h2>
    <p class="results-lede">GPT-OSS-120B, batch ${multi.rows[0].batch}, on N devices: CASCADE pipelines the layers over N 4×4 packages with several batches in flight; ${gpu} TP-N runs N ${gpu} GPUs with tensor parallelism; AMMA+Rubin runs attention on N/2 AMMA devices and MoE on N/2 ${gpu} GPUs. Both baselines run one batch at a time.</p>
    ${metricSwitch()}${multiChart(multi)}
    ${multiTables(multi)}</section>`;
}

// Specification 5.5 (runs.js ablation) and 5.6 (runs.js workloads), as recorded by results/spec-report.
const ablationStyle = {
  a_256_12hi_tp:{label:'CASCADE-A-256-12Hi-TP', color:'#6250d6'},
  s_128_8hi_tp:{label:'CASCADE-S-128-8Hi-TP', color:'#8fb8ea'},
  s_128_8hi_capo:{label:'CASCADE-S-128-8Hi-CAPO', color:'#2a78d6'}
};
const ablationMetrics = {tokens_per_joule:'Tokens/J', tokens_per_s:'Throughput (tokens/s)'};
const ablationModel = stem => ({gpt_oss_120b:'gpt-oss-120b', qwen3_30b_a3b:'qwen3-30b-a3b', glm_4_5_air:'glm-4.5-air'})[stem]||stem;

// Grouped bars: one panel per entry of ``panels`` ({title, rows, tick}), one bar per series per row.
function groupedBars(id,panels,series,value,tick,unit,fmt){
  const width=980,left=58,gap=34,top=30,plotH=230,bottom=40,height=top+plotH+bottom;
  const values=panels.flatMap(p=>p.rows.flatMap(r=>series.map(k=>value(r,k)))).filter(v=>v!=null);
  const {step,top:ymax}=niceAxis(Math.max(...values,1e-9)*1.08);
  const panelW=(width-left-gap*(panels.length-1)-8)/panels.length,y=v=>top+plotH*(1-v/ymax);
  let svg='';
  for(let v=0;v<=ymax*(1+1e-9);v+=step)svg+=`<text class="axis-label" x="${left-8}" y="${y(v)+4}" text-anchor="end">${esc(tick(v))}</text>`;
  svg+=`<text class="axis-title" transform="translate(13 ${top+plotH/2}) rotate(-90)" text-anchor="middle">${esc(unit)}</text>`;
  panels.forEach((panel,pi)=>{
    const x0=left+pi*(panelW+gap),slot=panelW/panel.rows.length,bar=Math.min(18,(slot-12)/series.length-2);
    for(let v=0;v<=ymax*(1+1e-9);v+=step)svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e9e5"/>`;
    svg+=`<text class="axis-title" x="${x0+panelW/2}" y="${top-12}" text-anchor="middle">${esc(panel.title)}</text>`;
    svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(0)}" y2="${y(0)}" stroke="#7d8f88"/>`;
    panel.rows.forEach((r,i)=>{
      const center=x0+slot*(i+.5),group=series.length*bar+(series.length-1)*2;
      svg+=`<text class="axis-label" x="${center}" y="${top+plotH+18}" text-anchor="middle">${esc(panel.tick(r))}</text>`;
      series.forEach((k,j)=>{
        const bx=center-group/2+j*(bar+2),v=value(r,k),st=panel.style(k);
        if(v!=null){const rad=Math.min(3,y(0)-y(v));svg+=`<path d="M${bx} ${y(0)}V${y(v)+rad}Q${bx} ${y(v)} ${bx+rad} ${y(v)}H${bx+bar-rad}Q${bx+bar} ${y(v)} ${bx+bar} ${y(v)+rad}V${y(0)}Z" fill="${st.color}"/>`;}
        else svg+=`<line x1="${bx}" x2="${bx+bar}" y1="${y(0)-1}" y2="${y(0)-1}" stroke="${st.color}" stroke-width="2" stroke-dasharray="2 2"/>`;
        const t=Math.min(y(v??0),y(0)-24);
        svg+=`<rect class="result-hit" data-panel="${pi}" data-index="${i}" data-series="${k}" x="${bx-1}" y="${t-4}" width="${bar+2}" height="${y(0)-t+4}" fill="transparent" tabindex="0" role="img" aria-label="${esc(st.label)}, ${esc(panel.title)}, ${esc(panel.tick(r))}: ${v==null?'no value':esc(fmt(v))}"/>`;
      });
    });
  });
  return `<div class="chart-frame"><svg class="sweep-svg" id="${id}" viewBox="0 0 ${width} ${height}" role="group" aria-label="${esc(unit)}">${svg}</svg><div id="${id}-tooltip" class="results-tooltip" hidden></div></div>`;
}

// The group shown: single batch, or the multi-batch assumption (several batches in flight) when exported.
const ablationGroup = ab => state.ablationGroup==='multi'&&ab.models.every(m=>m.points.every(p=>p.multi_batch))?'multi':'single';
const ablationPoints = (ab,m) => ablationGroup(ab)==='multi'?m.points.map(p=>({...p,...p.multi_batch})):m.points;
function ablationSection(ab){
  const metric=state.ablationMetric||'tokens_per_joule',stems=ab.models.map(m=>m.stem),group=ablationGroup(ab);
  const panels=ab.models.map(m=>({title:`${modelName(ablationModel(m.stem))} · ${kTokens(m.points[0].context_tokens)}`,rows:ablationPoints(ab,m),
    tick:r=>`${r.batch}`,style:k=>ablationStyle[k]}));
  const keys=ab.configs.map(c=>c.key),fmt=v=>metric==='tokens_per_s'?`${tps(v)} tokens/s`:`${v.toFixed(3)} tokens/J`;
  const chart=groupedBars('ablation-svg',panels,keys,(r,k)=>r[k]?.status==='ok'?r[k][metric]:null,
    v=>metric==='tokens_per_s'?(v>=1000?`${+(v/1000).toFixed(1)}k`:`${+v.toFixed(0)}`):`${+v.toFixed(2)}`,ablationMetrics[metric],fmt);
  const legend=keys.map(k=>`<span><i style="background:${ablationStyle[k].color}"></i>${esc(ablationStyle[k].label)}</span>`).join('');
  const groups=ab.models.every(m=>m.points.every(p=>p.multi_batch))?{single:'One batch',multi:'Pipeline kept full (assumption)'}:{single:'One batch'};
  const toggle=`<div class="metric-switch" role="group" aria-label="Ablation metric">${Object.entries(ablationMetrics).map(([k,v])=>`<button type="button" data-ablation="${k}" aria-pressed="${k===metric}">${esc(v)}</button>`).join('')}</div>`+
    (Object.keys(groups).length>1?`<div class="metric-switch" role="group" aria-label="Ablation group">${Object.entries(groups).map(([k,v])=>`<button type="button" data-ablation-group="${k}" aria-pressed="${k===group}">${esc(v)}</button>`).join('')}</div>`:'');
  const tdp=ab.configs.map(c=>`${esc(c.name)} ${num(c.tdp_watts)} W`).join(', ');
  const cellOf=side=>side.status==='ok'?`<td>${tps(side.tokens_per_s)}</td><td>${side.tokens_per_joule.toFixed(3)}</td>`:`<td>${esc(side.status)}</td><td>—</td>`;
  const rows=ab.models.flatMap(m=>ablationPoints(ab,m).map(p=>{
    const a=p.a_256_12hi_tp,t=p.s_128_8hi_tp,c=p.s_128_8hi_capo,r=(x,y)=>x.status==='ok'&&y.status==='ok'?ratio(x.tokens_per_s/y.tokens_per_s):'—';
    return `<tr><td>${esc(modelName(ablationModel(m.stem)))}</td><td>${p.batch}</td>${cellOf(a)}${cellOf(t)}<td>${esc(c.mapping||'—')}</td><td>${esc(c.specification_dse||'—')}</td>${cellOf(c)}<td><strong>${r(a,t)}</strong></td><td><strong>${r(c,t)}</strong></td></tr>`;
  })).join('');
  const table=`<details class="results-definitions"><summary>Every point (${ab.models.reduce((n,m)=>n+m.points.length,0)}): TPS, Tokens/J and both effects</summary><div class="results-table-wrap"><table class="results-table"><thead><tr><th>Model</th><th>Batch</th><th>A-256-12Hi-TP tokens/s</th><th>tokens/J</th><th>S-128-8Hi-TP tokens/s</th><th>tokens/J</th><th>CAPO mapping</th><th>Spec DSE</th><th>S-128-8Hi-CAPO tokens/s</th><th>tokens/J</th><th>Hardware: A ÷ S-TP</th><th>Software: CAPO ÷ S-TP</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
  return `<section id="ablation-section"><p class="eyebrow">EVALUATION SPECIFICATION 2026-11-04 · 5.5</p><h2>Ablation: hardware and software</h2>
    <p class="results-lede">One package, batch 1–32, at the 5.1(a-1) lengths (${stems.map(s=>`${modelName(ablationModel(s))} ${kTokens(ab.models.find(m=>m.stem===s).points[0].context_tokens)}`).join(', ')}). CASCADE-A-256-12Hi-TP adds advanced packaging (256 GB/s D2D per direction) and HBM4 12-Hi stacks (36 GB) to the evaluated package and runs pure TP16; CASCADE-S-128-8Hi-TP is the evaluated package (128 GB/s, 24 GB 8-Hi) with pure TP16; CASCADE-S-128-8Hi-CAPO is the same package with the parallelism chosen by design space exploration (the faster of TP16 and 2D, as in 5.1). A vs S-TP isolates the hardware, CAPO vs S-TP the software. Tokens/J = tokens/s ÷ TDP: ${tdp}. All simulated at command level.</p>
    ${toggle}<figure class="results-chart"><div class="results-legend breakdown-legend">${legend}</div>${chart}<figcaption>${group==='multi'?`Added assumption: PP's throughput with its pipeline kept full. 2D has enough batches in flight to give each of its four stages a microbatch (4 at batch 1, 2 at batch 2, 1 from batch 4); TPS = batch ÷ the busiest stage's work per step, from the single-batch steady-state schedule. TP16 has one stage, so it equals its single-batch value; CAPO is the faster of TP16 and 2D. A point whose in-flight KV does not fit is OOM.`:'Bars: each configuration at each batch. The 12-Hi stacks add capacity no point here needs; the doubled D2D bandwidth gives 3–5% more tokens/s but a 2.5% higher TDP, so Tokens/J gains 0.4–2%. Choosing the mapping gains up to 1.68×.'}</figcaption></figure>${table}</section>`;
}

function wireAblation(ab){
  document.querySelectorAll('[data-ablation]').forEach(button=>{button.onclick=()=>{
    const yy=window.scrollY;state.ablationMetric=button.dataset.ablation;renderResults();window.scrollTo(0,yy);};});
  document.querySelectorAll('[data-ablation-group]').forEach(button=>{button.onclick=()=>{
    const yy=window.scrollY;state.ablationGroup=button.dataset.ablationGroup;renderResults();window.scrollTo(0,yy);};});
  const tooltip=$('ablation-svg-tooltip');if(!tooltip)return;
  const frame=tooltip.parentElement,metric=state.ablationMetric||'tokens_per_joule';
  const show=el=>{
    const m=ab.models[+el.dataset.panel],p=ablationPoints(ab,m)[+el.dataset.index];
    const lines=ab.configs.map(c=>{const side=p[c.key],st=ablationStyle[c.key];
      const text=side.status!=='ok'?esc(side.status):`${tps(side.tokens_per_s)} tokens/s · ${side.tokens_per_joule.toFixed(3)} tokens/J`+(side.mapping?` · ${esc(side.mapping)}`:'');
      const row=`<span style="color:${st.color}">●</span> ${esc(st.label)}: ${text}`;return c.key===el.dataset.series?`<strong>${row}</strong>`:row;});
    const flight=ablationGroup(ab)==='multi'&&p.s_128_8hi_capo?.batches_in_flight>1?` · ${p.s_128_8hi_capo.batches_in_flight} batches in flight (2D)`:'';
    tooltip.innerHTML=`<strong>${esc(modelName(ablationModel(m.stem)))} · batch ${p.batch}${flight}</strong><br>${lines.join('<br>')}`;
    placeTooltip(tooltip,frame,el,18);
  };
  frame.querySelectorAll('.result-hit').forEach(el=>hover(el,show,tooltip));
}

const workloadNames = {prefill_heavy:'Prefill-heavy', decode_heavy:'Decode-heavy'};
const workloadKeys = ['rubin','duplex','cascade'];
const prefillColor = '#b9b8b3';
const seconds = v => v>=100?num(Math.round(v)):v>=10?v.toFixed(1):v.toFixed(2);

function workloadBars(id,wl,name){
  const width=980,left=58,gap=34,top=34,plotH=200,bottom=40,height=top+plotH+bottom;
  const panels=wl.models.map(m=>({m,w:m.workloads[name]})).filter(p=>p.w);
  const ymaxRaw=Math.max(...panels.flatMap(p=>workloadKeys.map(k=>p.w.platforms[k]?.total_s||0)))*1.15;
  const panelW=(width-left-gap*(panels.length-1)-8)/panels.length;
  let svg=`<text class="axis-title" transform="translate(13 ${top+plotH/2}) rotate(-90)" text-anchor="middle">End-to-end latency (s)</text>`;
  panels.forEach((p,pi)=>{  // each panel has its own scale: the models' totals differ
    const x0=left+pi*(panelW+gap),max=Math.max(...workloadKeys.map(k=>p.w.platforms[k]?.total_s||0))*1.18;
    const {step,top:ymax}=niceAxis(max),y=v=>top+plotH*(1-v/ymax),slot=panelW/workloadKeys.length,bar=Math.min(46,slot-26);
    for(let v=0;v<=ymax*(1+1e-9);v+=step){svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e9e5"/><text class="axis-label" x="${x0-6}" y="${y(v)+4}" text-anchor="end">${+v.toFixed(2)}</text>`;}
    svg+=`<text class="axis-title" x="${x0+panelW/2}" y="${top-16}" text-anchor="middle">${esc(modelName(p.m.model))} · batch ${p.m.batch}</text>`;
    svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(0)}" y2="${y(0)}" stroke="#7d8f88"/>`;
    workloadKeys.forEach((k,i)=>{
      const side=p.w.platforms[k],st=platformStyle[k],cx=x0+slot*(i+.5),bx=cx-bar/2;
      svg+=`<text class="axis-label" x="${cx}" y="${top+plotH+18}" text-anchor="middle">${esc(st.label)}</text>`;
      if(!side)return;
      svg+=`<rect x="${bx}" y="${y(side.prefill_s)}" width="${bar}" height="${y(0)-y(side.prefill_s)}" fill="${prefillColor}"/>`;
      svg+=`<rect x="${bx}" y="${y(side.total_s)}" width="${bar}" height="${y(side.prefill_s)-y(side.total_s)}" fill="${st.color}" stroke="#fff" stroke-width="1"/>`;
      svg+=`<text class="axis-label" x="${cx}" y="${y(side.total_s)-6}" text-anchor="middle">${seconds(side.total_s)} s</text>`;
      svg+=`<rect class="result-hit" data-model="${wl.models.indexOf(p.m)}" data-platform="${k}" x="${bx-2}" y="${y(side.total_s)-18}" width="${bar+4}" height="${y(0)-y(side.total_s)+18}" fill="transparent" tabindex="0" role="img" aria-label="${esc(st.label)}, ${esc(modelName(p.m.model))}: prefill ${seconds(side.prefill_s)} s, decode ${seconds(side.decode_s)} s"/>`;
    });
  });
  return `<div class="chart-frame"><svg class="sweep-svg" id="${id}" viewBox="0 0 ${width} ${height}" role="group" aria-label="${esc(workloadNames[name])} end-to-end latency">${svg}</svg><div id="${id}-tooltip" class="results-tooltip" hidden></div></div>`;
}

function workloadCurves(wl,name){
  const width=980,left=58,gap=34,top=30,plotH=200,bottom=44,height=top+plotH+bottom;
  const panels=wl.models.map(m=>({m,w:m.workloads[name]})).filter(p=>p.w);
  const panelW=(width-left-gap*(panels.length-1)-8)/panels.length;
  let svg=`<text class="axis-title" transform="translate(13 ${top+plotH/2}) rotate(-90)" text-anchor="middle">Elapsed time (s)</text>`;
  panels.forEach((p,pi)=>{
    const x0=left+pi*(panelW+gap),out=p.w.output_tokens,max=Math.max(...workloadKeys.map(k=>p.w.platforms[k]?.total_s||0))*1.08;
    const {step,top:ymax}=niceAxis(max),y=v=>top+plotH*(1-v/ymax),x=t=>x0+(panelW-46)*t/out;
    for(let v=0;v<=ymax*(1+1e-9);v+=step){svg+=`<line x1="${x0}" x2="${x0+panelW-46}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e9e5"/><text class="axis-label" x="${x0-6}" y="${y(v)+4}" text-anchor="end">${+v.toFixed(1)}</text>`;}
    [0,.5,1].forEach(f=>svg+=`<text class="axis-label" x="${x(out*f)}" y="${top+plotH+18}" text-anchor="middle">${f?kTokens(out*f):'0'}</text>`);
    svg+=`<text class="axis-title" x="${x0+(panelW-46)/2}" y="${top+plotH+36}" text-anchor="middle">Output tokens · ${esc(modelName(p.m.model))}</text>`;
    const same=JSON.stringify(p.w.platforms.rubin?.curve)===JSON.stringify(p.w.platforms.duplex?.curve);
    const ends=[];
    workloadKeys.forEach(k=>{
      const side=p.w.platforms[k],st=platformStyle[k];if(!side)return;
      const d=`M${x(0)} ${y(0)}`+side.curve.map(([n,t])=>`L${x(n)} ${y(side.prefill_s+t)}`).join('');
      svg+=`<path d="${d}" fill="none" stroke="${st.color}" stroke-width="${k==='cascade'?3:2}" ${k==='duplex'&&same?'stroke-dasharray="5 4"':''} stroke-linejoin="round"/>`;
      if(!(k==='duplex'&&same))ends.push([y(side.total_s),`${seconds(side.total_s)} s`]);
    });
    ends.sort((a,b)=>b[0]-a[0]);for(let i=1;i<ends.length;i++)ends[i][0]=Math.min(ends[i][0],ends[i-1][0]-12);
    ends.forEach(([yy,label])=>svg+=`<text class="axis-label" x="${x(out)+4}" y="${yy+4}">${esc(label)}</text>`);
  });
  return `<div class="chart-frame"><svg class="sweep-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(workloadNames[name])} cumulative latency">${svg}</svg></div>`;
}

function workloadSection(wl){
  const legend=`<span><i style="background:${prefillColor}"></i>Prefill · one Rubin (every platform)</span>`+workloadKeys.map(k=>`<span><i style="background:${platformStyle[k].color}"></i>Decode · ${esc(platformStyle[k].label)}</span>`).join('');
  const lines=`<span><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="${platformStyle.rubin.color}" stroke-width="2"/></svg>Rubin</span><span><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="${platformStyle.duplex.color}" stroke-width="2" stroke-dasharray="5 4"/></svg>Duplex (dashed where it equals Rubin)</span><span><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="${platformStyle.cascade.color}" stroke-width="3"/></svg>CASCADE</span>`;
  const figs=Object.keys(workloadNames).filter(n=>wl.models.some(m=>m.workloads[n])).map(n=>{
    const w=wl.models.find(m=>m.workloads[n]).workloads[n];
    return `<h3>${esc(workloadNames[n])} · ${num(w.input_tokens)} in, ${num(w.output_tokens)} out</h3><figure class="results-chart"><div class="results-legend breakdown-legend">${legend}</div>${workloadBars(`workload-${n}`,wl,n)}</figure>`+
      (n==='decode_heavy'?`<figure class="results-chart"><div class="results-legend">${lines}</div>${workloadCurves(wl,n)}<figcaption>Cumulative latency: prefill, then the elapsed time after each output token.</figcaption></figure>`:'');
  }).join('');
  const rows=wl.models.flatMap(m=>Object.entries(m.workloads).flatMap(([n,w])=>workloadKeys.filter(k=>w.platforms[k]).map(k=>{
    const s=w.platforms[k];
    return `<tr><td>${esc(modelName(m.model))}</td><td>${esc(workloadNames[n])}</td><td>${esc(platformStyle[k].label)}${s.mapping?` (${esc(s.mapping.toUpperCase())})`:''}</td><td>${s.prefill_s.toFixed(3)}</td><td>${s.decode_s.toFixed(3)}</td><td><strong>${s.total_s.toFixed(3)}</strong></td><td>${(100*s.prefill_s/s.total_s).toFixed(2)}%</td><td>${(1e3*s.decode_s/w.decode_steps).toFixed(3)}</td></tr>`;}))).join('');
  const table=`<details class="results-definitions"><summary>Every workload: prefill, decode and total seconds</summary><div class="results-table-wrap"><table class="results-table"><thead><tr><th>Model</th><th>Workload</th><th>Decode platform</th><th>Prefill (s)</th><th>Decode (s)</th><th>Total (s)</th><th>Prefill share</th><th>Decode ms / token</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
  return `<section id="workload-section"><p class="eyebrow">EVALUATION SPECIFICATION 2026-11-04 · 5.6</p><h2>Workload sensitivity with prefill–decode disaggregation</h2>
    <p class="results-lede">Prefill runs on one Rubin for every platform (the batch's prompts in one pass, roofline); decode runs on one device of each platform: one Rubin GPU, one Rubin + Duplex (Logic-PIM), one CASCADE-S-128-8Hi package (2D mapping, faster than TP16 here). End-to-end latency = prefill + decode; KV handoff is outside the specification's sum. Batch 32 (GLM-4.5-Air 8). Rubin and Duplex price every decode step; CASCADE's step time is piecewise affine in the context (one line per range, apart from short stretches of up to about 1 µs where the schedule takes another order), so its ~25K decode steps are summed from the pieces through 22–261 simulated contexts per range; stretches no simulated context hit are bounded below 0.011% of the decode time. At 22 TB/s Logic-PIM is no faster than the xPU, so Duplex equals Rubin.</p>
    ${figs}${table}</section>`;
}

function wireWorkloads(wl){
  Object.keys(workloadNames).forEach(n=>{
    const tooltip=$(`workload-${n}-tooltip`);if(!tooltip)return;
    const frame=tooltip.parentElement;
    const show=el=>{
      const m=wl.models[+el.dataset.model],w=m.workloads[n];
      const lines=workloadKeys.filter(k=>w.platforms[k]).map(k=>{const s=w.platforms[k],st=platformStyle[k];
        const row=`<span style="color:${st.color}">●</span> ${esc(st.label)}: ${s.total_s.toFixed(3)} s = prefill ${s.prefill_s.toFixed(3)} + decode ${s.decode_s.toFixed(3)}`;
        return k===el.dataset.platform?`<strong>${row}</strong>`:row;});
      tooltip.innerHTML=`<strong>${esc(modelName(m.model))} · ${esc(workloadNames[n])}</strong><br>${lines.join('<br>')}`;
      placeTooltip(tooltip,frame,el,18);
    };
    frame.querySelectorAll('.result-hit').forEach(el=>hover(el,show,tooltip));
  });
}

function renderResults(){
  const mount=$('results-workspace');
  if(state.step!==3)return;
  const index=window.CASCADE_INDEX,results=index?.results,multi=index?.multi_device,spec=index?.spec,sweeps=index?.model_sweeps;
  Object.keys(charts).forEach(id=>delete charts[id]);
  const single=results?.rows.length?singleDeviceSection(results):'';
  const models=sweeps?.length?modelSweepSection(sweeps):'';
  const specified=spec?.rows.length?specSection(spec):'';
  const several=multi?.rows.length?multiDeviceSection(multi):'';
  const ablation=index?.ablation?.models?.length?ablationSection(index.ablation):'';
  const workloads=index?.workloads?.models?.length?workloadSection(index.workloads):'';
  const empty=single||models||specified||several||ablation||workloads?'':'<p class="eyebrow">04 / RESULTS</p><h2>Results</h2><p>No comparison was exported with this demo. Export with <code>--comparison ARRAY=comparison.json</code>, <code>--model-sweep sweep.json</code>, <code>--spec-comparison comparison.json</code> or <code>--multi-device comparison.json</code>.</p>';
  const sections=[single,models,specified,ablation,workloads,several].filter(Boolean).join('<hr class="results-divider">');
  mount.innerHTML=`<div class="results-panel">${empty}${sections}${renderBreakdown()}</div>`;
  wireBreakdown();
  if(single)wireSingleDevice(results);
  if(models)wireModelSweeps(sweeps);
  if(specified)wireSpec(spec);
  if(ablation)wireAblation(index.ablation);
  if(workloads)wireWorkloads(index.workloads);
  wireCharts();wireMetricSwitch();
}

// CASCADE breakdown of one batch: operator groups per layer and step totals versus one GPU.
const breakdownGroups = {
  norm:['RMSNorm','#2a78d6'], qkv:['QKV projection, RoPE, KV append','#eb6834'],
  attention:['Attention','#1baf7a'], o_projection:['O projection + bias','#eda100'],
  tp_sum:['TP all-reduce','#e87ba4'], router:['Router + dispatch','#008300'],
  experts:['Experts (up/gate, SwiGLU, down, combine)','#6250d6'], residual:['Residual adds','#e34948']
};
const stepCategories = {...Object.fromEntries(Object.entries(breakdownGroups).map(([k,v])=>[k,v[0]])),
  pp:'PP relay + stage broadcast', lm_head:'LM head and logit transfers', host:'Host input / output'};
const us = x => x===null||x===undefined ? '—' : (x*1e6).toFixed(1);

function operatorLabel(key){
  const op=Object.values(D.operators).find(o=>o.key===key);
  if(!op)return key;
  const layer=op.layer_id===null?null:D.stages.flatMap(s=>s.blocks).find(b=>b.index===op.layer_id);
  try{return describeOperator(op,D.config.model,layer||D.stages[0].blocks[0],layer?null:(op.key.startsWith('input.')?'input':'output')).label;}
  catch(e){return key;}
}

function breakdownChart(b){
  const rows=b.layers,width=760,left=78,right=24,top=8,row=16,plotW=width-left-right,height=top+rows.length*row+40;
  const totals=rows.map(r=>b.groups.reduce((s,g)=>s+r.seconds[g],0)),max=Math.max(...totals);
  const step=[5,10,20,25,50,100,200,250,500,1000,2000,2500,5000].find(s=>max*1e6/s<=8)||Math.ceil(max*1e6/8),xmax=Math.ceil(max*1e6/step)*step;
  const x=v=>left+plotW*v*1e6/xmax;
  let svg='<title>Wall time of each operator group in every layer</title>';
  for(let v=0;v<=xmax;v+=step)svg+=`<line x1="${x(v/1e6)}" x2="${x(v/1e6)}" y1="${top}" y2="${top+rows.length*row}" stroke="#e3e9e5"/><text class="axis-label" x="${x(v/1e6)}" y="${top+rows.length*row+16}" text-anchor="middle">${v}</text>`;
  svg+=`<text class="axis-title" x="${left+plotW/2}" y="${height-4}" text-anchor="middle">Wall time per layer (µs)</text>`;
  rows.forEach((r,i)=>{
    const y=top+i*row;let start=0;
    if(i&&D.stages.some(s=>s.layers[0]===r.layer))svg+=`<line x1="${left-74}" x2="${left+plotW}" y1="${y}" y2="${y}" stroke="#9fb3a8" stroke-dasharray="3 3"/>`;
    svg+=`<text class="axis-label" x="${left-8}" y="${y+12}" text-anchor="end">L${r.layer+1} · ${r.full_attention?'full':'window'}</text>`;
    b.groups.forEach(g=>{
      const value=r.seconds[g];if(!value)return;
      svg+=`<rect class="breakdown-hit" data-layer="${r.layer}" data-group="${g}" x="${x(start)}" y="${y+2}" width="${Math.max(.5,x(start+value)-x(start))}" height="${row-4}" fill="${breakdownGroups[g][1]}" stroke="#fff" stroke-width="1" tabindex="0" role="img" aria-label="Layer ${r.layer+1}, ${esc(breakdownGroups[g][0])}: ${us(value)} µs"/>`;
      start+=value;
    });
  });
  const legend=b.groups.map(g=>`<span><i style="background:${breakdownGroups[g][1]}"></i>${esc(breakdownGroups[g][0])}</span>`).join('');
  return `<figure class="results-chart"><div class="results-legend breakdown-legend">${legend}</div><div class="chart-frame"><svg id="breakdown-svg" viewBox="0 0 ${width} ${height}" role="group" aria-label="Operator group wall time per layer">${svg}</svg><div id="breakdown-tooltip" class="results-tooltip" hidden></div></div><figcaption>Dashed lines: PP stage boundaries.</figcaption></figure>`;
}

function breakdownTables(b){
  const cascadeSum=b.categories.reduce((s,c)=>s+c.cascade_s,0),gpu=b.gpu;
  const gpuSum=gpu?b.categories.reduce((s,c)=>s+(c.gpu_s||0),0):null;
  const rows=b.categories.map(c=>`<tr><td>${esc(stepCategories[c.id])}</td><td>${us(c.cascade_s)}</td><td>${(100*c.cascade_s/cascadeSum).toFixed(1)}%</td>${gpu?`<td>${c.gpu_s?us(c.gpu_s):'—'}</td><td>${c.gpu_s?(100*c.gpu_s/gpuSum).toFixed(1)+'%':'—'}</td><td>${c.gpu_s?(c.gpu_s/c.cascade_s).toFixed(2)+'×':'—'}</td>`:''}</tr>`).join('');
  const latency=b.latency_s??D.summary.latency_s;
  const category=`<div class="results-table-wrap"><table class="results-table"><thead><tr><th>Category (whole step)</th><th>CASCADE (µs)</th><th>Share</th>${gpu?`<th>${esc(gpu.name)} GPU (µs)</th><th>Share</th><th>Speedup (GPU / CASCADE)</th>`:''}</tr></thead><tbody>${rows}<tr><td><strong>Step latency</strong></td><td><strong>${us(latency)}</strong></td><td></td>${gpu?`<td><strong>${us(gpu.latency_s)}</strong></td><td></td><td><strong>${(gpu.latency_s/latency).toFixed(2)}×</strong></td>`:''}</tr></tbody></table></div>`;
  const operators=[...b.operators].sort((a,c)=>Object.keys(stepCategories).indexOf(a.category)-Object.keys(stepCategories).indexOf(c.category)||c.total_s-a.total_s);
  const detail=`<details class="results-definitions"><summary>Every operator (${operators.length})</summary><div class="results-table-wrap"><table class="results-table"><thead><tr><th>Operator</th><th>Category</th><th>Window layer mean (µs)</th><th>Full layer mean (µs)</th><th>Whole step (µs)</th></tr></thead><tbody>${operators.map(o=>`<tr><td>${esc(operatorLabel(o.key))}</td><td>${esc(stepCategories[o.category])}</td><td>${us(o.window_mean_s)}</td><td>${us(o.full_mean_s)}</td><td>${us(o.total_s)}</td></tr>`).join('')}</tbody></table></div></details>`;
  return category+detail;
}

// Breakdowns of this array's batch sweep (runs.js breakdowns), or only the loaded run's.
function breakdownChoices(){
  const list=window.CASCADE_INDEX?.breakdowns?.[RUN?.id];
  return list?.length?list:(D.breakdown?[{...D.breakdown,batch:D.breakdown.batch??D.config.batch}]:[]);
}
function selectedBreakdown(){
  const list=breakdownChoices();
  return list.find(b=>b.batch===state.breakdownBatch)||list.find(b=>b.batch===D.config.batch)||list[0];
}

function renderBreakdown(){
  const list=breakdownChoices(),b=selectedBreakdown();if(!b)return '';
  const array=`${HW.rows}×${HW.columns} · TP${TP} / PP${D.stages.length}`;
  const picker=list.length>1?`<label class="breakdown-batch">Batch <select id="breakdown-batch">${list.map(x=>`<option value="${x.batch}"${x.batch===b.batch?' selected':''}>${x.batch}</option>`).join('')}</select></label>`:'';
  const microbatches=b.microbatch_size?b.batch/b.microbatch_size:1;
  const note=microbatches>1?`<p class="results-lede">Batch ${b.batch} runs ${microbatches} microbatches of ${b.microbatch_size}. PP stages work on different microbatches at once, so the layer times add up to more than the ${us(b.latency_s)} µs step.</p>`:'';
  return `<div class="breakdown-heading"><h3>CASCADE breakdown · ${esc(array)} · batch ${b.batch} · ${num(D.config.context_tokens/1000)}K</h3>${picker}</div>${note}${breakdownChart(b)}${breakdownTables(b)}`;
}

function wireBreakdown(){
  const picker=$('breakdown-batch');
  if(picker)picker.onchange=()=>{state.breakdownBatch=+picker.value;renderResults();$('breakdown-batch')?.focus();};
  const tooltip=$('breakdown-tooltip');if(!tooltip)return;
  const frame=tooltip.parentElement,b=selectedBreakdown();
  const show=el=>{
    const layer=b.layers.find(r=>r.layer===+el.dataset.layer),group=el.dataset.group;
    const total=b.groups.reduce((s,g)=>s+layer.seconds[g],0);
    tooltip.innerHTML=`<strong>Layer ${layer.layer+1} · ${layer.full_attention?'full':'window'} attention</strong><br>${esc(breakdownGroups[group][0])}: ${us(layer.seconds[group])} µs (${(100*layer.seconds[group]/total).toFixed(1)}%)<br>Layer total ${us(total)} µs`;
    const box=el.getBoundingClientRect(),outer=frame.getBoundingClientRect();
    tooltip.hidden=false;
    tooltip.style.left=Math.min(box.left-outer.left+box.width/2,outer.width-tooltip.offsetWidth-4)+'px';
    tooltip.style.top=Math.max(0,box.top-outer.top-tooltip.offsetHeight-6)+'px';
  };
  frame.querySelectorAll('.breakdown-hit').forEach(el=>{
    el.onmouseenter=()=>show(el);el.onfocus=()=>show(el);
    el.onmouseleave=()=>{tooltip.hidden=true;};el.onblur=()=>{tooltip.hidden=true;};
  });
}
