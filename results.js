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
    <p class="results-lede">GPT-OSS-120B decode, FP16 weights and KV on both sides. Speedup = GPU step latency / CASCADE steady-state period.</p>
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

// Multi-device: AMMA+Rubin and CASCADE against N Rubin GPUs in one TP group, from a
// compare_amma_baseline export (runs.js multi_device). Values are as recorded.
const multiSeries = [
  {id:'amma', side:'amma_rubin', speedup:'amma_speedup', label:'AMMA+Rubin', color:'#e34948'},
  {id:'cascade', side:'cascade', speedup:'cascade_speedup', label:'CASCADE 4×4 (PP over devices)', color:'#2a78d6'}
];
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

function multiChart(multi){
  const panels=multiPanels(multi);
  const values=multiRows(multi).flatMap(r=>multiSeries.map(s=>r[s.speedup])).filter(v=>v!==null&&v!==undefined);
  const width=980,left=48,gap=36,top=30,bottom=50,plotH=240,height=top+plotH+bottom,bar=22,space=2;
  const panelW=(width-left-gap*(panels.length-1)-8)/panels.length;
  const ymax=Math.max(1.5,Math.ceil(Math.max(...values)*1.1/.5)*.5),y=v=>top+plotH*(1-v/ymax);
  let svg=`<title>Token throughput over N Rubin GPUs with tensor parallelism</title>`;
  for(let v=0;v<=ymax+1e-9;v+=.5)svg+=`<text class="axis-label" x="${left-8}" y="${y(v)+4}" text-anchor="end">${v.toFixed(1)}×</text>`;
  panels.forEach((panel,pi)=>{
    const x0=left+pi*(panelW+gap),slot=panelW/panel.rows.length;
    for(let v=0;v<=ymax+1e-9;v+=.5)svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e9e5"/>`;
    svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(1)}" y2="${y(1)}" stroke="#7d8f88" stroke-width="1.5" stroke-dasharray="5 4"/>`;
    svg+=`<text class="axis-title" x="${x0+panelW/2}" y="${top-12}" text-anchor="middle">${esc(panel.title)}</text>`;
    // At the left edge: the first group sits in the middle of its slot, so the label stays clear of bars.
    if(pi===0)svg+=`<text class="axis-label" x="${x0+4}" y="${y(1)-6}">Rubin TP-N (1×)</text>`;
    panel.rows.forEach((r,i)=>{
      // AMMA+Rubin needs two devices: a one-device group draws only the systems it has.
      const shown=multiSeries.filter(s=>r[s.side].status!=='N/A');
      const center=x0+slot*(i+.5),group=shown.length*bar+(shown.length-1)*space;
      svg+=`<text class="axis-label" x="${center}" y="${top+plotH+18}" text-anchor="middle">${esc(panel.tick(r))}</text>`;
      shown.forEach((s,k)=>{
        const bx=center-group/2+k*(bar+space),v=r[s.speedup],side=r[s.side];
        if(v!==null&&v!==undefined){
          const rad=Math.min(4,y(0)-y(v));
          svg+=`<path d="M${bx} ${y(0)}V${y(v)+rad}Q${bx} ${y(v)} ${bx+rad} ${y(v)}H${bx+bar-rad}Q${bx+bar} ${y(v)} ${bx+bar} ${y(v)+rad}V${y(0)}Z" fill="${s.color}"/>`;
        }else{
          // "OOM" is wider than a bar: start it at the slot so it runs into the gap, not the neighbour.
          svg+=side.status==='OOM'?`<text class="axis-label" x="${bx+1}" y="${y(0)-6}">OOM</text>`:
            `<text class="axis-label" x="${bx+bar/2}" y="${y(0)-6}" text-anchor="middle">–</text>`;
        }
        const top_=Math.min(y(v??0),y(0)-28);
        svg+=`<rect class="result-hit" data-panel="${pi}" data-index="${i}" data-series="${s.id}" x="${bx-4}" y="${top_-6}" width="${bar+8}" height="${y(0)-top_+6}" fill="transparent" tabindex="0" role="img" aria-label="${esc(s.label)}, ${esc(panel.tick(r))}: ${v===null||v===undefined?side.status:ratio(v)}"/>`;
      });
    });
    svg+=`<line x1="${x0}" x2="${x0+panelW}" y1="${y(0)}" y2="${y(0)}" stroke="#7d8f88"/>`;
  });
  svg+=`<text class="axis-title" x="${left+(width-left)/2}" y="${height-6}" text-anchor="middle">Devices</text>`;
  const legend=multiSeries.map(s=>`<span><i style="background:${s.color}"></i>${esc(s.label)}</span>`).join('');
  return `<figure class="results-chart"><div class="results-legend breakdown-legend">${legend}</div><div class="chart-frame"><svg id="multi-svg" viewBox="0 0 ${width} ${height}" role="group" aria-label="Token throughput over N Rubin GPUs versus device count">${svg}</svg><div id="multi-tooltip" class="results-tooltip" hidden></div></div><figcaption>Bars: token throughput / Rubin TP-N token throughput. AMMA+Rubin needs at least two devices; –: no saved run in this export.</figcaption></figure>`;
}

function multiTables(multi){
  const rows=multiRows(multi).sort((a,b)=>a.devices-b.devices);
  const rate=side=>side.status==='N/A'?'—':side.status!=='ok'?esc(side.status):num(Math.round(side.throughput_tokens_per_s));
  const speedup=v=>v===null||v===undefined?'—':ratio(v);
  const tpj=v=>v===null||v===undefined?'—':v.toFixed(2);
  const label=r=>`<td>${r.devices}</td><td>${num(r.context_tokens)}</td>`;
  const speed=`<div class="results-table-wrap"><table class="results-table"><thead><tr><th>Devices</th><th>Past tokens</th><th>Rubin TP-N (tokens/s)</th><th>AMMA+Rubin (tokens/s)</th><th>Comm. share</th><th>AMMA+Rubin speedup</th><th>CASCADE (tokens/s)</th><th>Batches in flight</th><th>CASCADE speedup</th><th>Rubin PP-N (tokens/s)</th></tr></thead><tbody>${rows.map(r=>`<tr>${label(r)}<td>${rate(r.rubin_tp)}</td><td>${rate(r.amma_rubin)}</td><td>${r.amma_rubin.communication_share==null?'—':(100*r.amma_rubin.communication_share).toFixed(1)+'%'}</td><td><strong>${speedup(r.amma_speedup)}</strong></td><td>${rate(r.cascade)}</td><td>${r.cascade.batches_in_flight??'—'}</td><td><strong>${speedup(r.cascade_speedup)}</strong></td><td>${rate(r.rubin_pp)}</td></tr>`).join('')}</tbody></table></div>`;
  const energy=`<div class="results-table-wrap"><table class="results-table"><thead><tr><th>Devices</th><th>Past tokens</th><th>Rubin TP-N</th><th>AMMA+Rubin</th><th>CASCADE</th></tr></thead><tbody>${rows.map(r=>`<tr>${label(r)}<td>${tpj(r.rubin_tp.tokens_per_joule)}</td><td>${tpj(r.amma_rubin.tokens_per_joule)}</td><td>${tpj(r.cascade.tokens_per_joule)}</td></tr>`).join('')}</tbody></table></div>`;
  return `<h3>Token throughput over Rubin TP-N</h3>${speed}<h3>Tokens/J</h3><p class="results-lede">Throughput / the TDP of every device: ${esc(multi.amma)} ${num(multi.amma_tdp_watts)} W, ${esc(multi.gpu)} ${num(multi.gpu_tdp_watts)} W.</p>${energy}`;
}

function multiDeviceSection(multi){
  const gpu=esc(multi.gpu.replace(/^./,c=>c.toUpperCase()));
  return `<p class="eyebrow">CAL FIG. 5(E)–(H) · MULTI-DEVICE</p><h2>AMMA+Rubin and CASCADE versus N ${gpu} GPUs</h2>
    <p class="results-lede">Token throughput relative to N ${gpu} GPUs with tensor parallelism, batch ${multi.rows[0].batch}. AMMA+Rubin runs attention on N/2 AMMA devices and MoE on N/2 ${gpu} GPUs, one batch at a time; CASCADE pipelines the layers over N devices with several batches in flight.</p>
    ${multiChart(multi)}
    ${multiTables(multi)}`;
}

function wireMultiDevice(multi){
  const panels=multiPanels(multi),tooltip=$('multi-tooltip');
  if(!tooltip)return;
  const frame=tooltip.parentElement;
  const show=el=>{
    const r=panels[+el.dataset.panel].rows[+el.dataset.index],s=multiSeries.find(x=>x.id===el.dataset.series),side=r[s.side];
    const value=r[s.speedup];
    tooltip.innerHTML=`<strong>${esc(s.label)}</strong> · ${r.devices} device${r.devices>1?'s':''} · ${kTokens(r.context_tokens)}<br>`+
      (value===null||value===undefined?(side.status==='OOM'?'Out of memory':'No saved run in this export'):`${ratio(value)} · ${num(Math.round(side.throughput_tokens_per_s))} tokens/s`)+
      (side.batches_in_flight>1?`<br>${side.batches_in_flight} batches in flight`:'')+
      (r.rubin_tp.status==='ok'?`<br>Rubin TP${r.devices} ${num(Math.round(r.rubin_tp.throughput_tokens_per_s))} tokens/s`:'')+
      (s.id==='amma'&&side.communication_share!=null?`<br>Communication ${(100*side.communication_share).toFixed(1)}% of the step`:'');
    placeTooltip(tooltip,frame,el);
  };
  frame.querySelectorAll('.result-hit').forEach(el=>hover(el,show,tooltip));
}

function renderResults(){
  const mount=$('results-workspace');
  if(state.step!==3)return;
  const results=window.CASCADE_INDEX?.results,multi=window.CASCADE_INDEX?.multi_device;
  const single=results?.rows.length?singleDeviceSection(results):'';
  const several=multi?.rows.length?multiDeviceSection(multi):'';
  const empty=single||several?'':'<p class="eyebrow">04 / RESULTS</p><h2>Results</h2><p>No comparison was exported with this demo. Export with <code>--comparison ARRAY=comparison.json</code> or <code>--multi-device comparison.json</code>.</p>';
  mount.innerHTML=`<div class="results-panel">${empty}${single}${single&&several?'<hr class="results-divider">':''}${several}${renderBreakdown()}</div>`;
  wireBreakdown();
  if(single)wireSingleDevice(results);
  if(several)wireMultiDevice(multi);
}

// CASCADE breakdown of one batch: operator groups per layer and step totals versus one GPU.
const breakdownGroups = {
  norm:['RMSNorm','#2a78d6'], qkv:['QKV projection, RoPE, KV append','#eb6834'],
  attention:['Attention','#1baf7a'], o_projection:['O projection + bias','#eda100'],
  tp_sum:['TP all-reduce','#e87ba4'], router:['Router + dispatch','#008300'],
  experts:['Experts (up/gate, SwiGLU, down, combine)','#6250d6'], residual:['Residual adds','#e34948']
};
const stepCategories = {...Object.fromEntries(Object.entries(breakdownGroups).map(([k,v])=>[k,v[0]])),
  pp:'PP relay + stage broadcast', lm_head:'LM head + vocabulary gather', host:'Host input / output'};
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
