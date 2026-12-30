'use strict';
const el = id => document.getElementById(id);
const weekdays = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];
const sum = a => a.reduce((s,v)=>s+v,0);
const fmt = n => n.toLocaleString('en-US');
// Standard normal distribution function (Abramowitz and Stegun 7.1.26, error below 2e-7).
function phi(x) {
  const t=1/(1+0.3275911*Math.abs(x)/Math.SQRT2);
  const y=1-((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x/2);
  return x>=0?(1+y)/2:(1-y)/2;
}
// Chance that the day's count exceeds capacity, from the ARMA forecast and its standard error.
const chance = (mean,sd,cap) => sd>0 ? 1-phi((cap+0.5-mean)/sd) : (mean>cap+0.5?1:0);
const pct = p => p<0.005?'<1%':p>0.995?'>99%':Math.round(p*100)+'%';
let observations, forecastRows, download;
async function load(name) {
  const response = await fetch('data/'+name+'.csv');
  if(!response.ok) throw Error('Missing data');
  const [header,...rows] = (await response.text()).trim().split(/\r?\n/);
  const keys=header.split(',');
  return rows.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[keys[i],v])));
}
function current() {
  return forecastRows.filter(r=>r.area===el('area').value && r.category===el('category').value);
}
function resetCap() {
  const filtered=observations.filter(r=>['area','category'].every(k=>el(k).value==='All'||r[k]===el(k).value)&&r.date>='2025-03-03');
  el('cap').value = Math.round(sum(filtered.map(r=>Number(r.count)))/28);
  render();
}
function render() {
  const valid = el('cap').checkValidity();
  el('loading').hidden = valid;
  el('loading').textContent = valid?'':'Enter a whole daily capacity from 0 to 9,999.';
  el('results').hidden = !valid;
  if(!valid) return;
  const data=current(), test=data.filter(r=>r.phase==='test');
  const cap=Number(el('cap').value), method=el('method').value;
  const plan=data.filter(r=>r.phase==='forecast').map((r,i)=>{
    const n=Math.round(Number(r[method])), mean=Number(r.arma), sd=Number(r.sd);
    return {day:weekdays[i],date:r.date,n,excess:Math.max(n-cap,0),spare:Math.max(cap-n,0),
      p:chance(mean,sd,cap),upper:Math.max(0,Math.ceil(mean+1.2816*sd))};
  });
  const arma=method==='arma';
  const peak=plan.reduce((a,b)=>a.n>=b.n?a:b);
  const scale=Math.max(1,peak.n,cap)*1.04;
  const pos=n=>(n/scale*100).toFixed(3)+'%';
  el('total').textContent=fmt(sum(plan.map(p=>p.n)));
  el('extra').textContent=fmt(sum(plan.map(p=>p.excess)));
  el('days').textContent=plan.filter(p=>p.excess>0).length+' / 7';
  el('peak').textContent=peak.day+' · '+fmt(peak.n);
  el('bars').innerHTML=plan.map(p=>'<div class="bar"><span>'+p.day+'</span><div class="track"><i style="width:'+pos(p.n-p.excess)+'"></i><i style="width:'+pos(p.excess)+'"></i><em style="left:'+pos(cap)+'"></em></div><b>'+p.n+'</b></div>').join('');
  el('take').textContent=peak.excess?'The largest gap is '+peak.excess+' requests on '+peak.day+'. A capacity of '+peak.n+' per day would cover all seven point forecasts.':'At this capacity, the plan covers every expected daily count. The smallest buffer is '+peak.spare+' on '+peak.day+'.';
  const expected=sum(plan.map(p=>p.p)), safe=Math.max(...plan.map(p=>p.upper));
  el('risk').textContent=arma?'Allowing for forecast error, expect about '+expected.toFixed(1)+' overloaded day'+(expected.toFixed(1)==='1.0'?'':'s')+' this week (the daily chances below, added up). A capacity of '+fmt(safe)+' per day would cover the upper 90% bound of every day.':'The previous-week forecast has no error model, so it cannot give a chance of overload. Choose Weekday + ARMA to see one.';
  el('chance-head').textContent=arma?'Chance over':'Chance over (ARMA only)';
  const err=k=>sum(test.map(r=>Math.abs(r.actual-r[k])))/test.length;
  const a=err('arma'), b=err('baseline');
  el('scores').innerHTML='<div>Weekday + ARMA<b>'+a.toFixed(2)+'</b></div><div>Previous week<b>'+b.toFixed(2)+'</b></div>';
  el('verdict').textContent=Math.abs(a-b)<0.005?'The methods tied to two decimals.':(a<b?'Weekday + ARMA':'Previous week')+' reduced the average error by '+Math.abs(a-b).toFixed(2)+' requests per day for this selection.';
  el('rows').replaceChildren();
  for(const p of plan){
    const row=el('rows').insertRow();
    const date=new Date(p.date+'T00:00:00Z').toLocaleDateString('en-GB',{day:'numeric',month:'short',timeZone:'UTC'});
    for(const text of [p.day+', '+date,p.n,cap,p.excess,p.spare,arma?pct(p.p):'–'])row.insertCell().textContent=text;
    if(p.excess)row.cells[3].className='over';
  }
  const csv=[['date','area','service','method','requests','capacity','excess','spare','chance_over'],...plan.map(p=>[p.date,el('area').value,el('category').value,method,p.n,cap,p.excess,p.spare,arma?p.p.toFixed(3):''])].map(row=>row.join(',')).join('\r\n');
  if(download) URL.revokeObjectURL(download);
  download=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  el('export').href=download;
  el('export').download='capacity-'+el('area').value+'-'+el('category').value+'.csv';
}
Promise.all([load('requests'),load('forecasts')]).then(data=>{
  [observations,forecastRows]=data;
  el('area').onchange=el('category').onchange=resetCap;
  el('method').onchange=el('cap').oninput=render;
  el('reset').onclick=()=>{for(const id of ['area','category','method'])el(id).selectedIndex=0;resetCap();};
  resetCap();
}).catch(()=>{el('results').hidden=true;el('loading').hidden=false;el('loading').textContent='Unable to load the planning data. Reload this page from a web server.';});
