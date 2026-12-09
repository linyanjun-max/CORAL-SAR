/** Dependency-free CPU replay of the CORAL frozen exports. No model/image I/O. */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
const HERE=path.dirname(fileURLToPath(import.meta.url));
const POLICIES=['protected','K2','crop_geometry','pool','geometry'];
const ARMS=['K2','crop_geometry','pool','geometry'];
const AP=['AP50','AP75','AP50_95','filtered_AP50'];
const CONTRAST={geometry_per_crop:[-1,1,0,0],geometry_pooled:[0,0,-1,1],geometry_vs_K2:[-1,0,0,1],sharing_score:[-1,0,1,0],sharing_geometry:[0,-1,0,1],interaction:[1,-1,-1,1]};
const need=(x,m)=>{if(!x)throw Error(m);};
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
const encode=x=>Buffer.from(JSON.stringify(x)+'\n');
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const sum=a=>a.reduce((x,y)=>x+y,0);
function close(a,b,label){
 if(Array.isArray(b)){need(Array.isArray(a)&&a.length===b.length,label+': array length');b.forEach((v,i)=>close(a[i],v,label+'/'+i));}
 else if(b&&typeof b==='object'){for(const[k,v]of Object.entries(b)){need(k in a,label+': missing '+k);close(a[k],v,label+'/'+k);}}
 else if(typeof b==='number'){need(Number.isFinite(a)&&Math.abs(a-b)<=1e-10+1e-10*Math.max(Math.abs(a),Math.abs(b)),`${label}: ${a} != ${b}`);}
 else need(a===b,label+': unequal value');
}
const area=b=>(b[2]-b[0])*(b[3]-b[1]);
const intersection=(a,b)=>Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
function iou(a,b){const x=intersection(a,b);return x/Math.max(1e-12,area(a)+area(b)-x);}
function weak(a,b){const x=intersection(a,b),aa=Math.max(1,area(a)),ba=Math.max(1,area(b));return x/Math.max(1,aa+ba-x)>=.1||x/aa>=.5;}
function intersect(a,b){const r=[Math.max(a[0],b[0]),Math.max(a[1],b[1]),Math.min(a[2],b[2]),Math.min(a[3],b[3])];return r[0]<r[2]&&r[1]<r[3]?r:null;}
function union(rects){
 const xs=[...new Set(rects.flatMap(r=>[r[0],r[2]]))].sort((a,b)=>a-b);let result=0;
 for(let k=1;k<xs.length;k++){const left=xs[k-1],right=xs[k];let end=-Infinity,length=0;
  for(const[a,b]of rects.filter(r=>r[0]<right&&r[2]>left).map(r=>[r[1],r[3]]).sort((a,b)=>a[0]-b[0]||a[1]-b[1])){length+=Math.max(0,b-Math.max(a,end));end=Math.max(end,b);}
  result+=(right-left)*length;
 }return result;
}
function groups(rows){
 const parent=new Map(),tokens=new Map();
 function find(x){if(!parent.has(x))parent.set(x,x);if(parent.get(x)!==x)parent.set(x,find(parent.get(x)));return parent.get(x);}
 for(const r of rows){const names=[...new Set(r.product.split(';').map(x=>x.trim().replace(/\.SAFE$/,'')).filter(Boolean))].sort();need(names.length,'Missing provenance');tokens.set(r.image_index,names);for(const n of names){const[a,b]=[find(names[0]),find(n)].sort();parent.set(b,a);}}
 const out=new Map();for(const[i,names]of tokens){const g=find(names[0]);if(!out.has(g))out.set(g,[]);out.get(g).push(i);}return out;
}
function allocate(rows,tau,policy){
 need(Number.isFinite(tau),'Finite frozen threshold');const by=new Map(rows.map(r=>[r.image_index,r]));need(by.size===rows.length,'Unique crop IDs');
 const high=new Map(),low=new Map(),chosen={};
 for(const r of rows){need(r.boxes.length===r.scores.length&&r.scores.every(q=>Number.isFinite(q)&&q>=0&&q<=1),'Native candidates');need(r.boxes.every(b=>b.length===4&&b.every(Number.isFinite)&&b[0]<=b[2]&&b[1]<=b[3]),'Finite xyxy boxes');const h=r.scores.map((q,j)=>q>=tau?j:-1).filter(j=>j>=0);high.set(r.image_index,h);low.set(r.image_index,h.length?r.scores.map((q,j)=>q<tau?j:-1).filter(j=>j>=0):[]);chosen[r.image_index]=[...h];}
 const geometric=['crop_geometry','geometry'].includes(policy),batch=['pool','geometry'].includes(policy)?groups(rows):new Map(rows.map(r=>[String(r.image_index),[r.image_index]])),ledger=[];
 for(const[group,ids]of batch){const budget=policy==='protected'?0:sum(ids.map(i=>Math.min(2,low.get(i).length))),pool=[];
  for(const i of ids)for(const j of low.get(i)){const r=by.get(i),overlap=geometric?Math.max(0,...high.get(i).map(h=>iou(r.boxes[j],r.boxes[h]))):0;pool.push({i,j,q:r.scores[j],overlap,active:true});}
  const decisions=[];
  for(let step=1;step<=budget;step++){let best=null,bestU=-Infinity;
   for(const c of pool)if(c.active){const u=c.q*(1-c.overlap);if(!best||u>bestU||(u===bestU&&(c.q>best.q||(c.q===best.q&&(c.i<best.i||(c.i===best.i&&c.j<best.j)))))){best=c;bestU=u;}}
   need(best,'Feasible realized quota');chosen[best.i].push(best.j);best.active=false;decisions.push({step,image_index:best.i,candidate_index:best.j,native_score:best.q,max_iou:best.overlap,utility:bestU});
   if(geometric)for(const c of pool)if(c.active&&c.i===best.i)c.overlap=Math.max(c.overlap,iou(by.get(c.i).boxes[c.j],by.get(best.i).boxes[best.j]));
  }ledger.push({group,crop_ids:ids,budget,decisions});
 }
 for(const[i,h]of high){need(!!chosen[i].length===!!h.length&&h.every(j=>chosen[i].includes(j)),'Protected candidates and alarm identities');}
 need(sum(Object.values(chosen).map(x=>x.length))===sum([...high.values()].map(x=>x.length))+sum(ledger.map(x=>x.budget)),'Exact output count');return [chosen,ledger];
}
function official(rows,selection,filtered=false){
 const ordered=[],matrices=new Map();let count=0;
 for(const r of rows){count+=r.truth.length;const ids=selection[r.image_index].filter(j=>!filtered||!r.oil||r.truth.some(t=>weak(r.boxes[j],t)));matrices.set(r.image_index,{matrix:ids.map(j=>r.truth.map(t=>iou(r.boxes[j],t))),truth:r.truth});ids.forEach((j,k)=>ordered.push({score:r.scores[j],i:r.image_index,j:k}));}
 ordered.sort((a,b)=>b.score-a.score||a.i-b.i||a.j-b.j);const ap=[];
 for(const threshold of [.5,.55,.6,.65,.7,.75,.8,.85,.9,.95]){const taken=new Map(rows.map(r=>[r.image_index,new Set()])),precision=[],recall=[];let cumulative=0;
  ordered.forEach((p,n)=>{const values=matrices.get(p.i).matrix[p.j],used=taken.get(p.i);let best=-1,bestValue=-1;for(let j=0;j<values.length;j++)if(!used.has(j)&&values[j]>bestValue){best=j;bestValue=values[j];}if(best>=0&&bestValue>=threshold){used.add(best);cumulative++;}precision.push(cumulative/(n+1));recall.push(count?cumulative/count:0);});
  for(let n=precision.length-2;n>=0;n--)precision[n]=Math.max(precision[n],precision[n+1]);let total=0,index=0;
  for(let grid=0;grid<=100;grid++){while(index<recall.length&&recall[index]<grid/100)index++;if(index<precision.length)total+=precision[index];}ap.push(total/101);
 }return {AP50:ap[0],AP75:ap[5],AP50_95:mean(ap)};
}
function evaluate(rows,selected){
 const report={strict:0,targets:0,boxes:0,alarmed:0,windows:0,oil_crops:0,oil_area_sum:0,unknown:0,weak:0,xml_area_sum:0,negative_crops:0,image_fp:0,negative_boxes:0,negative_area_sum:0},hits={};
 for(const r of [...rows].sort((a,b)=>a.image_index-b.image_index)){const ids=selected[r.image_index],boxes=ids.map(j=>r.boxes[j]),truth=r.truth,covered=truth.map(t=>boxes.some(b=>iou(b,t)>=.5));hits[r.image_index]=covered;
  report.strict+=covered.filter(Boolean).length;report.targets+=truth.length;report.boxes+=ids.length;report.alarmed+=+!!ids.length;
  const clipped=boxes.map(b=>intersect(b,[0,0,r.width,r.height])).filter(Boolean),extent=union(clipped)/(r.width*r.height),cells=new Set();
  for(let[x0,y0,x1,y1]of clipped){x0=Math.max(0,x0-16);y0=Math.max(0,y0-16);x1=Math.min(r.width,x1+16);y1=Math.min(r.height,y1+16);for(let x=Math.floor(x0/512);x<Math.ceil(x1/512);x++)for(let y=Math.floor(y0/512);y<Math.ceil(y1/512);y++)cells.add(`${x}/${y}`);}report.windows+=cells.size;
  if(truth.length){report.oil_crops++;report.oil_area_sum+=extent;report.weak+=truth.filter(t=>boxes.some(b=>weak(b,t))).length;report.unknown+=boxes.filter(b=>!truth.some(t=>weak(b,t))).length;for(const t of truth)report.xml_area_sum+=union(clipped.map(b=>intersect(b,t)).filter(Boolean))/area(t);}
  else{report.negative_crops++;report.image_fp+=+!!ids.length;report.negative_boxes+=ids.length;report.negative_area_sum+=extent;}
 }Object.assign(report,official(rows,selected));report.filtered_AP50=official(rows,selected,true).AP50;return [report,hits];
}
function gulfEvaluate(rows,selected){
 const total={strict:0,weak:0,boxes:0,unknown:0,annotation_negative_alarms:0,annotation_negative_boxes:0,annotation_negative_union_sum:0,opened_images:0},parents=new Set();
 for(const r of rows){const boxes=selected[r.image_index].map(j=>r.boxes[j]);const strong=r.targets.filter(t=>boxes.some(b=>iou(b,t.box)>=.5));total.strict+=strong.length;for(const t of strong)parents.add(t.parent_event_id);
  const contact=(b,t)=>iou(b,t.box)>=.1||intersection(b,t.box)/Math.max(area(b),1)>=.5;
  total.weak+=r.targets.filter(t=>boxes.some(b=>contact(b,t))).length;total.boxes+=boxes.length;total.opened_images+=+!!boxes.length;
  if(r.targets.length)total.unknown+=boxes.filter(b=>!r.targets.some(t=>contact(b,t))).length;
  else if(boxes.length){total.annotation_negative_alarms++;total.annotation_negative_boxes+=boxes.length;total.annotation_negative_union_sum+=union(boxes)/(640*640);}
 }total.parent_event_support=parents.size;return total;
}
function runRecord(record,request){
 const tau=record.thresholds[request],rows=record.rows,expected=record.expected?.[request]||{},selections={},ledgers={},scores={},masks={};
 for(const policy of POLICIES){const[selected,ledger]=allocate(rows,tau,policy);selections[policy]=selected;ledgers[policy]=ledger;
  if(record.cohort==='gulf'){scores[policy]=gulfEvaluate(rows,selected);const key=({protected:'D_ONLY',pool:'SOURCE_GROUP_Q'})[policy]||policy;close(scores[policy],expected.metrics[key],record.key+'/'+policy);close(selected,expected.selected[key],record.key+'/'+policy+'/selected');}
  else{[scores[policy],masks[policy]]=evaluate(rows,selected);if(expected.metrics?.[policy])close(scores[policy],expected.metrics[policy],record.key+'/'+request+'/'+policy);
   else if(record.cohort==='historical_external'&&policy==='protected'){const m=scores[policy];close({strict:m.strict,xml:m.targets,false_alarms:m.image_fp,negative_crops:m.negative_crops,boxes:m.boxes,AP50:m.AP50,AP50_95:m.AP50_95},expected,record.key);}
  }
 }
 if(record.cohort!=='gulf'){need(new Set(ARMS.map(a=>scores[a].boxes)).size===1,'Realized quota invariant');need(new Set(POLICIES.map(a=>scores[a].image_fp)).size===1,'Alarm invariant');}
 const components={};if(record.cohort==='acquisition_disjoint'){const units=new Map(),by=new Map(rows.map(r=>[r.image_index,r]));for(const r of rows){if(!units.has(r.acquisition_component))units.set(r.acquisition_component,[]);units.get(r.acquisition_component).push(r.image_index);}
  for(const[g,ids]of [...units].sort((a,b)=>a[0].localeCompare(b[0]))){const strict=ARMS.map(a=>sum(ids.map(i=>masks[a][i].filter(Boolean).length)));components[g]={neg:ids.filter(i=>!by.get(i).truth.length).length,fp:ids.filter(i=>!by.get(i).truth.length&&selections.protected[i].length).length,xml:sum(ids.map(i=>by.get(i).truth.length)),contrast:Object.fromEntries(Object.entries(CONTRAST).map(([c,w])=>[c,sum(strict.map((v,k)=>v*w[k]))]))};}close(components,expected.components,record.key+'/acquisition-components');
 }
 return [{key:record.key,cohort:record.cohort,seed:record.seed??null,model:record.model,fold:record.fold,request,metrics:scores,components},{key:record.key,request,tau,selected:selections,groups:ledgers}];
}
function unpack(name,provenance){
 const item=provenance.packages.find(p=>p.file===name);need(item&&path.basename(name)===name,'Known archive filename');const bytes=fs.readFileSync(path.join(HERE,name));need(sha(bytes)===item.sha256,'Archive SHA256: '+name);need(bytes.readUInt32LE(0)===0x04034b50,'ZIP local header');
 const start=30+bytes.readUInt16LE(26)+bytes.readUInt16LE(28),raw=zlib.inflateRawSync(bytes.subarray(start,start+bytes.readUInt32LE(18)));need(sha(raw)===item.uncompressed_sha256,'Uncompressed SHA256: '+name);const pack=JSON.parse(raw);need(pack.records.length===item.records,'Archive record count');return pack;
}
function combine(folds){const keys=[...new Set(folds.flatMap(f=>Object.keys(f)))],out={};for(const k of keys)out[k]=AP.includes(k)?mean(folds.map(f=>f[k])):sum(folds.map(f=>f[k]||0));out.strict_percent=100*out.strict/out.targets;out.weak_percent=100*out.weak/out.targets;for(const[a,n]of [['oil','oil_crops'],['negative','negative_crops'],['xml','targets']])out[a+'_area_percent']=100*out[a+'_area_sum']/out[n];return out;}
function selftest(){const rows=[{image_index:1,product:'A;B.SAFE',boxes:[[0,0,10,10],[0,0,10,10],[20,20,30,30],[40,40,50,50]],scores:[.9,.8,.7,.6]},{image_index:2,product:'B',boxes:[[0,0,10,10]],scores:[.1]}];close(allocate(rows,.85,'geometry')[0],{1:[0,2,3],2:[]},'Geometry fixture');close(allocate(rows,.95,'geometry')[0],{1:[],2:[]},'Closed gate fixture');need(groups(rows).size===1,'Compound product fixture');close(allocate(rows.map(r=>({...r,boxes:r.boxes.map(()=>[0,0,10,10])})),.85,'geometry')[0],{1:[0,1,2],2:[]},'Zero-priority ties');const r=[{image_index:1,oil:true,truth:[[0,0,10,10]],boxes:[[0,0,10,10],[0,0,10,10]],scores:[.9,.8]}];close(official(r,{1:[0,1]}).AP50,1,'Duplicate AP fixture');console.log('SelfTest passed: compound products, exact quota, closed gates, zero-priority ties, duplicate AP.');}
function main(){
 const args=process.argv.slice(2);let stage='PlanOnly',output=path.join(HERE,'allocation_ledgers');for(let i=0;i<args.length;i++){if(args[i]==='--stage')stage=args[++i];else if(args[i]==='--output')output=path.resolve(args[++i]);else throw Error('Unknown argument '+args[i]);}need(['PlanOnly','SelfTest','Run','Verify'].includes(stage),'Known stage');
 if(stage==='SelfTest'){selftest();return;}
 const provenance=read(path.join(HERE,'provenance.json')),names=provenance.packages.map(p=>p.file);if(stage==='PlanOnly'){console.log(JSON.stringify({archives:names,source_hashes:Object.keys(provenance.sources).length,training:false,model_forward:false,image_pixels:false},null,2));return;}
 fs.mkdirSync(output,{recursive:true});const summaries=[],primary=new Map();let archivedPrimary=null;
 for(const name of names){console.log('Replaying '+name);const pack=unpack(name,provenance),ledger=[];
  for(const record of pack.records)for(const request of Object.keys(record.thresholds)){const[summary,entry]=runRecord(record,request);summaries.push(summary);ledger.push(entry);if(record.cohort==='acquisition_disjoint'){if(!primary.has(record.seed))primary.set(record.seed,{});const s=primary.get(record.seed);(s[request]??=[]).push(summary);archivedPrimary=pack.archived.summary;}}
  const p=path.join(output,name.replace(/\.zip$/,'')+'_ledgers.json.gz');if(stage==='Verify'){close(JSON.parse(zlib.gunzipSync(fs.readFileSync(p))),ledger,'Saved ledger '+name);}
  else if(fs.existsSync(p)){close(JSON.parse(zlib.gunzipSync(fs.readFileSync(p))),ledger,'Existing ledger '+name);}else fs.writeFileSync(p,zlib.gzipSync(encode(ledger),{level:9}));
 }
 const primarySummary={};if(primary.size===6)for(const request of ['0.01','0.05']){const combined=[...primary.values()].map(v=>{v[request].sort((a,b)=>a.fold-b.fold);return Object.fromEntries(POLICIES.map(a=>[a,combine(v[request].map(r=>r.metrics[a]))]));});
  const values=Object.fromEntries(POLICIES.map(a=>[a,Object.fromEntries(Object.keys(combined[0][a]).map(k=>[k,mean(combined.map(v=>v[a][k]))]))])),contrasts=Object.fromEntries(Object.entries(CONTRAST).map(([c,w])=>[c,mean(combined.map(v=>sum(ARMS.map((a,k)=>v[a].strict*w[k]))))]));
  close(values,archivedPrimary.requests[request].metrics,'Primary mean metrics');close(contrasts,archivedPrimary.requests[request].contrasts,'Primary contrasts');
  primarySummary[request]={metrics:values,contrasts,crossed_95:archivedPrimary.requests[request].crossed_95};
 }
 const result={records:summaries,primary:primarySummary,archives:names,checks:{native_candidates:true,protected_boxes:true,alarms:true,realized_quota:true,archived_metrics:true},training:false,model_forward:false};
 const p=path.join(output,'results.json');if(stage==='Verify')close(read(p),result,'Saved results');else if(fs.existsSync(p))close(read(p),result,'Existing results');else fs.writeFileSync(p,encode(result));
 const files=Object.fromEntries(fs.readdirSync(output).filter(n=>n==='results.json'||n.endsWith('_ledgers.json.gz')).map(n=>[n,sha(fs.readFileSync(path.join(output,n)))]));
 const receipt={stage,engine:'independent JavaScript scalar implementation',archives:names,fold_request_records:summaries.length,files,archived_metric_anchors:true,primary_six_seed_and_bootstrap_inputs_verified:primary.size===6,bootstrap_recomputed:false,bootstrap_note:'20,000-draw intervals retained from the source archive; all per-acquisition component inputs independently recomputed and matched.',training:false,model_forward:false,image_pixels:false,code_hashes:{'replay.mjs':sha(fs.readFileSync(fileURLToPath(import.meta.url)))}};
 fs.writeFileSync(path.join(output,stage==='Verify'?'verification.json':'run_completion.json'),encode(receipt));console.log(`${stage} complete: ${summaries.length} fold/request records; native selections, quotas and archived scalar metrics verified.`);
}
main();
