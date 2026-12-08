// @ts-check
/**
 * Pure, deterministic evidence aggregation. All inputs are historical evidence,
 * not a new experiment. No external dependencies.
 * @typedef {Record<string,string>} Row
 * @typedef {{field:string,name:string,direction:string,transform:string}} Metric
 * @typedef {{source:string,stage:string,group:string[],model:string[],pairs:string[][],metrics:Metric[],unit:string|null,expected_units:number,filter?:Record<string,string>}} Spec
 */
export function parseCsv(input) {
  /** @type {string[][]} */
  const records = [];
  /** @type {string[]} */
  let row = [];
  let field = "", quoted = false, closed = false;
  function endField() { row.push(field); field = ""; closed = false; }
  function endRow() { endField(); if (row.length !== 1 || row[0] !== "") records.push(row); row = []; }
  for (let i=0;i<input.length;i++) {
    const c=input[i];
    if (quoted) {
      if(c==='"' && input[i+1]==='"') {field+='"'; i++;}
      else if(c==='"') {quoted=false; closed=true;}
      else field+=c;
    } else if(c===',') endField();
    else if(c==='\n'||c==='\r') {if(c==='\r'&&input[i+1]==='\n')i++;endRow();}
    else if(c==='"'&&!field&&!closed) quoted=true;
    else {if(closed||c==='"')throw Error("Invalid CSV quoting");field+=c;}
  }
  if(quoted)throw Error("Unterminated CSV quote");
  if(row.length||field||closed)endRow();
  const header=records.shift();
  if(!header||!header.length||header.some(x=>!x)||new Set(header).size!==header.length)throw Error("Invalid CSV header");
  return records.map((r,i)=>{
    if(r.length!==header.length)throw Error("CSV width mismatch at row "+(i+2));
    return Object.fromEntries(header.map((k,j)=>[k,r[j]]));
  });
}

export function parseFoundations(input) {
  /** @type {Record<string,string>[]} */
  const result=[];
  let seed="";
  for(const line of input.split(/\r?\n/)){
    if(line.startsWith("Means across"))break;
    const s=line.match(/^seed=(\d+):/);
    if(s){seed=s[1];continue;}
    const m=line.match(/^\s+(Gaussian|Mean-only|LGT)\s+energy=(\d+\.\d+)\s+close=(\d+\.\d+)$/);
    if(m){if(!seed)throw Error("Missing seed");result.push({seed,model:m[1],energy:m[2],close:m[3]});}
    else if(line.trim())throw Error("Unexpected foundations row: "+line);
  }
  return result;
}

export function metricValue(row,key,transform) {
  if(!(key in row))throw Error("Missing metric: "+key);
  const raw=row[key].trim();
  if(raw.toLowerCase()==="nan"||raw==="")return null;
  const v=Number(raw);
  if(!Number.isFinite(v))throw Error("Nonfinite metric "+key+": "+raw);
  if(transform==="abs")return Math.abs(v);
  if(transform==="coverage80-error")return Math.abs(v-.8);
  if(transform!=="identity")throw Error("Unknown transform "+transform);
  return v;
}

export function pairRows(left,right,unit) {
  if(!left.length||!right.length)throw Error("Missing method");
  if(unit===null){
    if(left.length!==1||right.length!==1)throw Error("Aggregate cell must have one row per method");
    return [[left[0],right[0]]];
  }
  function index(rows){
    const map=new Map();
    for(const row of rows){
      const key=row[unit];
      if(!key||map.has(key))throw Error("Missing or duplicate unit: "+key);
      map.set(key,row);
    }
    return map;
  }
  const a=index(left),b=index(right);
  if(a.size!==b.size||[...a.keys()].some(k=>!b.has(k)))throw Error("Unpaired unit sets");
  return [...a.keys()].sort().map(k=>[a.get(k),b.get(k)]);
}

export function contrast(pairs,metric,unit) {
  const values=pairs.map(([a,b])=>[metricValue(a,metric.field,metric.transform),metricValue(b,metric.field,metric.transform)]);
  if(values.some(([a,b])=>(a===null)!==(b===null)))throw Error("Asymmetric missing metric "+metric.field);
  const valid=values.filter(([a,b])=>a!==null&&b!==null);
  if(valid.length!==0&&valid.length!==values.length)throw Error("Partially missing metric "+metric.field);
  const n=valid.length;
  if(!n)return {n:0,focal_mean:"",baseline_mean:"",delta:"",wins:"",ties:"",losses:""};
  const mean=xs=>xs.reduce((s,x)=>s+x,0)/xs.length;
  const format=x=>x===0?"0":x.toPrecision(12);
  let wins=0,ties=0,losses=0;
  const directional=unit!==null&&metric.direction!=="context";
  if(directional){
    for(const [a,b] of valid){
      const d=(metric.direction==="lower"?1:-1)*(a-b);
      if(Math.abs(d)<=1e-12*Math.max(1,Math.abs(a),Math.abs(b)))ties++;
      else if(d<0)wins++;
      else losses++;
    }
  }
  return {n,focal_mean:format(mean(valid.map(v=>v[0]))),baseline_mean:format(mean(valid.map(v=>v[1]))),delta:format(mean(valid.map(v=>v[0]-v[1]))),wins:directional?wins:"",ties:directional?ties:"",losses:directional?losses:""};
}

export function summarize(datasets,specs,sources) {
  const out=[];
  const ids=new Map(sources.map(s=>[s.id,s]));
  const keys=new Set();
  for(const spec of specs){
    const data=datasets[spec.source], source=ids.get(spec.source);
    if(!data||!source)throw Error("Unknown source "+spec.source);
    const filtered=data.filter(r=>Object.entries(spec.filter??{}).every(([k,v])=>r[k]===v));
    if(!filtered.length)throw Error("Empty stage "+spec.source+" "+spec.stage);
    const groups=new Map();
    for(const row of filtered){
      const labels=spec.group.map(k=>{if(!(k in row))throw Error("Missing group "+k);return k+"="+row[k];});
      const key=labels.join(";")||"all";
      if(!groups.has(key))groups.set(key,[]);
      groups.get(key).push(row);
    }
    for(const [cell,group] of groups){
      const label=r=>spec.model.map(k=>{if(!(k in r))throw Error("Missing model field "+k);return r[k];}).join("/");
      for(const [focal,baseline,kind] of spec.pairs){
        const pairs=pairRows(group.filter(r=>label(r)===focal),group.filter(r=>label(r)===baseline),spec.unit);
        if(pairs.length!==spec.expected_units)throw Error("Unexpected unit count: "+spec.source+" "+cell);
        for(const metric of spec.metrics){
          const record={part:source.part,source:spec.source,stage:spec.stage,cell,focal,baseline,comparison:kind,metric:metric.name,direction:metric.direction,unit:spec.unit??"aggregate",...contrast(pairs,metric,spec.unit)};
          const key=[record.source,record.stage,cell,focal,baseline,metric.name].join("|");
          if(keys.has(key))throw Error("Duplicate comparison "+key);
          keys.add(key);out.push(record);
        }
      }
    }
  }
  return out;
}

export function writeCsv(rows){
  if(!rows.length)throw Error("Empty evidence");
  const header=Object.keys(rows[0]);
  const escape=v=>{const s=String(v??"");return /[",\r\n]/.test(s)?'"'+s.replaceAll('"','""')+'"':s;};
  return [header.join(","),...rows.map(r=>header.map(k=>escape(r[k])).join(","))].join("\n")+"\n";
}

export function selfTest(){
  const check=(v,m)=>{if(!v)throw Error("Test: "+m);};
  const throws=(fn,m)=>{let ok=false;try{fn();}catch{ok=true;}check(ok,m);};
  check(parseCsv('a,b\r\n"hello, ""world""",2\r\n')[0].a==='hello, "world"',"quoted CSV");
  throws(()=>parseCsv("a,b\n1\n"),"reject width mismatch");
  throws(()=>parseCsv("a,a\n1,2\n"),"reject duplicate header");
  const a=[{seed:"2",x:"-3"},{seed:"1",x:"1"}],b=[{seed:"1",x:"2"},{seed:"2",x:"-2"}];
  const p=pairRows(a,b,"seed");
  check(p[0][0].seed==="1","exact pairing");
  throws(()=>pairRows(a,[b[0]],"seed"),"reject missing seed");
  throws(()=>pairRows([...a,a[0]],b,"seed"),"reject duplicate seed");
  const ab=contrast(p,{field:"x",transform:"abs",direction:"lower"},"seed");
  check(ab.wins===1&&ab.losses===1&&Number(ab.delta)===0,"mean absolute error before averaging");
  const ctx=contrast(p,{field:"x",transform:"identity",direction:"context"},"seed");
  check(ctx.wins===""&&ctx.losses==="","context is unranked");
  check(contrast([[a[0],b[1]]],{field:"x",transform:"identity",direction:"higher"},null).wins==="","aggregate is unpaired");
  check(contrast([[{x:"nan"},{x:"nan"}]],{field:"x",transform:"identity",direction:"lower"},"seed").n===0,"missing applicability");
  throws(()=>contrast([[{x:"nan"},{x:"1"}]],{field:"x",transform:"identity",direction:"lower"},"seed"),"reject asymmetric missingness");
  check(Math.abs(metricValue({x:".9"},"x","coverage80-error")-.1)<1e-12,"coverage target transformation");
  check(parseFoundations("seed=11: mean-only steps=1, LGT steps=1\n  LGT energy=0.0100 close=0.100\nMeans across three seeds:\n  LGT energy=0.0100 close=0.100\n").length===1,"ignore printed mean");
  return 13;
}
