// @ts-check
import {execFileSync} from "node:child_process";
import {readFileSync,writeFileSync} from "node:fs";
import {dirname,resolve} from "node:path";
import {fileURLToPath} from "node:url";
import {parseCsv,parseFoundations,summarize,writeCsv,selfTest} from "./core.mjs";

const here=dirname(fileURLToPath(import.meta.url));
const root=resolve(here,"..");
const readJson=name=>JSON.parse(readFileSync(resolve(here,name),"utf8"));
const sources=readJson("sources.json");
const plan=readJson("comparison-plan.json");
const git=args=>execFileSync("git",args,{cwd:root,maxBuffer:16*1024*1024});
const datasets=Object.create(null);
if(process.argv.slice(2).some(x=>x!=="--check"))throw Error("Usage: node reproduce.mjs [--check]");
console.log("Passed "+selfTest()+" numerical/protocol checks.");
for(const source of sources){
  // Read exact historical blobs, not mutable paths on the current branch.
  const actual=git(["rev-parse",source.commit+":"+source.path]).toString("ascii").trim();
  if(actual!==source.blob)throw Error("Pinned path/blob mismatch: "+source.path);
  const bytes=git(["cat-file","blob",source.blob]);
  const digest=execFileSync("git",["hash-object","--stdin"],{cwd:root,input:bytes}).toString("ascii").trim();
  if(digest!==source.blob)throw Error("Blob integrity failure: "+source.path);
  const records=source.format==="rounded-foundations"?parseFoundations(bytes.toString("utf8")):parseCsv(bytes.toString("utf8"));
  if(records.length!==source.rows)throw Error("Historical row count mismatch: "+source.path);
  datasets[source.id]=records;
}
const rows=summarize(datasets,plan,sources);
const csv=writeCsv(rows);
const target=resolve(here,"contrasts.csv");
if(process.argv.includes("--check")){
  if(readFileSync(target,"utf8")!==csv)throw Error("Committed contrasts differ from reproduced evidence");
}else{
  writeFileSync(target,csv,"utf8");
}
console.log("Verified "+sources.length+" historical source files; "+rows.length+" descriptive contrast records.");
