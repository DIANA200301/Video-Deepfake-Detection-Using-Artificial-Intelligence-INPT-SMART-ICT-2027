// Exercise the production frontend job client against a local FastAPI instance.
const {analyze}=require("../frontend/logic.cjs");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const url="http://127.0.0.1:"+(process.env.PORT||8080);
(async()=>{
  const clip=fs.readFileSync(process.argv[2]);
  let last;
  await analyze(clip,job=>{last=job;},(route,opts)=>fetch(url+route,opts));
  assert.equal(last.status,"done");
  assert.equal(last.result.status,"insufficient_evidence");
  assert.equal(last.result.label,null);
  console.log("Synthetic video abstention OK");
})().catch(err=>{console.error(err.message);process.exitCode=1;});
