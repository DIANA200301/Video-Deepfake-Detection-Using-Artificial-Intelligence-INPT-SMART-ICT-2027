// In-process transport adapter for a sandbox without TCP. All requests use a synthetic fixture.
const {analyze,verdict}=require("../frontend/logic.cjs");
const assert=require("node:assert/strict");
const input=require("node:readline").createInterface({input:process.stdin})[Symbol.asyncIterator]();
async function send(route, opts={}){
  const body=opts.body?opts.body.toString("base64"):null;
  console.log(JSON.stringify({route,method:opts.method||"GET",headers:opts.headers||{},body}));
  const {code,data}=JSON.parse((await input.next()).value);
  return {ok:code<400,json:async()=>data};
}
(async()=>{
  const file=require("node:fs").readFileSync(process.argv[2]);
  let state;
  await analyze(file,job=>{state=job;},send);
  assert.equal(verdict(state.result),"Indices insuffisants");
  assert.equal(state.result.usable,0);
  assert.equal(state.result.frames,10);
  assert.equal(state.result.label,null);
  assert.equal(state.result.score,null);
  process.exit(0);
})().catch(e=>{console.error(e.message);process.exit(1);});
