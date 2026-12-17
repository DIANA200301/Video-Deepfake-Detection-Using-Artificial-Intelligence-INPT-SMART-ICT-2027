const test=require("node:test");
const assert=require("node:assert/strict");
const {checkFile,verdict,analyze}=require("./logic.cjs");
test("enforces upload limits",()=>{
  assert.equal(checkFile({name:"x.MP4",size:12},12),"");
  assert.ok(checkFile({name:"x.txt",size:1},12));
  assert.ok(checkFile({name:"x.mp4",size:13},12));
});
test("zero is fake and abstention has no label",()=>{
  assert.equal(verdict({status:"ok",label:0}),"FAKE");
  assert.equal(verdict({status:"ok",label:1}),"REAL");
  assert.equal(verdict({status:"insufficient_evidence",label:null}),"Indices insuffisants");
});
test("submission and progress",async()=>{
  const responses=[{id:"test"},{status:"queued"},{status:"analyzing"},{status:"done",result:{label:0}}];
  const events=[];
  await analyze("clip",j=>events.push(j.status),async (url,opts)=>{
    if(opts)assert.equal(opts.headers["Content-Type"],"video/mp4");
    else assert.equal(url,"/api/jobs/test");
    return {ok:true,json:async()=>responses.shift()};
  },async()=>{});
  assert.deepEqual(events,["queued","analyzing","done"]);
});
test("structured error",async()=>{
  await assert.rejects(analyze("clip",()=>{},async()=>({ok:false,json:async()=>({error:"busy"})})),/pleine/);
});
test("render initial React tree in a DOM adapter",()=>{
  const fs=require("node:fs"),vm=require("node:vm");
  let tree;
  const react={createElement:(type,props,...children)=>({type,props,children}),
    useRef:()=>({}),useState:x=>[x,()=>{}],useEffect:()=>{}};
  vm.runInNewContext(fs.readFileSync("app.js","utf8"),{require:key=>key==="react"?react:{
    createRoot:()=>({render:t=>{tree=t.type();}})},document:{getElementById:()=>({})}});
  assert.match(JSON.stringify(tree),/Analyser une vidéo/);
});
test("actual React production component renders on server",()=>{
  const fs=require("node:fs"),vm=require("node:vm");
  const server=require("react-dom/server");
  const source=fs.readFileSync("app.js","utf8").split('require("react-dom-client")')[0];
  const markup=vm.runInNewContext(source+"\nserver.renderToStaticMarkup(h(App));",{require,server});
  assert.match(markup,/Lancer l’analyse/);
  assert.match(markup,/disabled/);
  assert.match(markup,/EfficientNet-B0/);
});
