// Bundle the four locked CommonJS production entry points, with their MIT notices.
const fs = require("node:fs");
const path = require("node:path");
const base = process.env.MODULES_DIR || "node_modules";
const entries = ["scheduler", "react", "react-dom", "react-dom-client"];
const read = f => fs.readFileSync(f,"utf8");
let js = '(()=>{"use strict";const modules=Object.create(null), require=k=>modules[k];\n';
for (const id of entries) {
  const folder = path.join(base, id==="react-dom-client"?"react-dom":id);
  js += "/*"+read(path.join(folder,"LICENSE"))+"*/\n";
  js += "((exports)=>{"+read(path.join(folder,"cjs",id+".production.js"))+"\n})(modules['"+id+"']={});\n";
}
js+= "const module={exports:{}};\n"+read("logic.cjs")+"\n"+read("app.js")+"\n})();";
fs.writeFileSync("bundle.js",js);
