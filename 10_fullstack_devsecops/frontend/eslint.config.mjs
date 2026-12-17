export default [{
  files:["**/*.js","**/*.cjs"],
  languageOptions:{ecmaVersion:2022,sourceType:"commonjs",globals:Object.fromEntries(
    "document fetch URL setTimeout setInterval clearInterval checkFile analyze verdict process".split(" ").map(x=>[x,"readonly"]))},
  rules:{"no-undef":"error","no-unused-vars":"error","no-eval":"error","no-implied-eval":"error",
         "no-unreachable":"error","no-dupe-keys":"error","no-constant-condition":"error"}
}];
