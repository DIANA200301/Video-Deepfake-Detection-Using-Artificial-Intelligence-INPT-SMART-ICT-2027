const messages={
  busy:"File pleine. Réessayez dans un instant.",
  duration:"Durée supérieure à la limite ou illisible.",
  codec:"Choisissez un MP4 encodé en H.264 ou MPEG-4.",
  size:"Taille de fichier non autorisée.",
  timeout:"Délai dépassé. Essayez une séquence plus courte.",
  resolution_or_frames:"Trop de pixels ou d’images pour cette analyse.",
  not_found:"Résultat expiré. Relancez l’analyse.",
  unavailable:"Le moteur n’est pas prêt.",
  format:"Sélectionnez une vidéo MP4.",
  unreadable:"Impossible de décoder cette vidéo.",
  video_stream:"Une seule piste vidéo est nécessaire."
};
function checkFile(f,limit){
  if(!f || !/\.mp4$/i.test(f.name)) return messages.format;
  if(f.size<1 || f.size>limit) return messages.size;
  return "";
}
function verdict(result){
  return result.status!=="ok" || ![0,1].includes(result.label) ? "Indices insuffisants" :
    result.label===0 ? "FAKE" : "REAL";
}
async function analyze(file,update,request=fetch,wait=()=>new Promise(r=>setTimeout(r,900))){
  const get = async (url,opts)=>{
    const res=await request(url,opts);
    if (!res.ok) throw new Error(messages[(await res.json()).error]||"Service indisponible.");
    return res.json();
  };
  const {id}=await get("/api/jobs",{method:"POST",body:file,headers:{"Content-Type":"video/mp4","X-Analysis":"local"}});
  for(let n=0;n<800;n++){
    const job=await get("/api/jobs/"+encodeURIComponent(id));
    if(job.status==="failed") throw new Error(messages[job.error] || "Analyse impossible.");
    update(job);
    if(job.status==="done")return;
    await wait();
  }
  throw new Error(messages.timeout);
}
module.exports={checkFile,verdict,analyze};
