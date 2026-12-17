const {createElement:h,useState,useEffect,useRef}=require("react");
const el=(tag,cls,...args)=>h(tag,{className:cls},...args);
const steps={upload:"Envoi de la vidéo",queued:"En attente",validating:"Vérification du fichier",analyzing:"Analyse des visages"};
function App(){
  const [file,setFile]=useState(null),[url,setUrl]=useState(""),[job,setJob]=useState(null);
  const [info,setInfo]=useState(null),[error,setError]=useState(""),[drag,setDrag]=useState(false);
  const picker=useRef(null);
  const busy=job && job.status!=="done",result=job?.result;
  useEffect(()=>{
    const ping=()=>fetch("/ready").then(r=>r.ok?r.json():null).then(setInfo).catch(()=>setInfo(null));
    ping(); const t=setInterval(ping,15000);return ()=>clearInterval(t);
  },[]);
  useEffect(()=>{
    if(!file){setUrl("");return;}
    const src=URL.createObjectURL(file);setUrl(src);return ()=>URL.revokeObjectURL(src);
  },[file]);
  function choose(f){
    if(busy)return;
    const msg=f?checkFile(f,info?.max_bytes??100000000):"";
    setError(msg);setJob(null);setFile(msg?null:f);
    if(picker.current)picker.current.value="";
  }
  async function run(){
    setError("");setJob({status:"upload",progress:2});
    try{await analyze(file,setJob);}
    catch(e){setJob(null);setError(e instanceof TypeError?"Connexion interrompue. Vérifiez le service local.":e.message);}
  }
  const limits="MP4  ·  "+(info?.max_bytes??100000000)/1e6+" Mo max  ·  "+(info?.max_seconds??60)+" s max";
  return h("main",null,
    el("header","",el("div","logo",el("span","mark","◫"),"Prisme"),
      el("span",info?"online":"offline",info?"●  Moteur actif · "+info.device.toUpperCase():"○  Moteur indisponible")),
    el("div","intro",el("div","over","DÉTECTION DE DEEPFAKES"),h("h1",null,"Analyser une vidéo"),
       h("p",null,"Examinez les indices de manipulation faciale sur votre machine.")),
    el("div","grid",
      el("section","panel",el("div","row",h("h2",null,"Vidéo source"),
        file&&h("button",{className:"link",disabled:busy,onClick:()=>choose(null)},"Retirer")),
        h("input",{type:"file",accept:"video/mp4,.mp4",hidden:true,ref:picker,onChange:e=>choose(e.target.files[0])}),
        file?h("video",{src:url,controls:true,playsInline:true,preload:"metadata"}):
        h("button",{className:"drop"+(drag?" hover":""),onClick:()=>picker.current.click(),
          onDragOver:e=>{e.preventDefault();setDrag(true);},onDragLeave:()=>setDrag(false),
          onDrop:e=>{e.preventDefault();setDrag(false);choose(e.dataTransfer.files[0]);}},
          el("span","upload","↑"),h("strong",null,"Déposez votre vidéo ici"),
          el("span","browse","ou choisissez un fichier"),h("small",null,limits)),
        file&&el("div","filename",file.name+" · "+(file.size/1e6).toFixed(2)+" Mo"),
        error&&h("p",{role:"alert"},error),
        h("button",{className:"primary",disabled:!file||busy||!info,onClick:run},
          busy?"Analyse en cours…":result?"Relancer l’analyse":"Lancer l’analyse  →"),
        el("small","note","Traitement local · fichier temporaire supprimé après traitement.")),
      h("section",{className:"panel result","aria-live":"polite"},
        h("h2",null,"Résultat"),
        busy?el("div","state",h("strong",null,steps[job.status]),h("progress",{value:job.progress,max:100}),
            h("small",null,"Progression par étape")):
        result?el("div","output",el("div",result.label===0?"fake":"verdict",verdict(result)),
          h("p",null,result.label===0?"Indices de manipulation détectés.":result.label===1?
            "Le score est inférieur au seuil du modèle.":"Trop peu de visages exploitables pour conclure."),
          result.score!==null&&el("div","meter",el("div","row","Score de suspicion",h("b",null,result.score.toFixed(3))),
             h("meter",{min:0,max:1,value:result.score}),h("small",null,"Seuil de décision · "+(info?.threshold??.659189).toFixed(4))),
          el("div","facts",...[["Images traitées",result.frames],["Visages retenus",result.usable],["Temps total",job.seconds.toFixed(2)+" s"]].map(
             ([label,v])=>h("div",{key:label,className:"row"},label,h("b",null,v))))):
          el("div","state",el("div","wave",...[16,26,40,24,54,74,46,60,34,48,20,28,16].map((n,i)=>h("i",{key:i,style:{height:n}}))),
            h("strong",null,"En attente d’une vidéo"),h("p",null,"Le score et la couverture des visages apparaîtront ici.")),
        el("div","warning","Ce score ne prouve ni l’authenticité ni la manipulation. Une vérification humaine reste nécessaire."))),
    h("details",null,h("summary",null,"Modèle et limites · EfficientNet-B0"),
      h("p",null,"MTCNN sélectionne un visage principal sur 20 images uniformément espacées au maximum. Il faut au moins 5 visages exploitables. Le modèle analyse le visage, sans l’audio. Des changements de personne, de compression ou de qualité peuvent fausser le résultat."),
      h("p",null,"Sur les 100 vidéos du test Celeb-DF, 95 classifications correctes et 5 manipulations manquées. Les performances sur d’autres personnes ou sources restent inconnues.")));
}
require("react-dom-client").createRoot(document.getElementById("app")).render(h(App));
