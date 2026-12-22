"use strict";

// Match the home-page launch gesture only on this navigation; no model state is stored.
(()=>{
    try{
        const raw=sessionStorage.getItem("visionedge-home-launch");
        sessionStorage.removeItem("visionedge-home-launch");
        if(!raw||matchMedia("(prefers-reduced-motion: reduce)").matches)return;
        const launch=JSON.parse(raw);
        if(launch.path!==location.pathname||Date.now()-launch.at>10000)return;
        document.documentElement.classList.add("home-entry");
        window.setTimeout(()=>document.documentElement.classList.remove("home-entry","home-entry-fallback"),900);
        // A non-View-Transition browser still receives a lightweight entrance.
        if(!("onpagereveal" in window))document.documentElement.classList.add("home-entry-fallback");
        else window.addEventListener("pagereveal",event=>{
            if(!event.viewTransition)document.documentElement.classList.add("home-entry-fallback");
            else event.viewTransition.finished.then(()=>document.documentElement.classList.remove("home-entry"),()=>document.documentElement.classList.remove("home-entry"));
        },{once:true});
    }catch{}
})();

const byId=id=>document.getElementById(id);
const canvas=byId("drawing"), ctx=canvas.getContext("2d",{willReadFrequently:true});
const predict=byId("predict"), status=byId("input-status");
let drawing=false,hasInk=false,ready=false,busy=false,revision=0;
function reset(){revision++;drawing=false;hasInk=false;ctx.fillStyle="#fff";ctx.fillRect(0,0,280,280);byId("digit").textContent="—";byId("result-label").textContent="Waiting for input";byId("confidence").textContent="The model will rank all ten digit classes.";byId("speed").textContent="— ms";byId("scores").replaceChildren();status.textContent="";update();}
function update(){predict.disabled=!ready||!hasInk||busy;byId("explain").disabled=!ready||!hasInk||busy;}
function point(e){const b=canvas.getBoundingClientRect();return [(e.clientX-b.left)*280/b.width,(e.clientY-b.top)*280/b.height];}
canvas.addEventListener("pointerdown",e=>{if(e.button!==0)return;drawing=true;hasInk=true;revision++;canvas.setPointerCapture(e.pointerId);const [x,y]=point(e);ctx.strokeStyle="#18272b";ctx.lineWidth=20;ctx.lineCap="round";ctx.lineJoin="round";ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+.01,y+.01);ctx.stroke();update();});
canvas.addEventListener("pointermove",e=>{if(!drawing)return;const [x,y]=point(e);ctx.lineTo(x,y);ctx.stroke();});
for(const event of ["pointerup","pointercancel","lostpointercapture"])canvas.addEventListener(event,()=>{drawing=false;});
byId("clear").addEventListener("click",reset);
function append(parent,tag,text,cls){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;parent.append(node);return node;}
predict.addEventListener("click",async()=>{if(!ready||!hasInk||busy)return;busy=true;update();const original=revision;status.textContent="Running local inference…";const small=document.createElement("canvas");small.width=small.height=56;const c=small.getContext("2d");c.drawImage(canvas,0,0,56,56);const data=c.getImageData(0,0,56,56).data;const pixels=Array.from({length:3136},(_,i)=>255-Math.round((data[4*i]+data[4*i+1]+data[4*i+2])/3));try{const response=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({pixels,engine:byId("digit-engine").value})});const info=await response.json();if(!response.ok)throw Error(info.error);if(revision!==original)return;byId("digit").textContent=info.digit;byId("result-label").textContent="Predicted digit";byId("confidence").textContent=(info.scores[info.digit]*100).toFixed(1)+"% model score";byId("speed").textContent=info.inference_ms.toFixed(2)+" ms";const scores=byId("scores");scores.replaceChildren();info.scores.forEach((score,i)=>{const row=append(scores,"div",undefined,"score");append(row,"span",i);const rail=append(row,"div",undefined,"rail");const fill=append(rail,"progress",undefined,"fill");fill.value=score;fill.max=1;fill.setAttribute("aria-label","Digit "+i+" score");append(row,"span",(score*100).toFixed(1)+"%");});status.textContent="Inference completed locally via "+info.engine+". ";}catch(e){if(revision===original)status.textContent=e.message==="Failed to fetch"?"Local server unavailable.":e.message;}finally{busy=false;update();}});
async function load(){const connection=byId("connection");try{const r=await fetch("/api/status",{cache:"no-store"});if(!r.ok)throw Error("Status unavailable");const info=await r.json();ready=info.ready;const engines=info.digit_engines||["pytorch"];for(const option of byId("digit-engine").options)option.disabled=!engines.includes(option.value);if(engines.includes("onnx-fp32"))byId("digit-engine").value="onnx-fp32";connection.dataset.state=ready?"ready":"error";connection.textContent=ready?"Model ready · local":"Model not trained";if(!info.report){byId("metrics").textContent="Train the digit model to see measured results.";return;}const m=info.report;const metrics=byId("metrics");metrics.replaceChildren();for(const [label,val] of [["Test accuracy",(m.test.accuracy*100).toFixed(2)+"%"],["Macro F1",m.test.macro_f1.toFixed(3)],["P95 inference",m.inference.p95_ms.toFixed(2)+" ms"],["Parameters",m.parameters.toLocaleString()]]){const tile=append(metrics,"div",undefined,"metric");append(tile,"small",label);append(tile,"strong",val);}byId("report-note").textContent="55,000 training · 5,000 validation · 10,000 independent test images. Best checkpoint: epoch "+m.best_epoch+". Latency: "+m.inference.scope+".";const wrapper=byId("matrix");wrapper.replaceChildren();const table=append(wrapper,"table");const header=append(table,"tr");append(header,"th","True / pred.");for(let i=0;i<10;i++)append(header,"th",i);m.test.confusion_matrix.forEach((row,i)=>{const tr=append(table,"tr");append(tr,"th",i);row.forEach((n,j)=>append(tr,"td",n,i===j?"diag":""));});}catch{connection.dataset.state="error";connection.textContent="Local API unavailable";byId("metrics").textContent="Could not load the report.";}finally{update();}}
const heatCanvas=byId("heatmap"),heatCtx=heatCanvas.getContext("2d");
byId("explain").addEventListener("click",async()=>{if(!ready||!hasInk||busy)return;busy=true;update();const original=revision;byId("explain-status").textContent="Computing gradients locally…";try{const small=document.createElement("canvas");small.width=small.height=56;const c=small.getContext("2d");c.drawImage(canvas,0,0,56,56);const data=c.getImageData(0,0,56,56).data;const pixels=Array.from({length:3136},(_,i)=>255-Math.round((data[4*i]+data[4*i+1]+data[4*i+2])/3));const r=await fetch("/api/explain",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({pixels})});const j=await r.json();if(!r.ok)throw Error(j.error);if(original!==revision)return;const img=heatCtx.createImageData(28,28);for(let i=0;i<784;i++){const base=255*(1-j.normalized_input[i]),v=j.heatmap[i];img.data[i*4]=Math.round(base*(1-v)+240*v);img.data[i*4+1]=Math.round(base*(1-v)+120*v);img.data[i*4+2]=Math.round(base*(1-v)+38*v);img.data[i*4+3]=255;}const tile=document.createElement("canvas");tile.width=tile.height=28;tile.getContext("2d").putImageData(img,0,0);heatCtx.imageSmoothingEnabled=false;heatCtx.drawImage(tile,0,0,280,280);byId("explain-label").textContent="Grad-CAM · digit "+j.digit;byId("explain-status").textContent=j.processing_ms.toFixed(2)+" ms · PyTorch model";}catch(err){if(original===revision)byId("explain-status").textContent=err.message;}finally{busy=false;update();}});
byId("clear").addEventListener("click",()=>{heatCtx.clearRect(0,0,280,280);byId("explain-label").textContent="Waiting for ink";byId("explain-status").textContent="";});
reset();load();
