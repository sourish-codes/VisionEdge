"use strict";
const $=id=>document.getElementById(id);
function num(obj,keys){for(const key of keys){const v=obj?.[key];if(typeof v==="number"&&Number.isFinite(v))return v;}return null;}
function percent(value){return value===null?"—":(value<=1?value*100:value).toFixed(2)+"%";}
async function status(){try{const r=await visionEdgeRequest("/api/status",{cache:"no-store"});if(!r.ok)throw Error();const s=await r.json();const digit=num(s.report?.test,["accuracy"])??num(s.report,["test_accuracy","accuracy"]);const seq=num(s.sequence_report,["exact_match","exact_accuracy","exact_match_accuracy","accuracy"]);const latency=num(s.detector_report,["p50_ms","median_ms","latency_p50_ms"]);$("hero-accuracy").textContent=percent(digit);$("metric-digit").textContent=percent(digit);$("metric-sequence").textContent=percent(seq);const speed=latency===null?"—":latency.toFixed(1)+" ms";$("hero-latency").textContent=speed;$("metric-detector").textContent=speed;$("home-status").textContent=s.ready?"Browser digit and number model ready":"Browser model unavailable";}catch{$("home-status").textContent="Browser model unavailable";}}
status();
const items=document.querySelectorAll(".lab-tile,.section-heading,.evidence-section,.privacy-section");
if("IntersectionObserver" in window&&!matchMedia("(prefers-reduced-motion: reduce)").matches){const observer=new IntersectionObserver(entries=>entries.forEach(e=>{if(e.isIntersecting){e.target.classList.add("revealed");observer.unobserve(e.target);}}),{threshold:.08});items.forEach(e=>{e.classList.add("reveal-pending");observer.observe(e);});}

// Give the three home-page launch links a short, immediate exit gesture.
// Native links remain available for modified clicks, new tabs and reduced motion.
let launchPending=false;
window.addEventListener("pageshow",()=>{
    launchPending=false;
    document.documentElement.classList.remove("home-launching");
});
document.querySelectorAll("[data-home-launch]").forEach(link=>{
    link.addEventListener("click",event=>{
        if(event.defaultPrevented||event.button!==0||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey||
           matchMedia("(prefers-reduced-motion: reduce)").matches)return;
        event.preventDefault();
        if(launchPending)return;
        launchPending=true;
        const destination=new URL(link.href,location.href);
        try{sessionStorage.setItem("visionedge-home-launch",JSON.stringify({path:destination.pathname,at:Date.now()}));}catch{}
        document.documentElement.classList.add("home-launching");
        window.setTimeout(()=>location.assign(destination.href),120);
    });
});
