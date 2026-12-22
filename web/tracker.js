"use strict";
// Short-lived, session-local box association. Not ByteTrack or identity recognition.
function iou(a,b){const x=Math.max(a[0],b[0]),y=Math.max(a[1],b[1]);const inter=Math.max(0,Math.min(a[2],b[2])-x)*Math.max(0,Math.min(a[3],b[3])-y);const area=x=>Math.max(0,x[2]-x[0])*Math.max(0,x[3]-x[1]);const union=area(a)+area(b)-inter;return union?inter/union:0;}
class IoUTracker{
 constructor(minOverlap=.3,maxMiss=2){this.minOverlap=minOverlap;this.maxMiss=maxMiss;this.tracks=[];this.nextID=1;this.counts={};}
 update(detections){const matches=[];this.tracks.forEach((t,ti)=>detections.forEach((d,di)=>{if(t.label===d.label){const score=iou(t.box,d.box);if(score>=this.minOverlap)matches.push({ti,di,score});}}));matches.sort((a,b)=>b.score-a.score||a.ti-b.ti||a.di-b.di);const usedT=new Set(),usedD=new Set(),out=[];for(const m of matches){if(usedT.has(m.ti)||usedD.has(m.di))continue;usedT.add(m.ti);usedD.add(m.di);const t=this.tracks[m.ti],d=detections[m.di];Object.assign(t,{box:d.box,missed:0});out.push({...d,id:t.id});}this.tracks.forEach((t,i)=>{if(!usedT.has(i))t.missed++;});this.tracks=this.tracks.filter(t=>t.missed<=this.maxMiss);detections.forEach((d,i)=>{if(usedD.has(i))return;const t={label:d.label,box:d.box,missed:0,id:this.nextID++};this.tracks.push(t);this.counts[d.label]=(this.counts[d.label]||0)+1;out.push({...d,id:t.id});});return out;}
}
if(typeof module!=="undefined")module.exports={IoUTracker,iou};
