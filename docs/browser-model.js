"use strict";
// Evaluate the original CNN architecture with exported, trained FP32 parameters.
// No user input is sent over the network. Only static model assets are fetched.
(function (root) {
 const shapes=[144,16,4608,32,100352,64,640,10];
 let modelPromise;
 async function loadModel(){
   if(!modelPromise)modelPromise=Promise.all([fetch("./weights.f32"),fetch("./model-report.json")]).then(async ([w,r])=>{
     if(!w.ok||!r.ok)throw Error("Model files unavailable");
     const raw=await w.arrayBuffer(), report=await r.json();
     const digest=await crypto.subtle.digest("SHA-256",raw);
     const hex=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,"0")).join("");
     if(hex!==report.browser_weights_sha256)throw Error("Model checksum mismatch");
     const all=new Float32Array(raw);if(all.length!==shapes.reduce((a,b)=>a+b,0))throw Error("Invalid model shape");
     let i=0;const weights=shapes.map(n=>{const a=all.slice(i,i+n);i+=n;return a;});return {weights,report};
   });return modelPromise;
 }
 function conv(input,ic,oc,n,w,b){
   const out=new Float32Array(oc*n*n),plane=n*n;
   for(let o=0;o<oc;o++)for(let y=0;y<n;y++)for(let x=0;x<n;x++){
     let sum=b[o];for(let c=0;c<ic;c++)for(let ky=0;ky<3;ky++)for(let kx=0;kx<3;kx++){
       const yy=y+ky-1,xx=x+kx-1;
       if(yy>=0&&yy<n&&xx>=0&&xx<n)sum+=input[c*plane+yy*n+xx]*w[(o*ic+c)*9+ky*3+kx];
     }out[o*plane+y*n+x]=Math.max(0,sum);
   }return out;
 }
 function pool(input,c,n){
   const m=n/2,out=new Float32Array(c*m*m),indices=new Int32Array(out.length);
   for(let k=0;k<c;k++)for(let y=0;y<m;y++)for(let x=0;x<m;x++){
     const i=k*n*n+2*y*n+2*x, j=k*m*m+y*m+x;let best=i;
     for(const p of [i+1,i+n,i+n+1])if(input[p]>input[best])best=p;
     out[j]=input[best];indices[j]=best;
   }return {out,indices};
 }
 function dense(a,w,b){return Float32Array.from(b,(bias,j)=>{let v=bias;for(let i=0;i<a.length;i++)v+=a[i]*w[j*a.length+i];return v;});}
 function forward(x,weights){
   const [w1,b1,w2,b2,w3,b3,w4,b4]=weights;
   const a=conv(x,1,16,28,w1,b1),p=pool(a,16,28).out,activation=conv(p,16,32,14,w2,b2),pooled=pool(activation,32,14);
   const hidden=dense(pooled.out,w3,b3).map(v=>Math.max(0,v)),logits=dense(hidden,w4,b4);
   const max=Math.max(...logits),exp=Array.from(logits,v=>Math.exp(v-max)),sum=exp.reduce((a,b)=>a+b,0),scores=exp.map(v=>v/sum),digit=scores.indexOf(Math.max(...scores));
   return {scores,digit,activation,pooled,hidden,logits};
 }
 function resize(src,w,h,nw,nh){
   const out=new Float32Array(nw*nh);
   for(let y=0;y<nh;y++)for(let x=0;x<nw;x++){
     const sx=Math.max(0,Math.min(w-1,(x+.5)*w/nw-.5)),sy=Math.max(0,Math.min(h-1,(y+.5)*h/nh-.5)),x0=Math.floor(sx),y0=Math.floor(sy),x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1),a=sx-x0,b=sy-y0;
     out[y*nw+x]=(1-b)*((1-a)*src[y0*w+x0]+a*src[y0*w+x1])+b*((1-a)*src[y1*w+x0]+a*src[y1*w+x1]);
   }return out;
 }
 function crop(src,w,l,t,r,b){const a=[];for(let y=t;y<b;y++)for(let x=l;x<r;x++)a.push(src[y*w+x]);return a;}
 function center(src,w,h,size,inner){
   const scale=inner/Math.max(w,h),nw=Math.max(1,Math.round(w*scale)),nh=Math.max(1,Math.round(h*scale)),patch=resize(src,w,h,nw,nh),output=new Float32Array(size*size),top=Math.floor((size-nh)/2),left=Math.floor((size-nw)/2);
   for(let y=0;y<nh;y++)for(let x=0;x<nw;x++)output[(top+y)*size+left+x]=patch[y*nw+x];return output;
 }
 function normalize(pixels){
   if(pixels.length!==3136)throw Error("Expected 56 × 56 drawing");
   let l=56,t=56,r=0,b=0,count=0;
   pixels.forEach((v,i)=>{if(v>=48){const x=i%56,y=Math.floor(i/56);l=Math.min(l,x);r=Math.max(r,x+1);t=Math.min(t,y);b=Math.max(b,y+1);count++;}});
   if(count<6)throw Error("Draw a digit first");
   const image=center(crop(pixels,56,l,t,r,b),r-l,b-t,28,20);
   let mass=0,xx=0,yy=0;image.forEach((v,i)=>{mass+=v;xx+=v*(i%28);yy+=v*Math.floor(i/28);});
   const dx=Math.round(13.5-xx/mass),dy=Math.round(13.5-yy/mass),out=new Float32Array(784);
   image.forEach((v,i)=>{const x=i%28+dx,y=Math.floor(i/28)+dy;if(x>=0&&x<28&&y>=0&&y<28)out[y*28+x]=v/255;});return out;
 }
 function number(p,weights){
   const w=224,h=72;if(p.length!==w*h)throw Error("Invalid number drawing");
   const peak=Math.max(...p);if(peak<40)throw Error("No clear handwriting found");
   const threshold=Math.max(35,Math.floor(peak*.22)),ink=Uint8Array.from(p,v=>v>=threshold?1:0),clean=ink.slice(),cols=new Uint8Array(w);
   for(let y=0;y<h;y++)for(let x=0;x<w;x++){let n=0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)if(y+dy>=0&&y+dy<h&&x+dx>=0&&x+dx<w)n+=ink[(y+dy)*w+x+dx];const i=y*w+x;if(n<3)clean[i]=0;if(clean[i])cols[x]=1;}
   const runs=[];let start=-1;for(let x=0;x<=w;x++){if(cols[x]&&start<0)start=x;if(!cols[x]&&start>=0){if(runs.length&&start-runs.at(-1)[1]<=1)runs.at(-1)[1]=x;else runs.push([start,x]);start=-1;}}
   const boxes=[];for(const [l,r] of runs){let top=h,bottom=0,left=r,right=l,count=0;for(let y=0;y<h;y++)for(let x=l;x<r;x++)if(clean[y*w+x]){top=Math.min(top,y);bottom=Math.max(bottom,y+1);left=Math.min(left,x);right=Math.max(right,x+1);count++;}if(count>=8&&bottom-top>=5)boxes.push([left,top,right,bottom]);}
   if(!boxes.length)throw Error("Draw at least one clear digit");if(boxes.length>8)throw Error("Use at most eight separated digits");
   const digits=boxes.map(box=>{const [l,t,r,b]=box,x=normalize(center(crop(p,w,l,t,r,b),r-l,b-t,56,47)),f=forward(x,weights);return {digit:f.digit,scores:f.scores,score:f.scores[f.digit],box};});
   const warnings=[];if(boxes.some(([l,t,r,b])=>r-l>1.28*(b-t)))warnings.push("A very wide region may contain touching digits. Leave gaps.");if(digits.some(d=>d.score<.75))warnings.push("One or more digits have a low model score.");
   return {number:digits.map(d=>d.digit).join(""),digits,count:digits.length,warnings};
 }
 function explain(x,weights,f){
   const g=new Float32Array(32*196),w3=weights[4],w4=weights[6];
   for(let i=0;i<f.pooled.out.length;i++){let v=0;for(let j=0;j<64;j++)if(f.hidden[j]>0)v+=w4[f.digit*64+j]*w3[j*1568+i];g[f.pooled.indices[i]]=v;}
   const heat=new Float32Array(196);
   for(let c=0;c<32;c++){let mean=0;for(let i=0;i<196;i++)mean+=g[c*196+i]/196;for(let i=0;i<196;i++)heat[i]+=mean*f.activation[c*196+i];}
   const out=resize(heat.map(v=>Math.max(0,v)),14,14,28,28),m=Math.max(...out);return {digit:f.digit,heatmap:Array.from(out,v=>m>1e-12?v/m:0),normalized_input:Array.from(x)};
 }
 root.visionEdgeRequest=async (path,options={})=>{
   try{const {weights,report}=await loadModel();
     if(path==="/api/status")return {ok:true,json:async()=>({...report.status,ready:true,digit_engines:["browser-js"]})};
     const input=JSON.parse(options.body||"{}"),start=performance.now();let result;
     if(!Array.isArray(input.pixels)||input.pixels.some(v=>!Number.isInteger(v)||v<0||v>255))throw Error("Invalid grayscale drawing");
     if(path==="/api/number")result={...number(input.pixels,weights),inference_ms:performance.now()-start};
     else if(path==="/api/predict"||path==="/api/explain"){const x=normalize(input.pixels),f=forward(x,weights);result=path==="/api/predict"?{digit:f.digit,scores:f.scores,engine:"browser-js",inference_ms:performance.now()-start}:{...explain(x,weights,f),processing_ms:performance.now()-start};}
     else throw Error("Lab not enabled in the browser edition");
     return {ok:true,json:async()=>result};
   }catch(e){return {ok:false,json:async()=>({error:e.message})};}
 };
 if(typeof module!=="undefined")module.exports={forward,normalize,number,explain};
})(typeof window!=="undefined"?window:globalThis);
