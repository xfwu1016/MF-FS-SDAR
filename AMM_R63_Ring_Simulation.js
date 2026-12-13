"use strict";
// Single-host discrete-event experiment for Eqs. (19)-(22).
// Run with Node.js: node ring.js > results.json
// All workers own separate Float64Array buffers. No network or parallel timer is used.
function simulate() {
 const p=420, n=p*p, steps=20, lambda=.06, L=1.6*1.6, mu=1/L, eta=1.01*L;
 const buf=()=>new Float64Array(n);
 const A=Float64Array.from({length:p},(_,i)=>1.20+.02*(i%5));
 const C=Float64Array.from({length:p},(_,i)=>.88+.015*(i%7));
 const a=.139, c=-.105;
 const B=buf();
 for(let i=0;i<p;i++){
  B[i*p+i]=A[i]-C[i];
  if(i) B[i*p+i-1]=B[(i-1)*p+i]=a-c;
 }
 // Both symmetric tridiagonal inputs have positive Gershgorin lower bounds.
 // Independent unsplit reference: apply each product by two matrix passes.
 function reference(M){
  let Y=buf(), T=buf();
  for(const [V,v,W,w] of [[A,a,C,c],[C,c,A,a]]) {
   for(let i=0;i<p;i++)for(let j=0;j<p;j++){
    const q=i*p+j;T[q]=V[i]*M[q]+v*((i?M[q-p]:0)+(i+1<p?M[q+p]:0));
   }
   for(let i=0;i<p;i++)for(let j=0;j<p;j++){
    const q=i*p+j;Y[q]+=.5*(T[q]*W[j]+w*((j?T[q-1]:0)+(j+1<p?T[q+1]:0)));
   }
  }
  return Y;
 }
 // Apply a block adjoint using a nine-point stencil. The transpose stencil
 // scatters exactly the same weights to the full forward contribution.
 function local(d,u,lo,hi) {
  let y=buf();
  for(let i=0;i<p;i++)for(let j=lo;j<hi;j++){
   const q=i*p+j;
   let g=0;
   for(let ii=Math.max(0,i-1);ii<=Math.min(i+1,p-1);ii++){
    const av=ii===i?A[i]:a,cv=ii===i?C[i]:c;
    for(let jj=Math.max(0,j-1);jj<=Math.min(j+1,p-1);jj++)
     g+=.5*(av*(jj===j?C[j]:c)+cv*(jj===j?A[j]:a))*u[ii*p+jj];
   }
   const h=d[q]+g/eta, x=d[q]=Math.sign(h)*Math.max(0,Math.abs(h)-1/eta);
   if(x!==0) for(let ii=Math.max(0,i-1);ii<=Math.min(i+1,p-1);ii++){
    const av=ii===i?A[i]:a,cv=ii===i?C[i]:c;
    for(let jj=Math.max(0,j-1);jj<=Math.min(j+1,p-1);jj++)
     y[ii*p+jj]+=.5*(av*(jj===j?C[j]:c)+cv*(jj===j?A[j]:a))*x;
   }
  }
  return y;
 }
 function state(){return {d:buf(),z:buf(),u:buf(),r:B.map(x=>-x)}}
 function advance(s,y){
  for(let q=0;q<n;q++){
   s.z[q]=Math.min(lambda,Math.max(-lambda,s.z[q]-s.u[q]/mu));
   let r=y[q]-s.z[q]-B[q];
   s.u[q]-=mu*(r-.5*s.r[q]);s.r[q]=r;
  }
 }
 function allreduce(Y,counters){
  const K=Y.length,len=n/K;
  for(let phase=0;phase<2;phase++)for(let r=0;r<K-1;r++){
   // Simultaneous sends read a snapshot of each chunk before any write.
   let messages=Y.map((v,k)=>{
    const offset=((k-r+K+phase)%K)*len;
    return {to:(k+1)%K,offset,data:v.slice(offset,offset+len)};
   });
   counters.rounds++;
   for(const m of messages){
    counters.messages++;counters.bytes+=m.data.byteLength;
    if(phase)Y[m.to].set(m.data,m.offset);
    else for(let j=0;j<len;j++)Y[m.to][m.offset+j]+=m.data[j];
   }
  }
 }
 let results=[];
 for(const K of [1,2,4]){
  const ref=state(),workers=Array.from({length:K},state);
  let counters={bytes:0,messages:0,rounds:0},trajectory=[];
  for(let t=0;t<steps;t++){
   let grad=reference(ref.u);
   for(let q=0;q<n;q++){
    let h=ref.d[q]+grad[q]/eta;
    ref.d[q]=Math.sign(h)*Math.max(0,Math.abs(h)-1/eta);
   }
   advance(ref,reference(ref.d));
   let Y=workers.map((s,k)=>local(s.d,s.u,k*p/K,(k+1)*p/K));
   allreduce(Y,counters);
   let diff=0;
   for(let k=0;k<K;k++){
    const s=workers[k];advance(s,Y[k]);
    for(let q=0;q<n;q++){
     diff=Math.max(diff,Math.abs(s.z[q]-ref.z[q]),Math.abs(s.u[q]-ref.u[q]),Math.abs(s.r[q]-ref.r[q]));
     const j=q%p;
     if(j>=k*p/K&&j<(k+1)*p/K)diff=Math.max(diff,Math.abs(s.d[q]-ref.d[q]));
    }
   }
   trajectory.push(diff);
  }
  const nonzero=ref.d.reduce((s,x)=>s+(x!==0),0);
  if(!nonzero||!(Math.max(...trajectory)<1e-10)||counters.bytes!==2*(K-1)*n*8*steps)
    throw Error('Invalid state or message ledger');
  // A sensitivity calculation only. C is taken from Supplementary Table 7;
  // it is NOT a timing of the JS stencil above or an end-to-end prediction.
  let Ck=[0,.8842,.5383,0,.4365][K],scenarios=[];
  for(let latency_ms of [.1,1,5])for(let gbps of [1,10,25]){
   let link=counters.rounds*latency_ms/1000+(counters.bytes/K)*8/(gbps*1e9);
   scenarios.push({latency_ms,gbps,per_worker_network_s:link,headroom_s:.8842-Ck-link});
  }
  results.push({K,...counters,nonzero,trajectory,max_abs:Math.max(...trajectory),worker_component_s:Ck,scenarios});
 }
 return {p,steps,lambda,L,mu,eta,results};
}
console.log(JSON.stringify(simulate(),null,2));
