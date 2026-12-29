'use strict';
// Refresh a whole episode when the readout or episode changes. Each packed byte
// holds four slot IDs. Zero denotes membership outside the three displayed nodes.
(()=>{
const names=[
 ['drawer_open','抽屉打开','Drawer open','抽屉打开了吗？','Is the drawer open?','在同一条轨迹中，抽屉打开时，归入簇 1.3 的位置通常更多。切换到“推抽屉”，观察同一簇的另一种读法。','More slots tend to belong to cluster 1.3 when the drawer is open. Switch to “Pushing” for another readout of the same cluster.'],
 ['pushing','推抽屉','Pushing','夹爪在推抽屉吗？','Is the gripper pushing?','仿真中，夹爪接触抽屉且抽屉正在关合时记为真。这个判断与打开状态共享簇 1.3，但按相反方向读数。','The simulator checks for contact while the drawer is closing. This readout uses cluster 1.3 again, this time with the sign reversed.'],
 ['ee_drawer_dist','夹爪距离','Distance','夹爪离抽屉有多远？','How far is the gripper?','同一个簇 1.3 还跟随夹爪与抽屉的距离变化。这里比较两条曲线的排序，距离取自仿真坐标。','Cluster 1.3 also tracks the distance between the gripper and drawer. The score compares ranks against distances from simulator coordinates.'],
 ['drawer_closed','抽屉闭合','Drawer closed','抽屉关好了吗？','Is the drawer closed?','沿四级聚类路径找到 4.1.3.2。这个簇的计数通常在抽屉关好时更低，读出时将计数取负。','The four-level path ends at 4.1.3.2. Fewer slots typically match once the drawer is closed, so the score uses the negative count.'],
 ['bowl_inside','碗在抽屉内','Bowl inside','碗已经放进去了吗？','Is the bowl inside?','簇 5.1.2 的计数与碗是否进入底层抽屉相关。橙色线显示仿真环境给出的物体包含关系。','Counts for cluster 5.1.2 track whether the bowl is inside the bottom drawer. The orange line shows the containment test in the simulator.']
];
const C=CLUSTERS,bytes=atob(C.packed),eng=english, pad=n=>String(n).padStart(2,'0');
let ep=0,kind=0,win=0,offset=0,current,playing=false,trail=[],truth=[],dist=false;
const metrics=names.map((s,k)=>{
 const b=document.createElement('button');b.textContent=s[eng?2:1];b.onclick=()=>{kind=k;refresh()};$('concepts').append(b);return b;
});
const tiles=C.frames.map((_,i)=>{
 $('episode').add(new Option(pad(i),i));const b=document.createElement('button');
 b.onclick=()=>{ep=i;win=0;refresh()};$('tiles').append(b);return b;
});
const maps=Array.from({length:5},(_,i)=>{
 const a=document.createElement('div');a.innerHTML='<span>R'+(i+1)+'</span><canvas width="240" height="240"></canvas><strong></strong>';
 $('maps').append(a);return [a.querySelector('canvas').getContext('2d'),a.querySelector('strong')]
});
const hit=(frame,j)=>((bytes.charCodeAt(frame*180+(j>>2))>>((j%4)*2))&3)===current.cls;
function show(){
 const n=offset+win;
 for(let j=0;j<5;j++){
  const [ctx,label]=maps[j];let nt=0;
  for(let q=0;q<144;q++){
   const h=hit(n,j*144+q);nt+=Number(h);ctx.fillStyle=h?'#c2f08f':'#345048';ctx.fillRect(q%12*20+1,Math.floor(q/12)*20+1,17.6,17.6)
  }
  label.textContent=nt+' / 144';
 }
 text('stamp',(win+1)+' / '+trail.length);
 text('sum',tr('命中 ','Matches ')+trail[win]+' / 720');
 text('truth',tr('仿真值 · ','Simulator · ')+(dist?truth[win].toFixed(1)+' cm':truth[win]?tr('是','Yes'):tr('否','No')));
 $('cursor').setAttribute('transform','translate('+(5+win*640/(trail.length-1))+' 0)');
 $('window').value=win;
}
function refresh(){
 const s=names[kind];current=C.readouts[s[0]];dist=s[0]==='ee_drawer_dist';
 const metric=dist?tr('秩相关 ρ','Spearman ρ'):'AUC';
 offset=C.frames.slice(0,ep).reduce((a,b)=>a+b.length,0);
 const len=C.frames[ep].length;
 win=Math.min(win,len-1);$('window').max=len-1;$('episode').value=ep;
 text('clusterID',tr('命题簇 ','Cluster ')+current.path);
 text('conceptPath',tr('层次路径  ','CLUSTER PATH  ')+current.path.split('.').join(' → '));
 text('conceptTitle',s[eng?4:3]);text('conceptText',s[eng?6:5]);
 text('goldScore',metric+' '+current.mean.toFixed(4));text('interval',tr('95% 置信区间 ','95% CI ')+current.ci.map(x=>x.toFixed(4)).join(' – '));
 text('curveHelp',dist?tr('ρ 越接近 1，运动过程中的相对远近排序越一致。两条曲线各自缩放。','A higher ρ means closer agreement about relative distances. The two traces are scaled independently.'):tr('AUC 衡量区分两种状态的能力。0.5 对应随机排序，1 对应完全区分。','AUC measures how well the readout separates two states. Chance ranking scores 0.5 and perfect separation scores 1.'));
 text('legendTruth',dist?tr('距离（独立刻度）','Distance (separate scale)'):tr('仿真值（高为是）','Simulator (high = yes)'));
 metrics.forEach((b,i)=>b.setAttribute('aria-pressed',i===kind));
 tiles.forEach((b,i)=>{
  const val=current.score[i];b.style.background='hsl(156 38% '+(95-60*Math.max(0,Math.min(1,val)))+'%)';
  b.title=tr('轨迹 ','Episode ')+pad(i)+' · '+metric+' '+val.toFixed(4);b.setAttribute('aria-label',b.title);b.setAttribute('aria-pressed',ep===i)
 });
 text('epScore',pad(ep)+' · '+metric+' '+current.score[ep].toFixed(4));
 trail=C.frames[ep].map((_,i)=>{let n=0;for(let j=0;j<720;j++)n+=Number(hit(offset+i,j));return n});
 truth=current.truth.slice(offset,offset+len);
 function line(arr,step){
  const max=Math.max(...arr,0.00001);
  return arr.map((v,i)=>{const x=5+i*640/(len-1),y=131-119*v/max;return !i?'M5 '+y:step?'H'+x+'V'+y:'L'+x+' '+y}).join(' ')
 }
 $('trace').innerHTML='<path d="M5 12H645M5 71H645M5 131H645" stroke="#38544c"/><path d="'+line(truth,!dist)+'" stroke="#ffb886" stroke-width="3" fill="none"/><path d="'+line(trail,false)+'" stroke="#c2f08f" stroke-width="3.5" fill="none"/><path id="cursor" d="M0 2V141" stroke="#fff" stroke-dasharray="5 4" stroke-width="2"/>';
 show()
}
function toggle(on){playing=on;text('doTrace',on?'Ⅱ':'▶')}
$('window').oninput=e=>{toggle(false);win=+e.target.value;show()};
$('episode').onchange=e=>{ep=+e.target.value;win=0;refresh()};
$('doTrace').onclick=()=>toggle(!playing);
$('trace').onclick=e=>{const a=e.currentTarget.getBoundingClientRect();toggle(false);win=Math.max(0,Math.min(trail.length-1,Math.round((e.clientX-a.left)/a.width*(trail.length-1))));show()};
let visible=false;
new IntersectionObserver(entries=>visible=entries[0].isIntersecting).observe($('maps'));
setInterval(()=>{if(playing&&visible&&!document.hidden){win=(win+1)%trail.length;show()}},240);
refresh();toggle(!matchMedia('(prefers-reduced-motion: reduce)').matches);
})();

const MOTION={};
(()=>{
const modes=['main','toggle','noA','noB'],cold=['#91d6ff','#92e5df'],mLabels=[['完整写入','Full'],['颠倒条件','Flip rule'],['遮住甲','Hide A'],['遮住乙','Hide B']];
const dirs=tr(['三点','一点','十一点','九点','七点','五点'],['3 o’clock','1 o’clock','11 o’clock','9 o’clock','7 o’clock','5 o’clock']);
const speeds=tr(['极慢','慢','中速','快','极快'],['Very slow','Slow','Medium','Fast','Very fast']);
const speed=[.7,1.1,1.5,1.9,2.3];
const name=k=>speeds[Math.floor(k/6)]+tr('向',' · ')+dirs[k%6];
const vec=k=>[Math.cos(k%6*Math.PI/3)*speed[Math.floor(k/6)],Math.sin(k%6*Math.PI/3)*speed[Math.floor(k/6)]];
let seed=6201,program=0,mode=0,states=[19,15],model,vecs=[],start=0,visible=false;
let playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;
const panels=[tr('甲 · 条件','A · Condition'),tr('乙 · 输入','B · Input'),tr('甲 · 下一步','A · Next')].map((label,i)=>{
 const section=document.createElement('div');section.innerHTML='<span>'+label+'</span><canvas width="480" height="480"></canvas><b></b>';
 $('balls').append(section);return [section.querySelector('canvas').getContext('2d'),section.querySelector('b')]
});
function dial(i,f){
 const ctx=panels[i][0];ctx.clearRect(0,0,480,480);
 ctx.strokeStyle='#35534b';ctx.lineWidth=2;
 for(const rad of [61,131,200]){ctx.beginPath();ctx.arc(240,240,rad,0,2*Math.PI);ctx.stroke()}
 for(let j=0;j<6;j++){
  const a=j*Math.PI/3;ctx.beginPath();ctx.moveTo(240,240);ctx.lineTo(240+200*Math.cos(a),240-200*Math.sin(a));ctx.stroke()
 }
 function path(v,c,r,hollow){
  const x=87*v[0],y=-87*v[1],dx=240+f*x,dy=240+f*y;
  ctx.strokeStyle=c;ctx.fillStyle=c;ctx.lineWidth=hollow?4:5;ctx.setLineDash(hollow?[10,8]:[]);
  ctx.beginPath();ctx.moveTo(240,240);ctx.lineTo(240+x,240+y);ctx.stroke();ctx.setLineDash([]);
  ctx.beginPath();ctx.arc(dx,dy,r,0,Math.PI*2);if(hollow)ctx.stroke();else ctx.fill()
 }
 if(i===2){path(vecs[2],'#fbb681',30,true);path(vecs[3],'#c2f08f',18,false)}
 else path(vecs[i],cold[i],18,false);
}
function draw(f){if(vecs.length)for(let i=0;i<3;i++)dial(i,f)}
function tick(ts){
 if(playing&&visible&&!document.hidden){if(!start)start=ts;draw(Math.min(1,((ts-start)%2400)/1700))}
 requestAnimationFrame(tick)
}
new IntersectionObserver(e=>{visible=e[0].isIntersecting}).observe($('balls'));
function play(flag){playing=flag;text('playBall',flag?tr('暂停','Pause'):tr('播放','Play'));if(!flag)draw(1)}
$('playBall').onclick=()=>play(!playing);
const picks=[0,1].map(i=>{
 const d=document.createElement('div');
 d.innerHTML='<strong>'+tr(['甲','乙'],['A','B'])[i]+'</strong><select></select><select></select><span></span>';
 const [s,t]=d.querySelectorAll('select');s.setAttribute('aria-label',d.firstChild.textContent+tr('速度',' speed'));t.setAttribute('aria-label',d.firstChild.textContent+tr('方向',' direction'));
 speeds.forEach((v,k)=>s.add(new Option(v,k)));dirs.forEach((v,k)=>t.add(new Option(v,k)));
 s.onchange=t.onchange=()=>{states[i]=+s.value*6 + +t.value;refresh()};
 $('ballControls').append(d);return [s,t,d.lastChild]
});
const switches=mLabels.map((l,i)=>{const b=document.createElement('button');b.textContent=tr(...l);b.onclick=()=>{mode=i;refresh()};$('modes').append(b);return b});
function refresh(){
 if(!model)return;
 const [a,b]=states,flag=model.masks[program][a],gold=model.rules[program][flag][b];
 const v=model.values[modes[mode]],ix=3*(900*program+a*30+b),error=v[ix+2];
 vecs=states.map((k,i)=>{
   const j=((2*program+i)*30+k)*2;
   const [s,t,p]=picks[i];s.value=Math.floor(k/6);t.value=k%6;
   const [id,code,n]=model.states[k];
   p.textContent=tr('簇 ','Cluster ')+id+tr(' · 词码 ',' · Code ')+code+tr(' · 样本 ',' · n = ')+n;
   return [model.x[j],model.x[j+1]]
 });
 vecs.push(vec(gold),[v[ix],v[ix+1]]);
 let passed=0;
 for(let z=program*2700+2;z<(program+1)*2700;z+=3)passed+=Number(v[z]<=.1);
 panels[0][1].textContent=name(a);panels[1][1].textContent=name(b);
 panels[2][1].textContent=tr('目标 ','Target ')+name(gold);
 text('flowText',tr('甲选中规则表 ','A selects table ')+(1+flag)+tr('，乙查表得到目标 ',' · B looks up ')+name(gold)+tr('。','.')+(mode?tr(' 干预只改变模型执行，目标保持不变。',' Intervention changes execution only. The target stays fixed.'):''));
 switches.forEach((s,i)=>s.setAttribute('aria-pressed',mode===i));
 text('ballError',error.toFixed(5));text('caseScore',passed+' / 900');
 text('verdict',error<=.1?tr('通过','Pass'):tr('未通过','Fail'));$('verdict').className=error<=.1?'good':'bad';
 start=0;draw(1)
}
function decode(s){return new Float32Array(Uint8Array.from(atob(s),a=>a.charCodeAt(0)).buffer)}
async function loadSeed(){
 const target=+$('seed').value;seed=target;
 if(!MOTION[target]){
  text('flowText',tr('正在读取冻结模型的输出…','Loading model outputs…'));
  $('motion').classList.add('loading');
  try{await new Promise((ok,fail)=>{
   const s=document.createElement('script');s.src='motion/'+target+'.js';s.onload=ok;s.onerror=fail;document.head.append(s)
  })}catch(e){if(target===seed){text('flowText',tr('加载失败，请重选模型。','Load failed. Select another seed.'));$('motion').classList.remove('loading');if(model){$('seed').value=model.seed;seed=model.seed;refresh()}}return}
 }
 if(seed!==target)return;
 model=MOTION[target];model.seed=seed;
 if(!model.x){model.x=decode(model.inputs);model.values={};for(const k of modes)model.values[k]=decode(model.results[k])}
 $('motion').classList.remove('loading');
 $('vocab').href=records+'control/retrained/'+seed+'/translation.csv';
 refresh()
}
for(let i=0;i<8;i++){$('seed').add(new Option(6201+i,6201+i));$('program').add(new Option('P0'+(i+1),i))}
$('seed').onchange=loadSeed;
$('program').onchange=e=>{program=+e.target.value;refresh()};
$('another').onclick=()=>{states=states.map(k=>(k+1+Math.floor(Math.random()*29))%30);refresh()};
const obs=new IntersectionObserver(entries=>{if(entries[0].isIntersecting){obs.disconnect();loadSeed()}},{rootMargin:'550px'});obs.observe($('motion'));
play(playing);requestAnimationFrame(tick);
})();
