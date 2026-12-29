'use strict';
const $=id=>document.getElementById(id);
const records='https://github.com/3800656636/neural-network-programming/blob/paper-v2/';
const rec='robot/final/record/';
const scenes=[
 ['持物判断','第一次抓空后，再试一次','两条轨迹从同一初态出发。左侧继续原有动作，右侧读取网络内部的持物信号，在发现抓空后调整位置并重新抓取。','if not holding(object):\n    adjust_position()\n    grasp(object)','54.17% → 95.00%','全部 120 个条件下，从不重试与按持物信号重试的任务成功率。','retry','call_69230_1_1','call_69230_1_0','不重试','持物判断＋重试','69230'],
 ['技能组合','组合两个已学会的技能','同一台冻结模型先开启炉灶，再放置指定物体。两侧展示两条完整程序，物体分别为摩卡壶和平底锅。','turn_on(stove)\nplace(object, stove)','94 / 100','两项炉灶任务合计。直接调度和完整程序均成功 94 次。','combo','f1_pot_0_0_main','f1_fry_0_0_main','放置摩卡壶','放置平底锅','F1'],
 ...[[826,'视角 · 黑碗','相机视角',9,70,95,'k4'],[2247,'光照','光照变化',59,84,91],[11,'背景','背景变化',46,52,78],[1952,'布局','物体布局',15,18,23],[1938,'干扰物','新增干扰物',14,18,26],[751,'视角 · 摩卡壶','相机视角',9,70,95]].map(([id,label,kind,a,b,n,task='pot'])=>{
   const prefix='official_'+task+'_'+id+'_0_';
   return [label,kind+'下的位置修正','任务为'+(task==='k4'?'将黑碗放入抽屉并关闭抽屉':'开启炉灶并放置摩卡壶')+'。从相同的扰动条件出发，右侧利用辅助视觉定位给出目标，修正网络中参与定位的命题。','target = locate(aux_view)\nwrite(address, correction)\nread_position()',a+' / '+n+' → '+b+' / '+n,kind+'组的成功次数。此处展示原始定位失败、修正后成功的一例。','plus',prefix+'raw',prefix+'main','原始定位','命题修正',String(id)]
 })
];
const english=document.documentElement.lang==='en';
const tr=(zh,en)=>english?en:zh;
const success=tr('成功','Pass'),failure=tr('失败','Fail');
if(english){
 const labels={'相机视角':'Camera view','光照变化':'Lighting','背景变化':'Background','新增干扰物':'Distractors','物体布局':'Layout','黑碗':'Black bowl','摩卡壶':'Moka pot','平底锅':'Pan','首次受扰':'Perturbed','正常抓取':'Normal','重试':'Retry','继续':'Continue','物体入篮':'Basket','随机映射':'Random mapping','仅结构匹配':'Structure only','仅随机反馈':'Random feedback','结构＋随机反馈':'Structure + random','结构＋主动反馈':'Structure + active','铰接物体':'Hinged body','成功':success,'失败':failure};
 for(const rows of Object.values(DATA))for(const row of rows)for(let i=0;i<row.length;i++){
  if(typeof row[i]==='string')row[i]=labels[row[i]]||row[i].replace(/^场景 /,'Scene ');
 }
 const shots=[
 ['Grasp','A second try after a missed grasp','Both runs start from the same state. On the left the robot continues after missing the pot. On the right it reads an internal holding signal, repositions and tries again.','Success over 120 conditions, comparing no retry with a retry based on the holding signal.','No retry','Retry if not held'],
 ['Skills','One program, two objects','The frozen model turns on the stove, then places the requested object. Compare the moka pot and the frying pan.','Direct scheduling and the full program each completed 94 of the 100 stove trials.','Moka pot','Frying pan']];
 for(const [i,s] of scenes.entries()){
  if(i<2){[s[0],s[1],s[2],s[5],s[9],s[10]]=shots[i];continue}
  let label=['View · bowl','Lighting','Backdrop','Layout','Clutter','View · pot'][i-2];
  let kind=['Camera view','Lighting','Background','Object layout','Distractors','Camera view'][i-2];
  s[0]=label;s[1]=kind+' changes';
  s[2]=(i===2?'Put the bowl in the drawer and close it.':'Turn on the stove and place the moka pot on it.')+' Both runs use the same perturbation. On the right, an auxiliary view provides a target for correcting internal position estimates.';
  s[5]='Tasks completed across this group. This example shows a failure recovered by the correction.';s[9]='Original';s[10]='Corrected';
 }
}

let current=0,at=0,speed=1,running=!matchMedia('(prefers-reduced-motion: reduce)').matches,limit=0,last=0,loaded=[];
const file=(k,i)=>'frames/'+k+'-'+i+'.jpg';
let req=0,ready=false;
const cache={};
function download(k){
 if(!cache[k])cache[k]=new Promise((ok,fail)=>{
  const scr=document.createElement('script');
  scr.src='frames/'+k+'.js';scr.onload=ok;scr.onerror=()=>{delete cache[k];fail()};document.head.append(scr)
 });
 return cache[k]
}
const buttons=scenes.map((s,i)=>{
 const b=document.createElement('button');
 b.innerHTML='<img alt="" src="'+file(s[8],Math.floor(FRAMES[s[8]].steps.length*.66))+'"><span>'+s[0]+'</span>';
 b.onclick=()=>select(i);$('strip').append(b);return b;
});
function text(id,v){$(id).textContent=v}
function paint(){
 const s=scenes[current];
 [7,8].forEach((key,j)=>{
  const k=s[key],steps=FRAMES[k].steps;
  let i=0;while(i+1<steps.length && steps[i+1]<=at)i++;
  const im=$(j?'right':'left'),url=FRAMES[k].images?.[i]||file(k,0);
  const mark=k+':'+i+':'+ready;
  if(im.dataset.mark!==mark){im.src=url;im.dataset.mark=mark}
 });
 $('time').value=Math.min(limit,at);
 text('tick',Math.floor(Math.min(limit,at))+' / '+limit+tr(' 步',' steps'));
}
function select(i){
 current=(i+scenes.length)%scenes.length;const s=scenes[current];
 at=0;last=0;loaded=[];ready=false;const seq=++req;
 limit=Math.max(...FRAMES[s[7]].steps,...FRAMES[s[8]].steps);
 $('time').max=limit;
 for(const [idx,key] of ['scene','desc','snippet',null,null,null,null,null,'label0','label1'].entries())if(key)text(key,s[idx+1]);
 text('platform',s[6]=='plus'?'-Plus':'');text('shot','ID '+s[11]);text('counter','0'+(current+1)+' / 0'+scenes.length);
 $('result').innerHTML='<strong>'+s[4]+'</strong>'+s[5];
 buttons.forEach((b,j)=>{b.classList.toggle('active',current===j);b.setAttribute('aria-pressed',current===j)});
 const b=buttons[current],strip=$('strip');
 strip.scrollLeft=b.offsetLeft-strip.offsetLeft-(strip.clientWidth-b.offsetWidth)/2;
 paint();
 text('shot',tr('载入轨迹…','Loading…'));
 Promise.all([download(s[7]),download(s[8])]).then(()=>{
  if(seq!==req)return;
  for(const k of [s[7],s[8]])FRAMES[k].images.forEach(src=>{const img=new Image();img.src=src;loaded.push(img)});
  ready=true;paint();text('shot','ID '+s[11]);
 }).catch(()=>{if(seq===req)text('shot',tr('加载失败，请重新点选','Could not load. Select to retry.'))});
}
function frame(t){
 if(ready && running && !document.hidden && loaded.every(im=>im.complete)){
  if(last)at+=Math.min(t-last,100)*speed*limit/8300;
  if(at>limit*1.17)at=0;
  paint();
 }
 last=t;requestAnimationFrame(frame)
}
function pause(v){running=!v;text('play',running?'Ⅱ':'▶');$('play').setAttribute('aria-label',running?tr('暂停','Pause'):tr('播放','Play'))}
$('prev').onclick=()=>select(current-1);$('next').onclick=()=>select(current+1);
$('play').onclick=()=>pause(running);$('time').oninput=e=>{pause(true);at=+e.target.value;paint()};
$('speed').onclick=()=>{speed=speed===1?2:speed===2 ? 0.5 : 1;text('speed',speed+'×')};
pause(!running);select(0);requestAnimationFrame(frame);

const sets={
 retry:['持物重试','持物信号改变了哪一步？','60 个初态各含正常和首次受扰两种条件。根据相同决策点的分支记录比较三种规则，按持物信号执行时共完成 114 次。','初态 试验条件 首次信号 分支 从不重试 反转判断 持物重试',rec+'loop_pairs.json',6,[4,5,6]],
 combo:['技能组合','冻结技能库，改变调用顺序','两项炉灶任务共 100 次，双物体入篮另有 50 次。直接调度与完整程序在这两组任务的成功率相同。','试次 任务 禁用 直接调度 完整程序',rec+'bench_native.jsonl',4,[2,3,4]],
 order:['顺序泛化','选对了技能，物体都留下了吗？','独立改变物体和先后顺序。120 次调用的顺序均正确，其中 58 次在结束时两件物体均留在篮中。箭头两侧为物体编号。','试次 指定顺序 调用正确 保留第一件 保留第二件 均保留',rec+'basket_rows.json',5,[2,3,4,5]],
 plus:['环境变化','哪些条件下能恢复定位？','313 个官方扰动条件中，命题修正使 104 个失败任务恢复，也使 5 个成功任务失败。','编号 扰动 物体 原始定位 错位写入 命题修正',rec+'bench_plus.jsonl',5,[3,4,5]],
 res:['反馈写入','每轮反馈后，内部读出偏离目标多远？','311 次有效写入的中位残差，单位为毫米。测量网络内部定位读出与程序目标的距离。它与机械臂的实际到位误差是两个量。条长按对数刻度显示。','编号 扰动 写入前 第1轮 第2轮 第3轮',rec+'bench_plus.jsonl',-1,[2,3,4,5]],
 words:['语义对齐','从 330 个候选词中找出 30 个目标词','8 个模型各配 64 组词典。每种方法使用相同的 512 组条件，只有全部 30 个词都配对正确才计为整本恢复。图中统计整本恢复率。','模型 方法 词典编号 查询次数 匹配数 整本恢复','control/ablation/trials.csv',5,[]],
 physics:['物理动力学','临界推力的二分搜索','384 个受控仿真物体。比较提取的倾倒函数与独立物理判据，临界力相对误差的中位数为 0.58%。按未取整的原始值计算误差。','物体编号 场景 质量(kg) 参考力(N) 估计力(N) 相对误差(%)','work/phase2/out/physics/summary.json',-1,[]],
 lewm:['知识融合','两个知识来源能否共同起作用？','533 个需要明显移动的 Push-T 目标。比较方向、时间响应及二者组合时的平均到位误差，单位为格，越小越好。','序号 场景 目标 原始模型 仅方向 仅响应 联合使用','lewm/model-results/Le_goals.csv',-1,[3,4,5,6]]
};
if(english){
 const E={
 retry:['Grasp retry','When does the robot retry?','Each of 60 starting states was tested with and without a perturbed first grasp. At the same decision point, the holding signal led to 114 completions in 120 trials.','Initial state|Condition|First signal|Branch|Never retry|Inverted|Signal-based'],
 combo:['Skills','Same skills, different calls','100 stove trials and 50 basket trials. Direct scheduling and the full program reached the same success rates in both groups.','Trial|Task|Disabled|Direct|Program'],
 order:['New orders','Were both objects still in the basket?','All 120 programs called the requested skills in order. In 58 trials both objects stayed in the basket. The numbers identify the requested objects.','Trial|Order|Correct calls|First kept|Second kept|Both kept'],
 plus:['Perturbations','When did correction help?','Across 313 official conditions, correcting internal propositions recovered 104 failures and lost 5 previously successful trials. Compare the original, misplaced and targeted writes.','ID|Change|Object|Original|Misplaced|Corrected'],
 res:['Feedback','How close was the readout to its target?','Median residual across 311 writes in millimeters, on a log scale. This measures the gap between the internal readout and the requested position. Physical placement error is measured separately.','ID|Change|Before|Round 1|Round 2|Round 3'],
 words:['Alignment','Find 30 words among 330 candidates','Eight models and 64 dictionaries each. The chart shows how often all 30 matches were correct across the same 512 conditions per method.','Model|Method|Dictionary|Queries|Matches|All correct'],
 physics:['Physics','Searching for the tipping threshold','For 384 simulated objects, compare the extracted tipping function with an independent physical test. Median relative error was 0.58%, calculated before rounding.','Object|System|Mass (kg)|Reference (N)|Estimate (N)|Error (%)'],
 lewm:['Transfer','Can two sources of knowledge work together?','Mean placement error for 533 Push-T targets requiring substantial movement. Direction and response-time information are applied separately and together. Lower is better.','ID|Scene|Target|Original|Direction|Response|Both']
 };
 for(const [k,row]of Object.entries(E))sets[k].splice(0,4,...row)
}

let key,headers,view,page,sortIndex=-1,ascending=true;
const limitRows=10,fmt=v=>v.toLocaleString('zh-CN'),avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const pct=(a,j)=>100*avg(a.map(x=>+(x[j]===success)));
const median=a=>a.sort((x,y)=>x-y)[Math.floor(a.length/2)];
function chart(){
 const rows=DATA[key],S=sets[key];
 let values=S[6].map(j=>[headers[j],key==='lewm'?avg(rows.map(x=>x[j])):key==='res'?median(rows.map(x=>x[j])):pct(rows,j),j===S[5]]);
 if(key==='words')values=[...new Set(rows.map(r=>r[1]))].map(m=>[m,pct(rows.filter(x=>x[1]===m),5),m==='结构＋主动反馈']);
 if(key==='physics')values=[.5,1,2,5,10].map(e=>[tr('误差 ≤ ','Error ≤ ')+e+'%',100*rows.filter(r=>r[5]<=e).length/rows.length,e===1]);
 $('chart').innerHTML='';
 values.forEach(([label,val,on],j)=>{
  let w=key==='lewm'?val*4.8:key==='res'?Math.log10(val/.001)*20:val;
  let unit=key==='lewm'?tr(' 格',' cells'):key==='res'?' mm':'%';
  const el=document.createElement('div');el.className='barrow'+(on||S[5]<0&&j==values.length-1?' hot':'');
  el.innerHTML='<span>'+label+'</span><i><em style="width:0"></em></i><b>'+val.toFixed(key==='res'?4:2)+unit+'</b>';
  $('chart').append(el);requestAnimationFrame(()=>requestAnimationFrame(()=>el.querySelector('em').style.width=Math.min(100,Math.max(0,w))+'%'))
 })
}
const buttons2={};
function options(id,items){$(id).replaceChildren(...items.map(([label,val])=>new Option(label,val)))}
function choose(k){
 key=k;const s=sets[k],rs=DATA[k];headers=s[3].split(english?'|':' ');sortIndex=-1;ascending=true;
 for(const [n,b]of Object.entries(buttons2)){b.classList.toggle('active',n===k);b.setAttribute('aria-pressed',n===k)}
 text('chartTitle',s[1]);text('detail',s[2]);$('source').href=records+s[4];$('source').textContent=k==='physics'?tr('实验摘要 ↗','Summary ↗'):k==='combo'?tr('炉灶记录 ↗','Stove data ↗'):tr('原始数据 ↗','Source data ↗');
 $('basketLink')?.remove();
 if(k==='combo'||k==='physics'){const a=document.createElement('a');a.id='basketLink';a.style.marginLeft='14px';a.href=k==='combo'?records+rec+'basket_rows.json':'https://github.com/3800656636/neural-network-programming/releases/download/paper-v2/multimodal-02.zip';a.textContent=k==='combo'?tr('入篮记录 ↗','Basket data ↗'):tr('逐物体数据 ↓','Object data ↓');$('source').after(a)}
 const groups=[...new Set(rs.map(r=>r[1]))];options('group',[[tr('全部分组','All groups'),''],...groups.map(v=>[v,v])]);$('group').parentNode.hidden=groups.length===1;
 const cond=s[5]<0?[]:[[success,success],[failure,failure]];
 if(k==='plus')cond.push([tr('由失败恢复','Recovered'),'recover'],[tr('由成功退化','Regressed'),'lose']);
 options('condition',[[s[5]<0?tr('全部','All'):headers[s[5]]+tr(' · 全部',' · All'),''],...cond]);$('condition').parentNode.hidden=!cond.length;
 $('search').value='';chart();filter()
}
for(const [k,s]of Object.entries(sets)){
 const b=document.createElement('button');b.textContent=s[0];b.onclick=()=>choose(k);buttons2[k]=b;$('sets').append(b)
}
function filter(){
 const g=$('group').value,q=$('search').value.trim().toLowerCase(),c=$('condition').value;
 view=DATA[key].filter(x=>(!g||x[1]===g)&&(!q||x.join(' ').toLowerCase().includes(q))&&
 (!c||(c==='recover'?x[3]===failure&&x[5]===success:c==='lose'?x[3]===success&&x[5]===failure:x[sets[key][5]]===c)));
 if(sortIndex>=0)view.sort((a,b)=>(ascending?1:-1)*String(a[sortIndex]).localeCompare(String(b[sortIndex]),'zh-CN',{numeric:true}));
 page=0;table()
}
function table(){
 const headerRow=document.createElement('tr');
 headers.forEach((h,i)=>{const c=document.createElement('th'),b=document.createElement('button');b.textContent=h+(i===sortIndex?(ascending?' ↑':' ↓'):'');b.title=tr('按'+h+'排序','Sort by '+h);b.onclick=()=>{ascending=i===sortIndex?!ascending:true;sortIndex=i;filter()};c.append(b);headerRow.append(c)});
 $('th').replaceChildren(headerRow);$('tb').replaceChildren();
 for(const row of view.slice(page*limitRows,(page+1)*limitRows)){
  const r=document.createElement('tr');
  row.forEach(v=>{const c=document.createElement('td');c.textContent=v;c.className=v===success?'good':v===failure?'bad':'';r.append(c)});$('tb').append(r)
 }
 if(!view.length)$('tb').innerHTML='<tr><td colspan="'+headers.length+'">'+tr('没有符合条件的记录，请调整筛选条件。','No matching records. Try a different filter.')+'</td></tr>';
 text('pageInfo',fmt(view.length)+tr(' 条匹配 · 第 ',' records · Page ')+(page+1)+' / '+Math.max(1,Math.ceil(view.length/limitRows))+tr(' 页',''));
 $('back').disabled=!page;$('more').disabled=(page+1)*limitRows>=view.length;$('csv').disabled=!view.length
}
$('back').onclick=()=>{page--;table()};$('more').onclick=()=>{page++;table()};
$('search').oninput=filter;$('group').onchange=$('condition').onchange=filter;
$('csv').onclick=()=>{
 const a=document.createElement('a'),csv=[headers,...view].map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n');
 const url=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}));a.href=url;a.download='NNP-'+key+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000)
};
$('toData').onclick=()=>{choose(scenes[current][6]);$('archive').scrollIntoView()};
text('count',tr('8 组数据 · ','8 datasets · ')+fmt(Object.values(DATA).reduce((s,x)=>s+x.length,0))+tr(' 条记录（部分来自同一试次）',' records (some share trials)'));
choose('retry');
