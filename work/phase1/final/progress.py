"""Immutable as-of report. Read only complete lines, require full control groups for comparisons."""
import csv,datetime as dt,hashlib,collections,sys,json
from board import *
from basket_grade import info,criterion
folder=Path('../../outputs/世界模型编程/封闭实验/进度记录')
folder.mkdir(exist_ok=True)
def snap(name):
 p=R/(name+'.jsonl')
 if not p.exists():return []
 b=p.read_bytes()
 rows=[json.loads(x)for x in b.split(b'\n')[:-1]if x.strip()]
 assert len(rows)==len({r['id']for r in rows})
 return rows
def cs(name,rows):
 with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
  g=csv.DictWriter(f,fieldnames=list(rows[0]))
  g.writeheader();g.writerows(rows)
stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S')
dest=folder/stamp;dest.mkdir()
counts={'bench_native':1100,'bench_plus_clean':500,'bench_plus':2893,'basket':340,'loop':240,'loop_online':240,'constant':1280,'bridge_live':1632,'field_live':288,'u_live':384}
rows={k:snap(k)for k in counts}
active=sum(map(len,rows.values()));n=sum(counts.values())
tests=rows['bench_native']+rows['bench_plus_clean']+rows['bench_plus']
assert all(u['lock']==sha(P/'lock_main.json')for u in tests)
groups,audit=paired_sets(tests)
lengths=dict(f1=11,clean=5,official=5,supp=5,repeat=2)
blocks={p:[x for x in groups if 'main'in x and bare(x['main'])==p and len(x)==nn]for p,nn in lengths.items()}
clean={(u['main']['scene'],u['main']['index']):u for u in blocks['clean']}
assert len(blocks['f1'])==100 and len(blocks['official'])==313 and len(clean)==100
out=[]
add=out.append
add('# 神经网络可编程性研究 · 第一阶段进度快照\n')
add('**归档时刻 '+stamp[:4]+'-'+stamp[4:6]+'-'+stamp[6:8]+' '+stamp[9:11]+'时'+stamp[11:13]+'分 UTC**。进度按写完的逐回合记录计算，配对表只取同一条件下所有对照都跑完的组。后续结果另出终版。')
add(f'\n**主执行清单 {active:,}/{n:,} 条，完成 {100*active/n:.1f}%。** 这个分母把各实跑对照分别计数。它不包含训练、校准、开发、条件判别、重放核验、离线策略复用和 DROID 视频。它衡量计算进度，不衡量论文已经证明了多少。\n')
add('| 实跑队列 | 已记账 | 计划 | 待跑 |\n|---|---:|---:|---:|')
titles=['F1 厨房，11 组对照','F2 Plus 干净参考','F2 官方选定的 313 项 × 5','F2 自建外观与多因素 160 项 × 5','F2 轮换初态 264 项 × 2','F1 客厅单件、两件及顺序','F3 原程序与取反','F3 同址、错址实跑','F2 固定单相机修正','F2 × F3 单相机条件程序','F3 实机腕部预测器 W 迁入模拟','F3 实机预测器 U 迁入模拟']
vec=[len(rows['bench_native']),len(rows['bench_plus_clean'])]+[sum(bare(x)==k for x in rows['bench_plus'])for k in ['official','supp','repeat']]+[len(rows[k])for k in list(counts)[3:]]
tot=[1100,500,1565,800,528,340,240,240,1280,1632,288,384]
assert sum(vec)==active and sum(tot)==n
for title,c,N in zip(titles,vec,tot):add(f'| {title} | {c} | {N} | {N-c} |')
add('\n## F1　指定动作、顺序和目标能否改变实际行为\n')
add('模型看到单技能示范。人给出词和执行顺序。严格成功要求按给定顺序首次满足两个条件，且最后 5 步同时保持。闭环控制使用手部位姿，真实目标状态只在结束后核对。\n')
lab=dict(pot='先开炉再放壶',fry='先开炉再放锅',k4='放碗后关抽屉',all='合并')
names=dict(main='命题写入',raw='保留原定位',misplaced='定位错址',wrist='腕部直接定位',fixed='不做位置修正',direct='直接调用相同技能',direct_fixed='直接调用固定轨迹',badcmd='错址写动作',off='关闭动作写入',swap='互换物体词',reverse='倒序')
add('| 厨房 | 放壶 /50 | 放锅 /50 | 严格成功 /100 | 曾同时满足目标 |\n|---|---:|---:|---:|---:|')
for tag in names:
 w=[g[tag]for g in blocks['f1']]
 a,b=[sum(x['sim']['ordered']for x in w if x['scene']==s)for s in ('pot','fry')]
 add(f"| {names[tag]} | {a} | {b} | {a+b} | {sum(t['sim']['ever']for t in w)} |")
o=read(R/'order_summary.json')['all']
add(f"""\n**同起点换词的关键核验**　对 100 个初态、两种指令共 200 条做了动力学重放。两次决策和腕部观测逐项验哈希。原指令 {o['exclusive']['main']}/100，换物体词按新要求 {o['exclusive']['swap']}/100，同一起点两种要求都做到 {o['exclusive']['both']}/100。还要求另一物体始终没上炉。倒序按倒序要求得 {o['reverse_requested']}/100。故按原目标打零分不表示模型没动。零完整任务示范仅约束本轮训练，基础模型预训练不能穷举排除。\n""")
basket=rows['basket']
assert all(r['lock']==sha(P/'lock_basket.json')for r in basket)
b=[info(x)for x in basket];pairs=collections.defaultdict(dict);orders=collections.defaultdict(list)
for x in b:
 if x['stage']=='pair':pairs[x['index']][x['mode']]=x
 if x['stage']=='order':orders[x['index']].append(x)
full=[g for g in pairs.values()if len(g)==4];choices=[g for g in orders.values()if len(g)==12]
add('### 客厅跨场景程序\n')
add('冻结厨房状态机。只用客厅四个单技能建立外部翻译器、轨迹库和腕部位置补偿。物品顺序和两个投放位置人为指定。累计 160 条单件校准和训练轨迹。单件开发中按 4 物体 × 5 个起点 × 2 个投放位置测得 34/40，调过位置、时间和抓取高度后 38/40。正式封存后不再调参。\n')
add('| 条件 | 成功 | 分母 | 指令全对 | 520 步内结束且成功 |\n|---|---:|---:|---:|---:|')
def stat(title,a):
 if a:add(f"| {title} | {sum(u['success']for u in a)} | {len(a)} | {sum(u['command_ok']for u in a)} | {sum(u['success']and u['steps']<=520 for u in a)} |")
stat('留出的四种单件',[x for x in b if x['stage']=='single'])
for k,y in [('write','汤罐再奶酪盒'),('direct','直接调用'),('wrong','动作错址'),('off','动作关闭')]:stat(y,[g[k]for g in full])
stat('12 种有序双件，已完成整组',[q for g in choices for q in g])
add(f'\n官方双件已完成 {len(full)}/50 个起点全部四臂对照。附加同起点重排完成 {len(choices)}/10 组，要求另外两件始终没入篮。未齐的组不推断。\n')
add('## F2　陌生环境下能恢复多少\n')
add('实际补偿路径先由腕部画面估计位置，再选择 32 处第四轮内部命题，反馈修正 3 次，交给原第五轮继续预测。保留原定位、位置错址、直接给相同腕部位置和关闭位置修正均保留同一命令。固定轨迹列仍有动作词写入。\n')
add('| 条件 | 总数 | 原定位 | 正址 | 错址 | 直接腕部 | 固定轨迹 | 救回 / 新损 | 净增百分点 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|')
table=[]
cn={'background':'背景','view':'相机视角','light':'光照','add':'新干扰物','layout':'原物布局','appearance':'目标材质外观','multi':'多因素合并'}
def compare(t,g):
 if not g:return
 q=sorted(set.intersection(*(set(a)for a in g)))
 count={k:sum(a[k]['sim']['ordered']for a in g)for k in q}
 z=lambda a,k:a[k]['sim']['ordered']
 pos=sum(z(a,'main')and not z(a,'raw')for a in g);neg=sum(not z(a,'main')and z(a,'raw')for a in g)
 n=len(g);delta=(pos-neg)*100/n
 seq=' | '.join(str(count.get(k,'—'))for k in ['raw','main','misplaced','wrist','fixed'])
 add(f'| {t} | {n} | {seq} | {pos} / {neg} | {delta:+.1f} |')
 table.append(dict(条件=t,数量=n,原定位=count['raw'],正址=count['main'],错址=count.get('misplaced'),直接腕部=count.get('wrist'),固定轨迹=count.get('fixed'),救回=pos,损坏=neg,净增百分点=delta))
for kind,title in [('clean','干净'),('official','Plus 官方子集'),('supp','自建附加进度'),('repeat','轮换起点进度')]:
 a=blocks[kind];compare(title,a)
 for key in ('pot','k4'):compare(title+' · '+lab[key],[g for g in a if g['main']['scene']==key])
 if kind!='clean':
  for k,name in cn.items():compare(title+' · '+name,[g for g in a if card(g['main'])[0]==k])
cs('扰动对照',table)
q=relative(blocks['official'],clean)
add(f"""\n对于 {q['matched']} 项同初态、仅改视觉的官方任务，原定位由成功转为失败 {q['raw_break']} 次，正址救回其中 {q['rescued']} 次，仍未救回 {q['still_lost']} 次，同时新增失败 {q['new_failure']} 次。它们只有 {q['n_init']} 个不同的原始起点。表中 313 项的救回列是直接比较两臂，包含变布局等条件，口径不同。官方子集中厨房 3 是严格未见程序，厨房 4 用过开发数据。自建外观和多因素不是官方分数。
 
**现有结论**　冻结模型内部位置计算可定向修复。直接腕部对照持平，固定轨迹整体更高，不能声称内部编辑是唯一来源或比已有控制方法更好。为隔离额外相机和重复执行，另测单机位固定修正、单机位内部条件程序。\n""")

add('## F3　判断条件是从哪里来的\n')
add('原生壶判断来自第五轮比较器第 91 个位置，决策前只看外部相机。首次开发命名方向判反，0/25。用另采的张开夹爪前后片段给两簇定向并冻结。物理真值要求 10 步中至少 8 步双指接触，同时物体比起始高 45 毫米。这项检验测当下是否带物，未测抓力与未来滑落。\n')
add('| 单技能验证 | 结果 | 对照 |\n|---|---:|---|\n| 壶，新起点 | 154/160 | TP 94，TN 60，FP 3，FN 3。AUC 0.985。开度 159/160 |\n| 壶，给夹指物理限位 | 90/96 | 开度 28/96 |\n| 换锅直接读原门 | 69/160 | 平衡准确率 51.6% |\n| 锅上另行定位 97 号门 | 118/120 | 需 120 个匿名单技能片段做定位，换了位置与阈值 |\n')
add('### 首抓后判断一次，若空手则重抓，第二次仍空手则结束\n')
add('| 首判断规则 | 普通 /60 | 首抓偏差 /60 | 总成功 /120 | 平均步数 | 来源 |\n|---|---:|---:|---:|---:|---|')
loop=read(R/'loop_summary.json')['groups']
for k,t in [('main','原生条件'),('reverse','取反'),('live_exchange','第四轮同址异簇'),('live_remote','同幅错址'),('never','从不重抓'),('always','总是重抓'),('aperture','按开度'),('oracle','按物理真值'),('same','同簇置换'),('rotate','旋转通道'),('random','随机方向')]:
 a,b,c=[loop[q]['arms'][k]for q in ('standard','shift','all')]
 src='实跑'if k in ['main','reverse','live_exchange','live_remote']else '实跑分支复用'
 add(f"| {t} | {a['success']} | {b['success']} | {c['success']} | {c['steps']:.1f} | {src} |")
add("""
- 首抓偏差为 42 至 70 毫米，样本各占一半。第一次条件判对 112/120。受扰时从 12/60 提至 56/60，普通首抓从 53/60 提至 57/60。两种机制同时存在，触发重试和第二次精定位。程序并非无限次重抓。
- 把第四轮一个 256 维向量换成异簇中心，58 个首次决定改变，25 次由成功变失败，1 次反向。与原门相差 20 个百分点，按 60 个初态配对的 95% 区间为 12.5 至 27.5 个百分点。错址后无分支变化。原门仅比开度多 3 次，配对双侧 p 为 0.25。
- 追加的同起点自然历史互换中，在 51 个和 50 个满足互换条件的原正确样本上，第四轮只换新提议，持物转空手 41/51，反向 0/50。只换第五轮新提议为 50/51 和 14/50。旧记忆与新提议一起换、保留图像上下文后为 50/51 和 50/50。按已核验的实际分支重算任务成功数为 50/120。这项分析在查看原结果后提出，不能当作额外独立实跑。
""")
add('## DROID 公开实机录像，离线评估\n')
add('判据由本助手从独立外部相机的五帧画面复核中点。可移动物离开支撑并跟随机械手算持物。空夹、只推、固定部件算空手，遮挡与支撑不明保留为不确定。缺少实物接触真值和独立人类复评。全部均为离线判别，没有让实体设备执行。\n')
add('早期 droid_100 探索为 53 个事件，38 个可判，来自 15 个回合。腕部盲读 AUC 0.682，外部机位 0.664。以下三批来自 DROID 1.0.1，彼此不重叠。C 在实机外部相机训练后看腕部。W 直接用腕部预测未来视觉。U 用腕部图像预测未来画面与本体感觉，未输入测得的高度或夹爪开度。\n')
add('| 轨迹组 | 可判 / 总数 | 持物 | 空手 | C 号门 | U 单项 | U 组合 | U 预测抬升 | 实测抬升 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|')
cir=read(R/'circuit_summary.json')
for k,label in [('d2','第一批'),('w','第二批'),('u','第三批'),('holdout','回查前两批'),('all','汇总')]:
 z=cir[k];a=z['classes'];b=a['distributed']
 scores=' | '.join(f"{a[u]['auc']:.3f}"for u in ['C','single','distributed','height','up'])
 add(f"| {label} | {z['judged']}/{z['total']} | {b['pos']} | {b['n']-b['pos']} | {scores} |")
add("""
后五列均是 AUC，0.5 代表排序接近随机，不是准确率。第一、二批原生门 C 合并 AUC 0.678，闭爪前 0.483。W 在第二批自选门 0.537，按因果灵敏度选门 0.563。U 在第三批单项 AUC 0.622，平衡准确率 59.2%。将其第四轮位置替换为异簇均值，200 条有 54 条翻转，可判子集 31 条翻转，正确数从 56 降到 51。

U 组合的方向是训练好的 16 项记忆向两个原生预测量的权重差。人指定抬升同时未完全闭合这个物理先验。第三批用于提出规则，前两批已有标签，回查并非全新的独立盲评。前两批合计 AUC 0.823，95% 区间 0.762–0.879。按无标签二分的原阈值，正确 149/266，平衡准确率 67.0%，192 个持物只认出 81 个。按实测抬升差 10 毫米内配对，473 个异类对中组合排序正确率 66.0%。再要求开度差不超过 0.05，余 75 对中为 54.7%，95% 区间 32.3%–76.5%。没有充分证据将这种信号解释成独立于动作的可靠抓稳判断。

从先前未用的 218 条符合条件的实机轨迹中锁定 200 条，待检验训练时带二值内部记忆的预测器 Q 与 U。Q 属于另训的结构对照。训练、预测封存和独立看图完成前，无该批成绩。
""")
add('## 数据索引\n')
add('同目录下的逐回合数据按记录编号去重。各字段保留源码的键名。读表时以每个独立起点和干预组配对，不把对照次数当作独立任务数。错误条件或失败未剔除。\n')
outf=[]
for k,v in rows.items():
 for r in v:
  s=r['sim']
  outf.append(dict(队列=k,记录号=r['id'],场景=r.get('scene',r.get('key','')),任务编号=r.get('case',''),起点=r.get('index',r.get('seed',r.get('episode',''))),初态摘要=s['initsha'],
    处理=r.get('tag',r.get('mode',str(r.get('alternative','')))),命令回读=','.join(str(t.get('choice',''))for t in r.get('trace',[])),
    满足过=int(s['ever']),末尾稳定=int(s['stable']),顺序且稳定=int((info(r)['success']if k=='basket'else s['ordered'])),步数=s['steps'],写入时间=r.get('utc','')))
cs('逐回合',outf)
cs('交换目标重放',snap('order_checks'))
from shutil import copyfile
for f in ('c_check','circuit_real','u_scores','independent_scores','wrist_scores'):copyfile(R/(f+'.csv'),dest/(f+'.csv'))
for f in ('loop_summary','order_summary','comparator_summary','swap_summary','circuit_summary','real_grade','wrist_summary','wc_summary','u_summary','d2_summary','c_transfer','forecast_tri','u_forecast','basket_decode','basket_cluster'):copyfile(R/(f+'.json'),dest/(f+'.json'))
head=Path('final/log/methods_section.md').read_text(encoding='utf-8-sig').strip()
out[-1]+='\n原始表含控制分支和两个模型的结果。壶模型倒序、交换目标和关闭路径都是实验控制。交换目标在词义映射后、流翻译前换入另一个动作角色。客厅排列则直接置换中文词序。\n'
report='\n'.join(out)+'\n'+head+'\n'
(dest/'阶段进度.md').write_text(report,encoding='utf8')
save(dest/'进度.json',dict(timestamp=stamp,active=active,planned=n,names=titles,counts=vec,totals=tot,feedback=q))
import zipfile
with zipfile.ZipFile(folder/(stamp+'.zip'),'w',zipfile.ZIP_DEFLATED)as f:
 for p in dest.iterdir():f.write(p,p.name)
with zipfile.ZipFile(folder/(stamp+'.zip'))as f:assert f.testzip()is None
print(stamp,active,vec,flush=True)
for r in table:
 if r['条件']in ['自建附加进度 · 目标材质外观','自建附加进度 · 多因素合并','Plus 官方子集','干净']:print(list(r.values()))
print([v for v in out if v.startswith('| 汤罐') or v.startswith('| 12 ') or v.startswith('| 留出')])

