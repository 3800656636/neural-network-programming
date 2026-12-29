"""Render the phase-one evidence book after every locked run is complete."""
from rollouts import *
import shutil,io,zipfile,os
OUT=Path('../../outputs/世界模型编程/第一阶段');OUT.mkdir(exist_ok=True,parents=True)
TAB=OUT/'逐项证据';TAB.mkdir(exist_ok=True)
def p(x):return f'{100*x:.1f}%'
def pts(x):return f'{100*x:+.1f}'
def interval(c,precision=1,scale=100):return f"[{scale*c['lo']:.{precision}f}, {scale*c['hi']:.{precision}f}]"
def pctint(c):return f"{p(c['mean'])}（{p(c['lo'])} 至 {p(c['hi'])}）"
def a(c):return f"{c['mean']:.6f}"
def count(c):return f"{c['stable']}/{c['n']}"
def camera():
 raw={t:readrows(t)for t in ('Cam_raw','Cam_write','Cam_wrong')}
 for t,rows in raw.items():
  assert [y['i']for y in rows]==list(range(50,100)),(t,len(rows))
  assert all(y['view']==3 for y in rows)
 rows=[reshaped(k,z)for k,v in raw.items()for z in v]
 savecsv(R/'camera_trials.csv',rows)
 out={'groups':{k:brief(v)for k,v in raw.items()},'write':pair('Cam_write__Cam_raw',raw['Cam_write'],raw['Cam_raw']),'wrong':pair('Cam_write__Cam_wrong',raw['Cam_write'],raw['Cam_wrong']),
    'center_equivalence_error':max(y['steps'][0]['test_center_error']for y in raw['Cam_write'])}
 dump(R/'camera_summary.json',out);return out
def cohort():
 pths=['lock_axes','lock_partitions','lock_prior','lock_cameras_real','lock_camera']
 check=[]
 for name in pths:
  for row in read(P/(name+'.json')):
   src=Path(row['Path'].replace('\\','/').split('/phase1/')[-1]);expected=row['Hash'].lower()
   assert fingerprint(src)==expected,src
   check.append(dict(plan=name,path=src.as_posix(),sha256=expected))
 savecsv(R/'locked_additional.csv',check)
 s=results(True);c=camera()
 views=read(R/'multiview.json')
 offline=read(R/'offline_summary.json')
 paths={k:read(R/f'mediation_{k}.json')for k in 'AB'}
 roles={k:read(M/f'align_{k}.json')for k in 'AB'}
 prior=read(R/'prior.json');angles=read(R/'vision_score.json')
 total=sum(a['n']for a in s['stages'].values())+40+150
 return dict(sim=s,cam=c,views=views,offline=offline,paths=paths,roles=roles,prior=prior,angles=angles,total=total,nlock=s['locks']+len(check))
def report(d):
 s=d['sim'];g=s['groups'];T=s['pairs'];F=s['feedback'];c=d['cam'];G=c['groups']
 weights=d['roles'];angles=d['angles'];V=d['views'];main=V['main']['stats']
 cut=T['M_A__M_cut'];f=T['F_best__F_order']
 table='';checks=''
 for k,n in [('M_A','A 完整写入'),('M_cut','A 只切断混合预测'),('M_B','B 重编译同一程序'),('M_Bcut','B 只切断混合预测'),('M_open','A 不做强度反馈'),('M_direct','A 直接传动作编号及强度'),('D_camera','相同动作与强度，直接用视觉特征定位'),('D_fixed','相同动作与强度，固定抓取点'),('M_off','A 将两端写入归零'),('M_wrong','A 将地址错移 53 个位置'),('M_scramble','A 在地址间打乱写入内容'),('M_Boff','B 将两端写入归零')]:
  t=g[k];l,h=t['ci']
  table+=f"| {n} | {count(t)} | {p(t['rate'])} | {p(l)} 至 {p(h)} | {t['ordered']} |\n"
 for k,n in [('M_A__M_cut','A 完整与切断'),('M_B__M_Bcut','B 完整与切断'),('M_B__M_A','B 与 A'),('M_A__M_open','A 有无内部反馈'),('M_A__M_direct','A 写入与直接传参'),('M_A__D_camera','A 写入与视觉定位'),('M_A__D_fixed','A 写入与固定点'),('F_best__F_order','外部反馈与只修正顺序')]:
  t=T[k];checks+=f"| {n} | {t['n']} | {t['improved']} | {t['worse']} | {pts(t['mean'])} | {interval(t)} | {t['p']:.3g} |\n"
 primary=f"""# 冻结世界模型能否执行新程序？

神经网络可编程性研究 · 第一阶段 · 仿真与公开实机轨迹离线验证

[交互回放和实机读数](实验回放.html) · [逐次仿真记录](逐项证据/sim_trials.csv) · [模型内部功能图谱](../功能发现/命题功能图谱.html) · [复现指南](复现指南.md)

## 最重要的结论

**可以通过中间命题传递条件受限的程序。** 在同一厨房、同一套底层动作下，两个冻结的状态机接受同一条组合指令，分别稳定完成 {count(g['M_A'])} 和 {count(g['M_B'])}。把第一台的混合信号切断，只保留两个动作身份，降到 {count(g['M_cut'])}。直接把正确动作编号和混合量交给控制器可达 {count(g['M_direct'])}。有证据表明这条内部通路有效，尚无证据证明必须走这条通路。

**最值得展示的是反馈选程序。** 只给每次尝试结束后的一个成败信号。程序锁定后，在 30 个新起点上，错误顺序为 {count(g['F_fixed'])}，只修正顺序为 {count(g['F_order'])}，反馈选出的组合为 {count(g['F_best'])}。这是在给定候选中纠错，程序语法、动作词和候选区间由研究者提供。

**公开实机录像给出的证据更窄。** 遮住所有真实动作记录，等下一帧实际到达后，模型能通过比较局部写入的预测来反推刚才的运动。第一外部视角的方向判别准确率按轨迹等权为 {p(main['coef']['mean'])}，错位写入为 {p(main['wrong']['mean'])}。将上抬先验用于未来预测，平均效应很小。没有在实体设备上执行任何程序，没有实机任务成功率。

## 1　从图像到命题，再到程序

- 冻结的 V-JEPA 2.1-B/16 把连续两帧编码为视觉特征。每段视频取三组历史观测，128×128 或 180×320 的原图统一缩放到 384×384，池化和训练集拟合的 PCA 得到 144 个位置，每位置 128 维。视频编码器约 8683 万参数。
- 预测器 A 有 596 万参数和 16 个竞争槽，B 有 341 万参数和 8 个竞争槽。历史图像和动作形成记忆，当前动作与记忆交互，生成器每轮提出 144 个 256 维向量。比较器在旧记忆与新命题之间门控，预测误差参与训练。五轮共 720 个命题位置。动作另有直达预测器的路径，每个预测窗口会重新建记忆。
- A 在此前 1,100 步基础上续训 2,200 步，B 从头训练 3,500 步。LIBERO 两类单技能各用 40 条训练、5 条验证、5 条测试。无文本的预测损失使用机器人动作和后续视觉观测，示范由人采集。这里没有检验视觉编码器原始预训练材料的全部来源。
- 只对原生命题分簇，先按计算轮次去均值，再做球面聚类。2,261 个训练窗口，1,627,920 个命题，层级为 5 → 20 → 60 → 180。簇编号没有预先指定语义。此前对 265 个簇做过删除和命题交换，详细记录见[功能发现](../功能发现/实验说明.md)。其中带真值提名的“碗在屉内”等指标只作既有诊断，未输入本轮命名图和编译器。
- 为了识别动作，固定历史，将候选动作与空动作激发的五轮命题逐位置相减，保留每轮响应均值。用滞后相关方向和聚类得到匿名动作族。二值模式通过寻找经常保持、偶尔切换的投影产生。轨迹的四段时序组成 8 节点图。对 7 个词的人工事件模板计算图差平方和，做一一匹配。命题发现与动作族划分是两层操作，图上没有相机像素坐标。
- 编译器从训练示范中的匿名动作原型提取三个短时动作查询。每台网络分别训练寻址器和条件流匹配 Transformer，利用内部预测反馈改进写入。精修使用 960 个单技能历史探测样本，寻址器 500 步，编译器 2,200 步。词到候选的映射由前一步的图给出。**训练过外围组件**，新程序执行时不更新这些组件或原模型。原模型内部没有收到中文句子。
- 执行一条指令时，每次预测只改第 5 轮的 32 个位置，比较器仍然生效。执行器拿到两端预测、混合预测及空动作预测，用随机排列的候选库恢复动作编号与比例。它知道接口格式和端点顺序。相机在动作边界重新观测，底层控制器在每步读取末端位姿和夹具开度，跟踪示范路径。数百步的执行使用外部控制器，世界模型评估的是短时预测。

## 2　它对齐了什么

两个动作族的轮廓系数在候选簇数 2、3、4、5 中均以 2 为最高。A 的编号 0、1 对应移放、推合，B 的编号正好相反。实验没有将示范名称提供给图匹配器。小词表提供了明确的时间先验，例如移放通常伴随中后段的夹具切换。动作记录本身参与产生响应。

| 检验 | A | B |
|---|---:|---:|
| 匿名动作族轮廓系数 | {weights['A']['silhouette'][0]:.3f} | {weights['B']['silhouette'][0]:.3f} |
| 同一批留出单技能的名称核对 | 10/10 | 10/10 |
| 读出与夹具指令的一致性，平衡准确率 | 97.4% | 92.1% |
| 读出与接触碗的一致性，平衡准确率 | 95.4% | 86.9% |
| 调换四段先后顺序后仍恢复两词 | 9/24 | 7/24 |

夹具指令有没有切换这条简单规则在同一批样本也能达到 10/10。把事件顺序反过来，两台都将移放匹配为“松开后撤”。这支持了有限词表中的动作角色匹配。其他不切换夹具的动作可能与推合共享同一张图，当前结果无法唯一确定物体名称或开放词义。

## 3　命题间的定向影响

同一输入下，额外运行一次平移方向反转的候选动作，只把其中一轮的供体命题写回原计算。利用训练集 240 个窗口，在 4 个相邻轮次和 5 个源簇中，先按最终预测改变量选择源，再按下一轮响应能量选择目标。固定所选路径后，在 50 条组合轨迹的 300 个窗口上，恢复对应的下游命题，观察输出变化被撤销多少。错位对照将同数目的恢复位置作五种循环平移。

| 模型与路径 | 下游响应能量进入该簇 | 恢复该簇撤销的预测变化 | 错位恢复 | 两者差值的 95% 区间，百分点 |
|---|---:|---:|---:|---:|
"""
 for k in 'AB':
  path=read(M/f'path_{k}.json');med=d['paths'][k];r=path['round']+1
  primary+=f"| {k} 第 {r} 轮簇 {path['source']+1} → 第 {r+1} 轮簇 {path['target']+1} | {p(med['target_energy']['mean'])} | {p(med['fraction_removed']['mean'])} | {p(med['shuffled_removed']['mean'])} | {interval(med['difference'])} |\n"
 return primary+simtext(d,table,checks)+realtext(d)+limits(d)
def simtext(d,table,checks):
 s=d['sim'];g=s['groups'];T=s['pairs'];F=s['feedback'];c=d['cam'];G=c['groups'];M1=g['M_A'];M2=g['M_B']
 return f"""
撤销量按最终预测相对原计算的均方距离计算，先在每条轨迹内汇总再取平均。中间轮次有残差记忆路径，目标簇收到大部分局部变化也不意味着它控制了同等比例的最终输出。这是网络内部的一条可干预路径，不能外推为物理世界的因果规律。

## 4　新程序怎样产生动作

两类示范来自同一厨房。训练时一类把碗放进打开的抽屉，另一类推合空抽屉。测试要求先把碗放进底层抽屉，再关好抽屉。控制器用末端位姿和夹具切换点对齐路径，对夹具会切换的一组保留 35 条可配准示范。开发阶段在单技能验证场景手动增加了 4 厘米的推进行程，两个模型共享这项控制设置。

**第一版** 执行 `移放；推合`。在官方初态文件的第 0–49 行上，两台分别完成 {count(g['A_main'])}、{count(g['B_main'])}。碗进入抽屉并不保证能关严。检查放置过程后，在单技能环境试了释放位置，研究者提出用推合动作末段位移来修正移放末段，并手动选了 0.21。

**第二版** 执行 `移放[+0.21×推合]；推合`。将两个词生成的写入增量按比例混合，再让冻结的状态机做预测。把混合预测在两个端点之间的投影作为实际强度，最多二分修正八次。A 的平均绝对强度误差从 {M1['mae_before']:.4f} 降到 {M1['mae_after']:.4f}，B 从 {M2['mae_before']:.4f} 降到 {M2['mae_after']:.4f}。解码后，控制器将推合模板末段的位移乘以恢复出的强度，逐渐加到释放前的四个路点上。以 A 的起点 50 为例，三个方向的位移约为 −4.6、+32.5、−7.4 毫米。这个运动合成方式由人设计。0.21 是内部预测投影的目标比例，并非成功概率。

**怎么做公平比较。** 第二版使用同一初态文件中第 50–99 行。上一次试过的组合示范用于离线分析，第一版结果也已看过。没有把复合示范放进训练目标或让编译器训练此程序。这里是新程序、留出起点和同一起点消融，无法主张从未看过组合任务。前后两版使用不同起点，不能直接作配对差值。第二版切断混合信号的条件将混合预测换为第一端点，其他动作和解码器保留。

| 仿真条件 | 稳定完成 | 完成率 | Wilson 95% 区间 | 先入后关并稳定的次数 |
|---|---:|---:|---:|---:|
{table}
每次开始及动作切换时用 10 个空动作重新观察。最后五步均满足碗在底屉内、底屉关闭才算稳定完成。顺序栏额外要求第一次入屉早于第一次闭合。动作库在两台模型之间按匿名分组分别构建，模板数值相同。视觉编码器、投影和硬件接口也共享。可迁移的是程序文本，B 要使用自己的命题空间、地址、编译器和视觉引导。这里没有把 A 的向量直接复制给 B。场景判断在两步程序全部执行完之后才返回。

### 对照和反例

| 配对比较，第一项减第二项 | 起点数 | 多成功 | 多失败 | 净差，百分点 | 95% 区间 | 双侧精确检验 p |
|---|---:|---:|---:|---:|---:|---:|
{checks}
- A 完整对切断混合多成功 37 次，多失败 2 次。起点 58 和 59 都是反例，交互回放保留了两次。A 直接传正确数值在起点 58 也能成功，但通过预测恢复出的近似值没有成功。两种方式有微小数值差异，尚未确认唯一的失败原因。
- 全部写入归零时会经常选到空动作。这项对照验证接口依赖，更有信息量的对照是保留动作身份只切断混合，以及直接传参。B 切断混合、A 直接传参、A 关闭强度反馈先跑了 10 个等间距起点，随后补齐另外 40 个。视觉定位与固定抓取点是事后补做的对照。
- A、B 完整测试所有初始图像校验值逐一相同。数值和置信区间仅覆盖这些起点。LIBERO 此处采用自定义闭环程序、执行时长和稳定判据，不是官方榜单成绩。

## 5　只凭任务成败能否纠错

用 MuJoCo 重新采样 4 个校准起点，两个动作顺序和五档强度各尝试一次，共 40 次。每个候选各有一个初始 Beta(1,1) 分布，每次只更新被试候选的成败计数。全程不给选择算法物体坐标、传感器轨迹或失败阶段。以更新后的平均成功概率排序，同分按预定顺序取先出现者。候选库和反馈接口本身由人给定。

| 动作顺序 | 0.00 | 0.10 | 0.20 | 0.30 | 0.40 |
|---|---:|---:|---:|---:|---:|
| 先推合 | {' | '.join(str(int(y))+'/4'for y in F['successes'][:5])} |
| 先移放 | {' | '.join(str(int(y))+'/4'for y in F['successes'][5:])} |

程序固定为 `{F['program']}`。在另外 30 个未参与选择的随机起点上，与只修正顺序相比多成功 {T['F_best__F_order']['improved']} 次，没有新失败。30/30 的 Wilson 95% 区间下界是 {p(g['F_best']['ci'][0])}。这些随机起点与官方初态的难度分布不同，不能把这 30 次和第二版的 50 次合并。三档并列第一，没有证据表明 0.20 是唯一最优值。反馈修正的是候选程序选择，不能据此声称模型用成败学会了任意一个中文词。

## 6　换环境能否复用

以额外 24 个不配对的重置画面估计每种环境的平均命题漂移。红色与蓝色实验改变仿真中桌面的材质参数，识别最接近的环境均值后，在抓取位置引导器读出前中心化。表内均为第二版程序。

| 改动 | 模型 | 不补偿 | 补偿后 | 多成功 / 多失败 |
|---|---|---:|---:|---:|
| 红色桌面 | A | {count(g['M_red_raw'])} | {count(g['M_red_fixed'])} | {T['M_red_fixed__M_red_raw']['improved']} / {T['M_red_fixed__M_red_raw']['worse']} |
| 蓝色桌面 | A | {count(g['M_blue_raw'])} | {count(g['M_blue_fixed'])} | {T['M_blue_fixed__M_blue_raw']['improved']} / {T['M_blue_fixed__M_blue_raw']['worse']} |
| 红色桌面 | B | {count(g['M_Bred_raw'])} | {count(g['M_Bred_fixed'])} | {T['M_Bred_fixed__M_Bred_raw']['improved']} / {T['M_Bred_fixed__M_Bred_raw']['worse']} |
| 相机横移 8.5 厘米 | A | {count(G['Cam_raw'])} | {count(G['Cam_write'])} | {c['write']['improved']} / {c['write']['worse']} |

红色桌面 A 的四个差异全部有利，双侧精确检验 p = 0.125。另两组小样本都有退步。第一版的三个对照也保留在原始记录里。横移相机时，将校准分布的偏移编译成 32 处原生命题修改，故意写错位置得到 {count(G['Cam_wrong'])}。对线性引导器，这一写入与从输出中减去同一均值偏移在数值上等价，最大差为 {c['center_equivalence_error']:.2g}。环境补偿仍需要目标环境的少量无标注观测，未实现任意场景都稳定提升。
"""
def realtext(d):
 V=d['views'];M0=V['main'];main=M0['stats'];angles=d['angles']
 real=d['offline'];pr=d['prior'];stats=pr['statistics']['all'];C=real['edits']['C']
 axis=read(R/'axes_audit.json');ab=read(R/'axis_stress.json')
 lens='';polar='';edits='';weak=''
 for k,n in [('main','外部 1'),('side','外部 2'),('wrist','腕部')]:
  v=V[k];t=v['stats']
  lens+=f"| {n} | {a(t['hold'])} | {a(t['normal'])} | {a(t['erase'])} | {t['auc']['mean']:.3f} | {p(t['coef']['mean'])} | {p(t['wrong']['mean'])} |\n"
  e=v['conditional_sign']
  weak+=f"| {n} | {a(t['neutral'])} | {a(t['prior'])} | {a(t['carry'])} | {a(t['both'])} | {p(e['carry_sign'])} → {p(e['both_sign'])} |\n"
  polar+='| '+n+' | '+' | '.join([f"{p(j['accuracy'])} / {j['auc']:.3f}"for j in v['axes']])+' |\n'
 for k in 'ABC':
  h=real['edits'][k];b=h['means'];u=h['gain']['sense_edit']
  edits+=f"| {k} | {h['episodes']} | {b['intact']:.6f} | {b['off']:.6f} | {b['sense_edit']:.6f} | {b['wrong']:.6f} | {b['direct_gate']:.6f} | {b['online']:.6f} | {u['improved']} / {u['worse']} |\n"
 return f"""
## 7　公开实机轨迹上的检验

使用 [LeRobot 的 DROID 100 条示范子集](https://huggingface.co/datasets/lerobot/droid_100/tree/87301a2d2e99340e2010c9ef0f1d8e780b08aaf9)。数据文件含 32,212 帧和三路同步相机。模型 C 与 B 同结构，从头训练状态机 3,200 步，沿用冻结视觉编码器和 LIBERO 训练集的投影。仅第一外部相机中第 0–69 条用于训练，70–79 用于验证，其中 79 太短，无法形成四帧组窗口。80–99 的 20 条为评估集。在第一轮跨视角测试中，另两台相机仅处理这 20 条，无微调、无额外校准。第 8 节另行讨论腕部视角适配。切分由本研究制定。检验共享 20 条运动，不能当成 60 条独立轨迹。后续分析复用了这批评估轨迹，属于探索性验证。

### 7.1　状态机是否真正使用了命题

在每个动作条件预测窗口，提供三次观测和两段历史动作，以及待评估的四步候选动作。相隔 4/15 秒，预测下一段视觉特征。误差是 V-JEPA 投影空间均方误差，越低越好。每视角 2,105 个窗口，先求每条轨迹的均值再等权汇总。将原生命题置零会同时改变门控与后续计算，属于较强的消融。

| 视角 | 沿用当前画面特征 | 正常预测 | 清零命题 | 夹具模式 AUC | 仅视频辨方向 | 错位辨方向 |
|---|---:|---:|---:|---:|---:|---:|
{lens}
第一视角将当前动作在批内错配，误差为 {real['real']['mse']['shift']:.6f}。只反转平移为 {real['real']['mse']['reverse']:.6f}。两个对照都保留了预测结构。清零后的误差更大，不能由此反推每个簇都具有独立的物理语义。

### 7.2　能读出哪些内容

**夹具工作模式。** 用原生命题对上一段已执行动作与无动作的响应之差，寻找持久且偶尔切换的二元模式，不使用任务名。评分时才用记录的第 7 个状态量是否大于 0.5 作为代理。20 条中有 17 条包含两种状态，AUC 对这 17 条等权。第一视角 {main['auc']['mean']:.3f}，逐轨迹重采样区间为 {interval(main['auc'],3,1)}。直接看上一状态的 AUC 为 {real['real']['auc']['previous']['by_episode']['mean']:.3f}，直接看前一段控制量均值为 {real['real']['auc']['average_cmd']['by_episode']['mean']:.3f}。这个二元模式不能证明夹住了物体。DROID 的切换频率比仿真更高，模式搜索在查看物理评分之前将切换次数条件放宽为不超过窗口总数的五分之一。

**刚刚发生的运动。** 真实动作全部遮住，包括历史动作。依次探测三个已知的平移输入端口，使用正负固定脉冲得到成对命题差分。在 32 个原生位置单独写入每个方向，等下一帧到达后比较预测与观测，解三维正则最小二乘问题，判断刚才的位移符号。方向表征由模型产生，已知的三个硬件端口提供了物理结构先验。

评分只取状态表前 3 个坐标中变化绝对值超过 0.01 个记录单位的项，共 2,346 个轴向事件，轴 1、2、3 分别为 739、692、915 个。该版本元数据对这三轴命名较粗，实测预设正方向与相应状态增量的相关系数分别为 0.871、0.866、0.825。这里的“上抬”操作性地指第 3 轴正向。表内按各轴事件计数，左侧是准确率，右侧是 AUC。

| 视角 | 第一轴 | 第二轴 | 第三轴 |
|---|---:|---:|---:|
{polar}
第一外部视角的逐轨迹方向优势为 {pts(main['coef_wrong']['mean'])} 个百分点，95% 区间为 {interval(main['coef_wrong'])}。直接用同一模型的完整动作脉冲得到 {p(main['pulse']['mean'])}。合成两个轴的命题方向后，在两个坐标都超过阈值的窗口，从四个符号组合中选最接近实际观测的一个。共有 {angles['allpairs']['count']} 个轴对事件，准确率 {p(angles['allpairs']['accuracy'])}，分轴对和类别等权为 {p(angles['allpairs']['balanced'])}，四选一均匀猜测为 25%。这一步已经看到实际后继画面，测的是逆向辨认能力。

### 7.3　把三个平移端口打乱，能否还原它们的名字

保留正负相反的关系，打乱三轴顺序且翻转其中一轴。每个候选方向在二元工作模式两次切换前后各有一个响应值，形成四条有向关系。只用“接近时下移、夹具切换后提起、放下前下移、释放后撤起”的手工词义先验，恢复了第三轴正负。它没有为所有水平运动提供唯一可辨别的名称。

另一项检验引入独立的机器人状态记录。用第 0–34 条的状态变化构造有坐标名称的关系图，用第 35–69 条的内部响应构造匿名图。世界模型 C 的预测训练和夹具方向校准用过前 70 条的无文本记录，因此这里的无配对仅指两张关系图所用的记录不重叠。原始动作只经模型产生响应，匹配器不读取真实坐标。两边各自按轴归一化，枚举 48 种符号与轴置换，使关系矩阵归一化距离最小。六个有向词全部匹配，1,000 次分侧重采样中完整匹配保持 {p(axis['bootstrap'][1])}。六个词其实只有三个成对约束的轴，不能当成独立的六次命名。

- 在前 70 条上，2,000 次随机对半分组，命题图完整恢复率 {p(ab['partitions']['exact'])}，直接用平移动作数值建图为 {p(ab['partitions']['raw_exact'])}，两者共享由模型读出的二元模式锚点。仅靠时序模板辨认抬起的恢复率为 {p(ab['partitions']['lift'])}。分组之间大量重叠，这些百分比衡量分组敏感性。
- 另用前 70 条建参考图，最后 20 条建匿名图，命题图恢复 {ab['reserved']['terms']}/6，原动作对照恢复 {ab['raw']['terms']}/6。以视频逆向辨认出的运动代替动作诱发的运动响应，保留同一个动作条件夹具锚点，也恢复 {ab['video']['terms']}/6。
- 将每段运动相对夹具锚点在轨迹内循环错位 500 次，仍有 {p(ab['shift']['exact'])} 完整匹配。全局运动分布也有信息。不能简单把随机基线写成 1/48。已知三组相反端口、手工时间结构和无配对状态记录共同限制了搜索空间。

### 7.4　把先验教回去有没有用

在不破坏任何实际记录的条件下，给冻结的 C 一条简短规则。夹具模式刚切换时，在后续四个预测窗口增加半个单位的抬升趋势。只使用已完成动作产生的历史模式，剂量取固定值，不看真值状态或下一段实际动作。另一条规则延续上一段由视频读出的运动趋势，强度用验证集选择。两条可在同一批地址上相加。各视角有 2,085 个可以追溯上一段的窗口。

| 视角 | 中性预测 | 加上抬先验 | 延续惯性 | 惯性加上抬 | 请求向量的第三轴符号命中率，惯性 → 组合 |
|---|---:|---:|---:|---:|---:|
{weak}
首视角上抬先验触发 {pr['windows']} 个窗口。对比中性预测，平均误差只降 {stats['changes']['prior']['mean']:.7f}，约 {100*stats['changes']['prior']['mean']/stats['means']['neutral']:.3f}%，有 14 条轨迹改善，6 条退步。与延续惯性相比，组合额外收益的区间为 {interval(stats['changes']['both'],7,1)}。第一视角的第三轴符号命中率反而下降，这是对写入请求本身的物理方向检查。当前证据支持“能写入、能改变预测”，尚不支持“上抬先验显著增强了真实任务能力”。

### 7.5　单独的合成传输错误检验

为测试条件程序是否可以跨模型使用，另设一项人工故障。按评分侧的夹具状态让当前候选平移控制乘以 −0.5，既往动作保持真实。写入端只能看到受损动作和历史命题。程序在检测到切换模式时组合“反向”和“加倍”，增益只用两种单独故障校准。在线选择器在不写入、反向、加倍、联合及减半之间，按本轨迹**过去已到达观测**的累计预测误差选择，每条重新开始。这里得到的是对日志的离线回放，行为数据没有因算法而改变。

| 模型 | 轨迹数 | 完整动作 | 故障未修正 | 命题联合写入 | 错位写入 | 直接修复输入 | 在线选择 | 写入改善 / 退步 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{edits}
A、B 使用同一批 50 条组合仿真示范，C 使用第一外部相机。C 的固定写入平均收益区间为 {interval(C['gain']['sense_edit'],7,1)}，包含零。在线选择平均收益为 {C['gain']['online']['mean']:.7f}，区间为 {interval(C['gain']['online'],7,1)}。真实机器人没有发生这项人工故障。
"""
def limits(d):
 w=read(R/'wrist_result.json')['summary'];transfer=read(R/'transfer.json')
 data=read(R/'student.json')if (R/'student.json').exists() else None
 stud=data['summary']if data else None
 student_note=''
 if stud:
  student_note=f"""
### 撤走教师后能否独立读出

从随机参数开始训练另一个 200,992 参数的写入器。它只看到 4,461 个真实历史画面窗口及教师从这些历史生成的方向响应。没有复制教师层，未读取动作值、末端位置或后继帧作为拟合目标。优化冻结模型写入后生成的预测差与教师响应之间的余弦相似度，辅以位置响应强度匹配。用开发集每隔四个窗口抽取的 165 个历史样本选模。评估另开进程，只载入学生和冻结的 C。

| 腕部相机，仅视觉 | 正常地址 | 同内容错位 | 沿用原模型方向 |
|---|---:|---:|---:|
| 单轴方向，按轨迹等权 | {p(stud['student']['mean'])} | {p(stud['wrong']['mean'])} | {p(stud['prior']['mean'])} |
| 双轴正负组合，按轨迹等权 | {p(stud['two_student']['mean'])} | {p(stud['two_wrong']['mean'])} | {p(stud['two_prior']['mean'])} |
| 双轴正负组合，按轴对事件计数 | {p(data['pairs']['student'])} | {p(data['pairs']['wrong'])} | {p(data['pairs']['prior'])} |

在隔离目录中，运行时只提供两个固定权重和 20 个视觉特征文件。禁用其他动作、状态和模型文件后，2,105 个窗口的预测文件与完整环境逐字节一致。[独立演示](独立演示/说明.md)可在 CPU 上复查其中的 16 个窗口。

学生与原程序单轴差为 {pts(stud['vs_original']['mean'])} 个百分点，区间为 {interval(stud['vs_original'])}。双轴新组合只在评估时把两条方向写入向量加权相加，共 {data['n_joint']} 个轴对事件。教师本身用历史机器人动作训练过，学生继承了这部分先验。独立运行指保留写入器和世界模型，去掉教师。它不等同于把新知识永久写进世界模型权重。
"""
 return f"""
## 8　腕部相机失败后，能否重新教会它

未经适配，腕部视角方向准确率为 {p(w['unchanged']['mean'])}，比错位对照只高约 0.6 个百分点。随后从同一数据集取腕部相机的第 0–59 条做校准，第 60–69 条开发，第 80–99 条复核。后续补救方案是在看到原始失败后设计的，测试用的是相同 20 条轨迹，不能视作独立的新测试集。

| 方法 | 按轨迹等权方向准确率 | 95% 区间 | 测试时需要什么 |
|---|---:|---:|---|
| 直接复用外部相机程序 | {p(w['unchanged']['mean'])} | {interval(w['unchanged'])} | 同一组固定脉冲 |
| 用腕部动作记录学习 32 处写入 | {p(w['write']['mean'])} | {interval(w['write'])} | 20 万参数的写入器、世界模型 |
| 上一行写错位置 | {p(w['wrong']['mean'])} | {interval(w['wrong'])} | 写入器、世界模型 |
| 视觉特征直接读出 | {p(w['visual']['mean'])} | {interval(w['visual'])} | 约 15 万参数的视觉读出器 |
| 将视觉读出器的响应逐次编译到命题 | {p(transfer['transfer']['mean'])} | {interval(transfer['transfer'])} | 视觉教师、编译过程、世界模型 |
| 逐次编译后写错位置 | {p(transfer['wrong']['mean'])} | {interval(transfer['wrong'])} | 同上 |

区间列单位为百分比。两台小型外围网络在校准时使用同步记录的动作作为监督，测试时只看录像。第一种学习式写入从相机特征和中间命题生成方向，训练时通过固定模型的局部导数学习。评估时真实运行正反两次写入，比较哪个预测与下一次观察更接近。相对原始程序，{w['write_minus_unchanged']['improved']}/20 条改善，平均增加 {pts(w['write_minus_unchanged']['mean'])} 个百分点，区间 {interval(w['write_minus_unchanged'])}。

逐次编译将视觉教师的三种方向响应作为目标。只用过去画面，在 32 个位置上优化 10 步临时写入向量，以匹配目标响应。编译不访问后继画面，评分时再揭开实测变化。正确地址相对错位地址提高 {pts(transfer['vs_wrong']['mean'])} 个百分点，{transfer['vs_wrong']['improved']}/20 条轨迹改善。编译时计算了向量梯度，因此不应称作全程零梯度。这个视觉教师是从动作记录训练出来的非语言网络。
{student_note}
## 9　第一阶段能主张什么

| 原定环节 | 支持到的范围 | 还缺什么 |
|---|---|---|
| 形成原生命题 | 无文本预测训练，五轮命题，竞争记忆 | 对所有模型架构的普遍性 |
| 自动发现内部功能 | 全量命题聚类、匿名动作族、二态模式 | 自动发现任意物体、材质或完整物理规律 |
| 因果和计算关系 | 定向写入、相邻轮次传播、局部恢复 | 完整可识别的因果图 |
| 与人类语义对应 | 有结构先验的小词表，独立状态库辅助方向配对 | 无任何结构锚点的开放词汇命名 |
| 基础指令和剂量 | 移放、推合、方向、比例、切换条件与地址 | 可无限扩充的通用指令集 |
| 组合与执行 | 同一程序在 A、B 重编译，方向的双轴叠加 | 任意句子、全新底层技能、跨机械臂部署 |
| 反馈修正 | 预测强度反馈、单比特任务反馈、录像误差回放 | 长期自我纠错和持续学习 |

### 论文主张

在带有可写中间命题的动作条件世界模型上，**冻结网络后，有限的组合规则能被编译成内部干预，并通过模型预测影响执行**。最直接的证据是同起点消融、定向恢复、跨模型重编译和新起点的反馈纠错。独立状态图能辅助寻找部分语义锚点。腕部视角给出了跨环境失效与修复的边界。从随机权重训练的学生写入器在去掉视觉教师后，腕部单轴方向读出由 48.9% 升到 68.3%，双轴组合读出由 21.9% 升到 47.0%。

该系统仍需要学习过的外围网络、硬件接口、候选动作和运动模板。仿真的终局由机器人与环境交互产生。实机录像只能评价回读、预测和离线程序选择，不能回答换一套操作后真实机器人会做什么。没有参数规模对照，无法推出这项技术能够替代扩大模型。

### 统计和来源

共计 {d['total']:,} 次正式仿真执行，含重复条件、校准和消融，不代表同等数量的独立场景。配对组核对起点及首帧，跨颜色时保留初态编号。稳定率报告 Wilson 区间。差值按起点或整条轨迹重采样 20,000 次，取 2.5% 与 97.5% 分位。配对二值结果另列不一致对的双侧精确二项检验。没有作多重检验校正，区间不覆盖多次试验、选模、同场景重复或其他随机种子的不确定性。多个脚本及权重在相应评测前保存了本地校验值，这些记录不构成外部预注册。

- [LIBERO 代码及任务版本](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) 与[官方评测实现](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/lifelong/metric.py)用于环境和任务判定的参考。
- 视觉编码器基于 [Meta V-JEPA 仓库的固定版本](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812)。自监督预测器、编译器、实验程序和本文数字来自本地实验。
- [DROID 公开轨迹与相机文件](https://huggingface.co/datasets/lerobot/droid_100/tree/87301a2d2e99340e2010c9ef0f1d8e780b08aaf9)用于实机离线检验。按帧时间戳对齐并核对文件校验值，读取记录中的状态和动作，不使用自然语言指令训练世界模型。
"""
def dashboard(d):
 from snapshots import snapshot
 sim=d['sim'];G=sim['groups']|d['cam']['groups']
 movies={}
 logs={t:{r['i']:r for r in readrows(t)}for t in ('M_cut','M_A','M_B')}
 for i in (50,51,52,53,54,55,58,59):
  movies[i]=[]
  for tag in ['M_cut','M_A','M_B']:
   q=snapshot(tag,i,False)
   q['strength']=logs[tag][i]['steps'][0]['ratio']
   movies[i].append(q)
  assert len({clip['hash']for clip in movies[i]})==1
 note='重新学习外围写入后，方向准确率达到 65.0%。直接用视觉特征读出的对照为 75.1%。逐次把教师输出编译到命题后达到 69.5%，同内容写错位置为 52.4%。'
 if (R/'student.json').exists():
  stud=read(R/'student.json')['summary']
  note+='另行蒸馏后，不加载教师的学生写入器为 '+p(stud['student']['mean'])+'。所有测试仅使用过去画面生成写入，看到下一帧后才比较正反预测。'
 data=dict(groups=G,clips=movies,feedback=sim['feedback'],views=d['views'],signals=read(R/'signals.json'),note=note)
 html=(L/'dashboard.template').read_text(encoding='utf-8-sig').replace('__PAYLOAD__',json.dumps(data,ensure_ascii=False,separators=(',',':'),default=lambda q:q.tolist()if isinstance(q,np.ndarray)else q.item(),allow_nan=False))
 (OUT/'实验回放.html').write_text(html,encoding='utf8')
def export():
 d=cohort()
 (OUT/'研究报告.md').write_text(report(d),encoding='utf8')
 dashboard(d)
 for f in list(R.glob('*.csv'))+list(R.glob('*.json')):
  if f.name.startswith(('dev_','B_train','C_train','flow','refine','select','settle'))or f.name=='scorer_only.csv':continue
  shutil.copyfile(f,TAB/f.name)
 print(OUT.resolve(),d['total'],d['nlock'])
if __name__=='__main__':export()
