from pathlib import Path
import json,base64,shutil,zipfile
import numpy as np
src=Path('runs')
out=Path('../../outputs/世界模型编程')
out.mkdir(exist_ok=True,parents=True)
live,audit,cmd=[json.loads((src/(t+'.json')).read_text())for t in ('live','audit','commands')]
modes={'write':'正确地址','off':'关闭写入','inverse':'反向指令','shift':'地址平移'}
E=sorted(set(r['episode']for r in live))
def rows(mode,ep=None):
 return [r for r in live if r['mode']==mode and (ep is None or ep==r['episode'])]
for ep in E:
 for key in modes:
  assert len(rows(key,ep))==6
  assert [r['requested']for r in rows(key,ep)]==[r['requested']for r in rows('write',ep)]
def bar(value,label):
 return f'<td><div class="scale"><i style="width:{value*100:.3f}%"></i><b>{label}</b></div></td>'
body="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LIBERO · 冻结状态机写入测试</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5ef;color:#172b34;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:960px;margin:auto;padding:42px 22px}header{border-top:4px solid #127565;padding-top:20px}h1{font-size:clamp(26px,4vw,38px);margin:.3em 0}h2{margin-top:1.6em;font-size:22px}small,p{color:#4c6064}small{letter-spacing:.06em}table{background:white;width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}
td,th{padding:9px;border-bottom:1px solid #e1e5df}th{font-size:14px}.scale{position:relative;min-width:76px;background:#f5f7f6}.scale i{position:absolute;inset:0;background:#c4d6da}tr:first-child .scale i{background:#8bddc1}.scale b{position:relative;padding:0 6px}details{margin:10px 0;background:white;border-radius:5px;overflow:auto;padding:10px}summary{cursor:pointer;font-weight:600}
.y{color:#076850;background:#e0f6ed}.n{color:#993d20;background:#fff1e8}em{display:block;font:12px/1.4 system-ui}img{width:100%}article{overflow:auto}footer{border-top:1px solid #a3b2b0;padding-top:15px;font-size:14px}a{color:#086951}
</style><main><header><small>01 &nbsp; / &nbsp; LIBERO &nbsp; · &nbsp; V-JEPA 2.1-B &nbsp; + &nbsp; NSM</small><h1>写入中间命题，机械臂往哪走？</h1>
<p>每步从六种平移中选择一个，执行四个仿真步后再次观察。编译器知道轴向指令，规划器仅比较写入后的目标预测与六种候选预测。动作接口由人指定。实验没有要求抓取、放碗或关抽屉。</p></header>
<h2>四种写入方式</h2><article><table><thead><tr><th>条件</th><th>离线选对方向</th><th>仿真选对方向</th><th>仿真沿指定方向移动 &gt; 5 mm</th></tr></thead><tbody>"""
for k,name in modes.items():
 rr=rows(k);n=len(rr)
 p=cmd['combo'][k];body+=f'<tr><td>{name}</td>'+bar(p,f'{p:.1%}')
 for metric in ['match','moved']:
  a=sum(r[metric]for r in rr);body+=bar(a/n,f'{a} / {n}')
 body+='</tr>'
body+='</tbody></table></article><p>离线为组合任务的 514 个历史窗口，每个窗口尝试六个方向。仿真按初始状态配对，同一序列内各步有关联。下面展开每次运行，绿色表示实际位移达标，橙色表示未达标。格中为选定动作和沿要求方向的有符号位移。</p>'
for e in E:
 tt=rows('write',e)
 body+=f'<details {"open" if e==0 else ""}><summary>初始状态 {e}　·　正常写入 {sum(r["moved"]for r in tt)}/6</summary><table><tr><th>要求</th>'+''.join(f'<th>{r["requested"]}</th>'for r in tt)+'</tr>'
 for key,name in modes.items():
  body+=f'<tr><td>{name}</td>'
  for r in rows(key,e):
   body+=f'<td class="{"y"if r["moved"]else "n"}">{r["picked"]}<em>{r["signed_mm"]:+.1f} mm</em></td>'
  body+='</tr>'
 body+='</table></details>'
body+='<h2>离线分方向表现</h2><table><thead><tr>'+''.join('<th>'+k+'</th>'for k in ['X+','X−','Y+','Y−','Z+','Z−'])+'</tr></thead><tbody><tr>'+''.join(bar(p,f'{p:.1%}')for p in cmd['combo']['per_axis'])+'</tr></tbody></table><h2>冻结状态机的预测误差</h2><article><table><tr><th>轨迹</th><th>沿用当前</th><th>正常预测</th><th>打乱动作</th><th>清空命题</th></tr>'
for k,name in [('bowl','放碗'),('close','关抽屉'),('combo','放碗后关抽屉')]:
 body+='<tr><td>'+name+'</td>'+''.join(f'<td>{audit[k][key]:.5f}</td>'for key in ['hold','normal','shuffle_action','erase_all'])+'</tr>'
body+='</table></article><p>视觉表征均方误差，按轨迹等权，越小越好。三组分别有 5、5、50 条测试轨迹。仅评估未来四步后的预测。</p><footer>训练使用 80 条单技能示范。主干冻结后，独立训练 90 万参数的方向编译器。六个动作方向有人工锚点，尚未验证自主词义对齐或完整任务成功率。</footer></main></html>'
(out/'写入测试.html').write_text(body,encoding='utf8')
for f in ['live.json','episodes.csv','commands.json','audit.json','split_check.json','train.json','graph.npz','assignments.npz','combo_commands.npz']:
 shutil.copy2(src/f,out/f)
print(out,len(live))
