from lx_grade import *
def main():
 ids,err,moved,goals,u=load_all();r=np.arange(len(ids))
 rows=[];book=[];detail=[]
 definitions=['前三步和后三步都发生接触','仅前三步发生接触','前三步接触且质心移动至少5格','前三步接触且转角至少3度','前三步接触且转角至少3度','接触且位移至少5格、转角不超过1度','接触且转角至少3度、位移不超过5格','前后两个三步窗口都有接触','仅前三步发生接触','仅后三步发生接触','两个窗口均无接触','前三步接触且质心位移至少15格','接触且位移大于0、不超过5格','两窗口都接触且前三步位移至少15格','后窗口接触步数更少','后窗口接触步数更多','推杆横向分量占比>0.8','推杆沿历史方向分量>0.85','推杆沿历史方向分量<−0.55','推杆向左分量>0.35','推杆向右分量>0.35','同一槽反复出现，动作变化小','受动作和屏蔽影响较大','随初态变化较大，非背景专属','交互父簇与干预强度提名']
 def pct(x):return f'{100*float(x):.1f}%'
 for s in [0,1]:
  f=np.load(o/f'exec{s}.npz');rd=read(o/'read.csv')[21*s:21*(s+1)]
  bridge=np.load(o/f'bridge{s}.npz');q=bridge['post'];a=bridge['anchors'];tree=np.load(o/f'tree{s}.npz')
  for i,name in enumerate(names):
   ids4=a[i];root=tree['root'][ids4]
   bl=dict(背景=['白底','格纹'][s],词条=name,词类='原查询'if i<7 else '新增交互'if i<16 else '新增方向'if i<21 else '环境描述',核验口径=definitions[i],提名子簇=' / '.join(str(j)for j in ids4),父节点=' / '.join('局部'+str(j-128)if j>=128 else '基础'+str(j)for j in root),四簇后验质量=pct(q[i,ids4].sum()))
   book.append(bl)
   if i>=21:
    bl.update(状态='仅描述，不作动作指令');continue
   g=goals[:,:,i];y={key:g[r,f[key][:,i]]*1. for key in f.files};x=y['action'];row=dict(s=s,name=name,n=len(ids))
   for key,t in [('command',x),('random',g.mean(1)),('delta',x-g.mean(1)),('zero',x-1.*g[:,0]),('wrong',x-y['wrong']),('slot',x-y['slot']),('mean',x-y['mean'])]:
    row.update(interval(ci(t),key))
   rows.append(row);rr=rd[i]
   good=all(row[h+'_lo']>0 for h in ['delta','wrong','slot','mean','zero'])
   readable=all(float(rr[h+'_score_lo'])>.5 and int(rr['n_'+h])>=20 for h in ['strict','mag'])and float(rr['better_score_lo'])>0
   state='读写均有信号' if good and readable else '读出有信号'if readable else '写入有信号' if good else '待验证'
   bl.update(状态=state,严格对比初态数=rr['n_strict'],严格判对=pct(rr['strict_score']),严格区间='至'.join(pct(rr['strict_score_'+t]) for t in ['lo','hi']),等幅判对=pct(rr['mag_score']),粗簇判对=pct(rr['strict_coarse']),图直接判对=pct(rr['strict_graph']),读出选动作=pct(rr['hit_score']),随机选动作=pct(g.mean()),写入选动作=pct(x.mean()),错词=pct(y['wrong'].mean()),错地址=pct(y['slot'].mean()),平均目标=pct(y['mean'].mean()),候选上限=pct(g.any(1).mean()))
   print(s,name,*[round(100*v,1)for v in [x.mean(),g.mean(),y['wrong'].mean(),y['slot'].mean(),y['mean'].mean()]],state)
   for j in r:detail.append(dict(s=s,seed=ids[j],name=name,choice=f['action'][j,i],success=int(x[j]),wrong_choice=f['wrong'][j,i],wrong_success=int(y['wrong'][j])))
 write(o/'execution.csv',rows);write(o/'lexicon.csv',book);write(o/'execution_detail.csv',detail)
if __name__=='__main__':main()

