from recfinal import *
def main():
 data=[];meta=[]
 for s in S:
  for name in ['state','dual','competition','hierarchy']:
   net=getnet(name,s)
   d,r=study(s,name,net,tag='other')
   data+=r;meta.append(d)
   dump('summary/B3_arch_discovery.csv',meta)
   dump('summary/B3_arch_seed.csv',data)
   dump('summary/B3_arch.csv',agg(data,['name','mode','n','k'],list(data[0])[5:]))
if __name__=='__main__':main()

