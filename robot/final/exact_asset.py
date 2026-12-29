"""Fallback for flaky range gateways. Verify each member against the pinned archive CRC."""
from asset_subset import *
def one(x):
 n,o,c,s,crc=x
 f=sub/n
 if f.exists() and zlib.crc32(f.read_bytes())==crc:return True
 for k in range(10):
  host='huggingface.co'
  revision=[info['sha'],'main'][k%2];a=o-k;b=o+c+1024
  url=f'https://{host}/datasets/Sylvest/LIBERO-plus/resolve/{revision}/assets.zip'
  try:
   with rq.get(url,stream=True,timeout=(8,25),headers={'Range':f'bytes={a}-{b}'})as r:
    assert r.status_code==206 and r.headers.get('content-range')==f'bytes {a}-{b}/{size}',r.status_code
    d=r.content[k:]
   l,w=struct.unpack('<2H',d[26:30]);assert d[:4]==b'PK\x03\x04'and d[30:30+l].decode().endswith('/assets/'+n)
   v=d[30+l+w:30+l+w+c];v=zlib.decompress(v,-15)if d[8]==8 else v
   assert len(v)==s and zlib.crc32(v)==crc
   f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(v);print(n,'verified',flush=True);return True
  except Exception as e:print(n,k,str(e)[:100],flush=True);time.sleep(2)
 raise IOError(n)
if __name__=='__main__':
 wanted=set(sys.argv[1:] or ['scenes/textures/yellow_linen_wall_texture.png','scenes/textures/gray_ceramic_tile.png'])
 with cf.ThreadPoolExecutor(3)as ex:list(ex.map(one,[x for x in entries() if x[0] in wanted]))
