from pathlib import Path
import tempfile,zipfile,sys,subprocess,shutil
out=Path('../../../../../outputs').resolve()
assert out.exists()
for f,o in [('viewer.html','示范回放.html'),('README.md','实验报告.md'),('compound.csv','双目标.csv')]:
 shutil.copyfile(f,out/('神经网络编程15-'+o))
zipname=out/'神经网络编程15-运行及复现.zip'
with zipfile.ZipFile(zipname,'w',compression=zipfile.ZIP_DEFLATED)as z:
 for p in Path('.').iterdir():
  if p.is_file() and p.suffix in ['.csv','.json','.npz','.md','.html','.pt','.py'] and p.name not in ['find.py','files.py','pack.py']:z.write(p,p.name)
with tempfile.TemporaryDirectory(dir='.')as tmp:
 with zipfile.ZipFile(zipname)as z:
  assert z.testzip()is None
  z.extractall(tmp)
 for args in [['teach.py','--index','0'],['teach.py','--model','cnn_92_both','--max-steps','2'],['audit.py']]:
  subprocess.run([sys.executable,'-B',*args],cwd=tmp,check=True)
print(zipname,zipname.stat().st_size)
