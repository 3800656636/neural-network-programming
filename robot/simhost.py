import os,sys,runpy,types,pathlib,hashlib,json
f=pathlib.Path("final/world.py")
assert hashlib.sha256(f.read_bytes()).hexdigest()==json.load(open("final/plan/lock_main.json"))[str(f)]
src=f.read_text()
old="os.environ['MUJOCO_GL']='glfw'"
assert src.count(old)==1
world=types.ModuleType("world")
world.__file__=str(f.resolve())
sys.modules["world"]=world
exec(compile(src.replace(old,"os.environ['MUJOCO_GL']='egl'"),str(f),"exec"),vars(world))
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name="__main__")

