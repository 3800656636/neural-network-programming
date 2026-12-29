"""Process-local Windows runtime fix for high-mesh-count Plus tasks.
No file changes to the simulation package. Active only inside this project's Plus process."""
import os,sys
if sys.platform=='win32' and os.environ.get('FS_PLUS')=='1' and os.path.basename(sys.prefix).lower()=='sim':
 import ctypes
 _crt=ctypes.CDLL('ucrtbase')
 if _crt._getmaxstdio()<8192:
  assert _crt._setmaxstdio(8192)>=4096
