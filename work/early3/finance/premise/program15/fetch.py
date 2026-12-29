from pathlib import Path
import requests
url="https://huggingface.co/shibing624/text2vec-word2vec-tencent-chinese/resolve/main/light_Tencent_AILab_ChineseEmbedding.bin"
p=Path("vectors.bin")
if not p.exists() or p.stat().st_size!=116021049:
 r=requests.get(url,timeout=50); print(r.status_code,len(r.content),r.content[:90]);r.raise_for_status();assert len(r.content)==116021049;p.write_bytes(r.content)
