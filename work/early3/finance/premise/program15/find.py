import requests,concurrent.futures as cf
def check(q):
 try:
  r=requests.get("https://huggingface.co/api/"+q,timeout=8)
  print(q,r.status_code,[x["id"] for x in r.json()[:18]])
 except Exception as e:print(str(e)[:90])
with cf.ThreadPoolExecutor(5) as p:list(p.map(check,['models?search=sgns','models?search=word2vec-chinese','models?search=chinese-word','datasets?search=financial%20news%20chinese','datasets?search=Chinese-Word-Vectors']))
