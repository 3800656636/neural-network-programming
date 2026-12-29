import requests
for model in ['pangda/word2vec-skip-gram-mixed-large-chinese','shibing624/text2vec-word2vec-tencent-chinese','LIU93/Modern_Chinese_Word2vec']:
 r=requests.get("https://huggingface.co/api/models/"+model+"/tree/main")
 print(model,[(x['path'],x['size'])for x in r.json()][:10])
