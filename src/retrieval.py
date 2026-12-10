import re
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')

@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')

def tokens(text):
    return re.findall(r'[\w-]+',text.lower())

class Retriever:
    def __init__(self, docs):
        import faiss
        from rank_bm25 import BM25Okapi
        self.docs=docs
        vectors=np.asarray(encoder().encode([d['text'] for d in docs],normalize_embeddings=True),dtype='float32')
        self.index=faiss.IndexFlatIP(vectors.shape[1]); self.index.add(vectors)
        self.bm=BM25Okapi([tokens(d['text']) for d in docs])
    def search(self, question, k=3, mode='Hybrid', threshold=.35):
        q=np.asarray(encoder().encode([question],normalize_embeddings=True),dtype='float32')
        scores, ids=self.index.search(q,len(self.docs))
        dense={int(i):float(s) for i,s in zip(ids[0],scores[0])}
        sparse=self.bm.get_scores(tokens(question))
        n=min(len(self.docs),max(10,k))
        dr=list(dense)[:n]; br=[int(i) for i in np.argsort(-sparse) if sparse[i]>0][:n]
        fusion={i:(1/(60+dr.index(i)+1) if i in dr else 0)+(1/(60+br.index(i)+1) if i in br else 0) for i in set(dr+br)}
        order=dr if mode=='Semantic' else br if mode=='Keyword' else sorted(fusion,key=lambda i:(-fusion[i],i))
        rr={}
        if mode=='Hybrid + rerank' and order:
            rr=dict(zip(order,map(float,reranker().predict([(question,self.docs[i]['text']) for i in order]))))
            order=sorted(order,key=rr.get,reverse=True)
        out=[]; seen=set()
        for i in order:
            d=self.docs[i]
            if d['id'] in seen: continue
            if mode=='Semantic' and dense[i]<threshold: continue
            if mode.startswith('Hybrid') and dense[i]<threshold and i not in br: continue
            seen.add(d['id']); out.append({**d,'cosine':dense[i],'bm25':float(sparse[i]),'keyword_rank':br.index(i)+1 if i in br else None,'fusion':fusion.get(i,0),'rerank':rr.get(i)})
            if len(out)>=k: break
        return out
