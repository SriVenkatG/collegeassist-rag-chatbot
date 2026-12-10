import argparse,json,os,time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from src.data import load_dataset,documents
from src.retrieval import Retriever
from src.rag import ask,rewrite,FALLBACK
ROOT=Path(__file__).resolve().parents[1]

def run(live=False):
    load_dotenv(ROOT/'.env'); p=ROOT/'data/college_faq.csv'; df,*_=load_dataset(p.read_bytes(),p.name); r=Retriever(documents(df)); cases=json.loads((ROOT/'evaluation/questions.json').read_text()); results=[]
    for mode in ['Semantic','Keyword','Hybrid','Hybrid + rerank']:
        for i,c in enumerate(cases,1):
            start=time.perf_counter(); hits=r.search(rewrite(c['question'],c['previous']),3,mode); ids=[h['id'] for h in hits]; elapsed=(time.perf_counter()-start)*1000
            ranks=[ids.index(x)+1 for x in c['expected_ids'] if x in ids]
            row=dict(test=i,mode=mode,**c,retrieved_ids=ids,hit=int(bool(ranks)) if c['expected_ids'] else None,mrr=1/min(ranks) if ranks else (0 if c['expected_ids'] else None),retrieval_ms=elapsed,actual='NOT RUN',grounded='Pending manual review',status='not_run')
            if live:
                a=ask(r,c['question'],os.getenv('GROQ_MODEL','llama-3.3-70b-versatile'),mode,previous=c['previous']); row.update(actual=a['answer'],status=a['status'],total_ms=a['total_ms'],grounded=('Error' if a['status']=='api_error' else ('Yes' if a['answer']==FALLBACK else 'No') if not c['expected_ids'] else 'Pending manual review'))
            results.append(row)
        pd.DataFrame(results).to_csv(ROOT/'evaluation/results.csv',index=False)
    print(pd.DataFrame(results).groupby('mode')[['hit','mrr','retrieval_ms']].mean())
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');run(parser.parse_args().live)
