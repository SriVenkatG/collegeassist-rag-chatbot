from src.data import load_dataset,documents
from src.rag import validate,FALLBACK,rewrite,ask
from types import SimpleNamespace
import json

def test_clean():
    df,s,_,_=load_dataset(b'question,answer\nQ,A\nQ,A\nX,\n','a.csv');assert len(df)==1 and s['duplicates']==1 and s['missing']==1

def test_json():
    df,*_=load_dataset(b'[{"question":"Q","answer":"A"}]','a.json');assert documents(df)[0]['chunk']=='A'

def test_invalid():
    import pytest
    with pytest.raises(ValueError):load_dataset(b'x,y\n1,2','a.csv')

def test_evidence():
    rows=[{'id':'1','chunk':'The fee is 500.'}];p={'status':'supported','answer':'The fee is 900.','evidence':[{'id':'1','quote':'The fee is 500.'}]};assert validate(p,rows)[0]=='The fee is 500. [1]';assert validate(p,rows,False)[0]==FALLBACK

def test_fake_citation():
    assert validate({'status':'supported','evidence':[{'id':'fake','quote':'x'}]},[])[0]==FALLBACK

def test_followup():assert 'library' in rewrite('What are its hours?','Tell me about the library')

def test_no_context():
    class R:
        def search(self,*a):return []
    assert ask(R(),'weather','model')['answer']==FALLBACK

def test_mock_llm():
    class R:
        def search(self,*a):return [{'id':'1','question':'Fee?','chunk':'Fee is 500.'}]
    def create(**kw):
        assert 'Fee is 500.' in kw['messages'][1]['content'];return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({'status':'supported','answer':'Fee is 500.','evidence':[{'id':'1','quote':'Fee is 500.'}]})))])
    client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert ask(R(),'Fee?','model',client=client)['status']=='supported'
