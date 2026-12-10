import os,json
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from src.data import load_dataset,documents
from src.retrieval import Retriever
from src.rag import ask
ROOT=Path(__file__).parent
load_dotenv(ROOT/'.env')
st.set_page_config(page_title='CollegeAssist',page_icon='📚',layout='wide')
@st.cache_resource(show_spinner='Building search index…',max_entries=3)
def build(raw,name):
    df,stats,rejected,conflicts=load_dataset(raw,name)
    docs=documents(df)
    return df,stats,rejected,conflicts,Retriever(docs)
with st.sidebar:
    st.title('CollegeAssist')
    page=st.radio('Workspace',['Chat assistant','Dataset explorer','Evaluation','Feedback & analytics','About'])
    upload=st.file_uploader('Replace dataset',type=['csv','json'])
    mode=st.selectbox('Retrieval',['Hybrid','Semantic','Keyword','Hybrid + rerank'])
    k=st.slider('Top-k',1,5,3); threshold=st.slider('Cosine threshold',0.,1.,.35)
    model=st.text_input('Groq model',os.getenv('GROQ_MODEL','llama-3.3-70b-versatile'))
    strict=st.checkbox('Strict evidence-only answers',True)
    logging=st.checkbox('Keep unanswered questions in this session',False)
    st.caption('API key configured' if os.getenv('GROQ_API_KEY') else 'API key missing — configure .env')
    if st.button('Clear chat'): st.session_state.history=[]
p=ROOT/'data/college_faq.csv'; raw,name=(upload.getvalue(),upload.name) if upload else (p.read_bytes(),p.name)
try: df,stats,rejected,conflicts,retriever=build(raw,name)
except Exception as exc: st.error(f'Unable to prepare dataset: {type(exc).__name__}. Check schema and model downloads.');st.stop()
if st.session_state.get('fingerprint')!=stats['fingerprint']:
    st.session_state.update(fingerprint=stats['fingerprint'],history=[],logs=[],feedback=[])
st.sidebar.caption(f'{name} · {len(df)} records · MiniLM / FAISS')
if not upload: st.info('Demonstration dataset: fictional college information, not official institutional facts.')
if page=='Chat assistant':
    st.title('Dataset-grounded AI assistant');st.caption('Ask questions and inspect the evidence behind each answer.')
    if not st.session_state.history: st.write('Try: What are the library hours? · What is CS301? · What is the highest placement salary?')
    q=st.chat_input('Ask about the dataset')
    if q and q.strip():
        with st.spinner('Retrieving and verifying evidence…'):
            try: a=ask(retriever,q,model,mode,k,threshold,strict,st.session_state.history[-1]['question'] if st.session_state.history else '')
            except Exception: st.error('Retrieval failed. Check model availability.');st.stop()
        st.session_state.history.append(a)
        if logging and a['status'] not in ['supported','partially_supported']:
            st.session_state.logs.append(dict(question=q,status=a['status'],timestamp=datetime.now(timezone.utc).isoformat(),dataset=name,mode=mode,highest_cosine=max([r['cosine'] for r in a['records']],default=None)))
    for i,a in enumerate(st.session_state.history):
        with st.chat_message('user'): st.write(a['question'])
        with st.chat_message('assistant'):
            st.write(a['answer']);st.caption(f"{a['status']} · {a['total_ms']} ms")
            with st.expander('How this answer was generated'):
                st.write({key:a[key] for key in ['query','mode','retrieval_ms','generation_ms','status']});st.write('Verified evidence',a['evidence']);st.dataframe(pd.DataFrame(a['records']),hide_index=True)
            feedback=st.selectbox('Feedback',['Select','Helpful','Not helpful','Incorrect answer','Missing information'],key=f'fb{i}')
            if st.button('Save feedback',key=f'save{i}') and feedback!='Select': st.session_state.feedback.append(dict(question=a['question'],answer=a['answer'],sources=[e['id'] for e in a['evidence']],feedback=feedback));st.success('Saved for this session')
elif page=='Dataset explorer':
    st.title('Dataset quality');st.write(stats);st.bar_chart(df.category.value_counts());st.caption(f'{len(retriever.docs)} indexed chunks');st.dataframe(df);st.subheader('Rejected records');st.dataframe(rejected);st.subheader('Potential conflicts');st.dataframe(conflicts)
elif page=='Evaluation':
    st.title('Evaluation dashboard');p=ROOT/'evaluation/results.csv'
    if p.exists():
        results=pd.read_csv(p);st.dataframe(results);summary=results.groupby('mode')[['hit','mrr','retrieval_ms']].mean();st.dataframe(summary);st.bar_chart(summary[['hit','mrr']]);st.download_button('Export results',p.read_bytes(),'results.csv')
    else: st.info('No measured results yet. Run python -m evaluation.run --live from the project folder.')
elif page=='Feedback & analytics':
    st.title('Feedback and unanswered questions')
    for label,items in [('Unanswered',st.session_state.logs),('Feedback',st.session_state.feedback)]:
        st.subheader(label);table=pd.DataFrame(items);st.dataframe(table);st.download_button('Export '+label,table.to_csv(index=False),label+'.csv')
else:
    st.title('System architecture');st.code('Dataset → cleaning → MiniLM embeddings → FAISS + BM25 → RRF → optional reranker → Groq → evidence validation → answer');st.write('Strict mode renders verified source excerpts. Similarity is not answer confidence. Evidence matching does not guarantee relevance or completeness.')
