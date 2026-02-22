import os
import streamlit as st
import time
from pathlib import Path

from search import MitreSearch
from llm import LLMServer


MODELS_PATH = os.environ.get('MODELS_PATH')
DATA_PATH = os.environ.get('DATA_PATH')

TOP_K = int(os.environ.get('TOP_K', 15))
TOP_N = int(os.environ.get('TOP_N', 5))
USE_RERANK = os.environ.get('USE_RERANK', 'true').lower() == 'true'

LLM_URL = os.environ.get(
    'LLM_URL',
    'http://llama-server:8000/v1/completions'
)

EMBED_MODEL_PATH = str(Path(MODELS_PATH) / 'embed_model')
RERANK_MODEL_PATH = str(Path(MODELS_PATH) / 'rerank_model')
LLM_MODEL_PATH = str(Path(MODELS_PATH) / 'llm_model')
INDEX_FILE = str(Path(DATA_PATH) / 'faiss.index')

@st.cache_resource
def load_search_engine(use_rerank: bool):

    return MitreSearch(
        data_dir=DATA_PATH,
        embd_model_path=EMBED_MODEL_PATH,
        index_file=INDEX_FILE,
        top_k=TOP_K,
        top_n=TOP_N,
        rerank_model_path=RERANK_MODEL_PATH,
        use_rerank=use_rerank,
    )


@st.cache_resource
def load_llm():
    return LLMServer(
        server_url=LLM_URL
    )


st.set_page_config(
    page_title='MITRE RAG Assistant',
    layout='wide',
)

st.sidebar.header('Configuration')

top_k = st.sidebar.slider('Top K candidates for reranking', 5, 50, TOP_K)
use_rerank = st.sidebar.toggle('Use Rerank', value=USE_RERANK)

search_engine = load_search_engine(use_rerank)
llm_server = load_llm()

search_engine.top_k = top_k


if 'history' not in st.session_state:
    st.session_state.history = []


query = st.chat_input('Paste logs or describe suspicious activity...')

if query:
    st.session_state.history.append(('user', query))

    with st.spinner():

        start_time = time.time()

        top_candidates = search_engine.search(query)
        rag_latency = round(time.time() - start_time, 2)

        llm_start = time.time()
        result, raw_result = llm_server.process_query(query, top_candidates)
        llm_latency = round(time.time() - llm_start, 2)

        latency = round(time.time() - start_time, 2)

    st.session_state.history.append(
        ('assistant', result, raw_result, rag_latency, llm_latency, latency, top_candidates)
    )

for message in st.session_state.history:

    role = message[0]

    if role == 'user':
        with st.chat_message('user'):
            st.markdown(message[1])

    elif role == 'assistant':
        with st.chat_message('assistant'):

            result = message[1]
            raw_result = message[2]
            rag_latency = message[3]
            llm_latency = message[4]
            latency = message[5]
            top_candidates = message[6]

            confidence = result.get('confidence', 0)
            try:
                confidence = int(confidence)
            except:
                confidence = 0

            st.markdown(f'''
**Technique:** {result.get('id', 'N/A')} — {result.get('name', 'N/A')}

**Confidence:** {confidence}%

**Explanation:**
{result.get('explanation', 'No explanation available.')}
''')

            st.caption(f'⏱ Total: {latency}s | RAG: {rag_latency}s | LLM: {llm_latency}s')

            with st.expander('Retrieved Candidates'):

                for i, cand in enumerate(top_candidates, 1):
                    st.markdown(
                        f'{i}. **{cand.get('id', 'N/A')} — {cand.get('name', 'N/A')}**  \n'
                        f'Score: `{round(cand.get('score', 0), 4)}`'
                    )
            
            with st.expander('Raw LLM Output'):
                st.code(raw_result)