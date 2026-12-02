import streamlit as st
from sentence_transformers import SentenceTransformer
import time

#start = time.time()#

@st.cache_resource
def load_model():
    return SentenceTransformer(
     "BAAI/bge-small-en-v1.5"
)

def generate_emebeddings(chunks):
    model = load_model()
    return model.encode(chunks)
    #print("Embedding Time",time.time()-start)
