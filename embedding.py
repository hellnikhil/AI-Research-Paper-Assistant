#Embedding = Embeddings convert text into numerical vectors that preserve semantic meaning.

# QUESTION-- Why do we convert text into embeddings?

# Machines cannot understand raw text. They only understand numerical data.
# Therefore, we convert text into dense numerical vectors (embeddings) so that machine learning models can process and compare semantic meaning.

# QUESTION--What is special about embeddings?

# Embeddings preserve semantic relationships between words and sentences.
# Similar sentences produce vectors that are close to each other in vector space.


#QUESTION--What is the output dimension of all-MiniLM-L6-v2?

#[384 numerical values]384 dimension
#all-trained on many datasets 
#miniLM - lightweight transformer 
#l6-6 layers
#v2-improved_version

#QUESTION-What similarity metric is used in your FAISS code?

#vectorspace and L2 distance are used in my FAISS code

#QUESTION--What is L2 Distance?

#in simple term
#1.if distance is smaller the vector space is similar 
#2.if distance is larger the vector space is different 

#How does your system find similar research papers?

#My system convert the text into number with 384-dimensions help of all-miniLM-l6-v2 transformer.
#then it stored the convert value into FAISS index with help of L2 distance ,which allow semantic search similarity with help of vector space


from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(text_list):
    return model.encode(text_list)
