# %%
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
import re
from PIL import Image
from io import BytesIO
from nltk.tokenize import RegexpTokenizer
import nltk
from gensim.models import Word2Vec
from gensim.models import KeyedVectors
from nltk.corpus import stopwords
from sklearn.metrics.pairwise import cosine_similarity
# %%
df = pd.read_csv('dataset/data.csv')

print(len(df))
#%%
def _removeNonAscii(s):
    return ''.join(i for i in s if ord(i)<128)

def make_lower_case(text):
    return text.lower()

def remove_stop_words(text):
    text = text.split()
    stop = set(stopwords.words('english'))
    text = [w for w in text if w not in stop]
    text = ' '.join(text)

    return text

def remove_punctuation(text):
    html_pattern = re.compile('<.*?>')
    return html_pattern.sub('', text)

def remove_html(text):
    tokenizer = RegexpTokenizer(r'[a-zA-Z]+')
    text = tokenizer.tokenize(text)
    text = ' '.join(text)
    return text

df['cleaned'] = df['Desc'].apply(_removeNonAscii)
df['cleaned'] = df.cleaned.apply(make_lower_case)
df['cleaned'] = df.cleaned.apply(remove_stop_words)
df['cleaned'] = df.cleaned.apply(remove_punctuation)
df['cleaned'] = df.cleaned.apply(remove_html)
print(df['cleaned'])
# %%

df['cleaned'].replace('', np.nan, inplace= True)
df = df[df['cleaned'].notna()]

corpus = []

for words in df['cleaned']:
    corpus.append(words.split())

print(corpus[:5])

#%%
word2vec_model = Word2Vec(vector_size=300, window=5, min_count=2, workers=4)
word2vec_model.build_vocab(corpus)
word2vec_model.wv.vectors_lockf = np.ones(len(word2vec_model.wv), dtype=np.float32)
word2vec_model.wv.intersect_word2vec_format('GoogleNews-vectors-negative300.bin.gz', binary=True)
word2vec_model.train(corpus, total_examples=word2vec_model.corpus_count, epochs=15)

#%%
def get_document_vectors(document_list):
    document_embedding_list = []

    for line in document_list:
        doc2vec = None
        count = 0

        for word in line.split():

            if word in list(word2vec_model.wv.index_to_key):
                count += 1

                if doc2vec is None:

                    doc2vec = word2vec_model.wv[word]

                else:
                    doc2vec = doc2vec + word2vec_model.wv[word]

        if doc2vec is not None:
            doc2vec = doc2vec / count
            document_embedding_list.append(doc2vec)

    return document_embedding_list


document_embedding_list = get_document_vectors(df['cleaned'])
print('문서 벡터의 수 :',len(document_embedding_list))

#%%

cosine_similarities = cosine_similarity(document_embedding_list, document_embedding_list)
print('코사인 유사도 매트릭스의 크기 :',cosine_similarities.shape)

#%%

def recommendations(title):
    books = df[['title', 'image_link']]

    indices = pd.Series(df.index, index = df['title']).drop_duplicates()
    idx = indices[title]

    sim_scores = list(enumerate(cosine_similarities[idx]))
    sim_scores = sorted(sim_scores, key = lambda x:x[1], reverse= True)
    sim_scores = sim_scores[1:6]

    book_indices = [i[0] for i in sim_scores]

    recommend = books.iloc[book_indices].reset_index(drop=True)

    fig = plt.figure(figsize=(20,30))

    for index, row in recommend.iterrows():
        response = requests.get(row['image_link'])
        img = Image.open(BytesIO(response.content))
        fig.add_subplot(1,5, index + 1)
        plt.imshow(img)
        plt.title(row['title'])

recommendations("The Murder of Roger Ackroyd")