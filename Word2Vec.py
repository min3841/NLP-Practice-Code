import urllib.request
import pandas as pd
from gensim.models.word2vec import Word2Vec
from konlpy.tag import Okt
from tqdm import tqdm
import matplotlib.pyplot as plt

urllib.request.urlretrieve('https://raw.githubusercontent.com/e9t/nsmc/master/ratings.txt',
                           filename='dataset/ratings.txt')

train_data = pd.read_table('dataset/ratings.txt')

train_data = train_data.dropna(how = 'any')

train_data['document'] = train_data['document'].str.replace("[^ㄱ-ㅎ ㅏ-ㅣ 가-힣]","", regex=True)

stopwords = ['의','가','이','은','들','는','좀','잘','걍','과','도','를','으로','자','에','와','한','하다']

okt = Okt()

tokenized_data = []

for sentence  in tqdm(train_data['document']):

    tokenized_sentence = okt.morphs(sentence, stem=True)
    stopwords_removed_sentence = [word for word in tokenized_sentence if word not in stopwords]
    tokenized_data.append(stopwords_removed_sentence)

print('리뷰의 최대 길이 :',max(len(review) for review in tokenized_data))
print('리뷰의 평균 길이 :',sum(map(len, tokenized_data))/len(tokenized_data))
plt.hist([len(review) for review in tokenized_data], bins=50)
plt.xlabel('length of samples')
plt.ylabel('number of samples')
plt.savefig('step.png',dpi=150)

from gensim.models import Word2Vec

model = Word2Vec(sentences= tokenized_data, vector_size= 100, window= 5, min_count= 5,
                 workers= 4, sg=0)

print(model.wv.most_similar("최민식"))
