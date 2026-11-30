import pandas as pd
from sklearn.datasets import fetch_20newsgroups
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical

newsdata  = fetch_20newsgroups(subset='train')

data = pd.DataFrame(newsdata.data, columns=['email'])

data['target'] = pd.Series(newsdata.target)

newsdata_test  = fetch_20newsgroups(subset='test')

train_email = data['email']
train_label = data['target']
test_email = newsdata_test.data
test_label = newsdata_test.target

vocab_size = 10000
num_classes = 20

def prepare_data(train_data,test_data, mode):

    token = Tokenizer(num_words= vocab_size)

    token.fit_on_texts(train_data)

    X_train = token.texts_to_matrix(train_data,mode=mode)

    X_test = token.texts_to_matrix(test_data, mode=mode)

    return X_train ,X_test, token.index_word

X_train ,X_test, index_to_word = prepare_data(train_email,test_email,'binary')

y_train = to_categorical(train_label, num_classes)
y_test = to_categorical(test_label, num_classes)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

def fit_and_evaluate(X_train, y_train, X_test, y_test):

    model = Sequential()

    model.add(Dense(256, input_shape = (vocab_size,), activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(loss="categorical_crossentropy", optimizer='adam', metrics=['accuracy'])
    model.fit(X_train, y_train, batch_size=128, epochs=5, verbose=1, validation_split=0.1)
    score = model.evaluate(X_train,y_train, batch_size=128, verbose=0)

    return score[1]

modes = ['binary', 'count', 'tfidf', 'freq'] # 4개의 모드를 리스트에 저장.

for mode in modes: # 4개의 모드에 대해서 각각 아래의 작업을 반복한다.
    X_train, X_test, _ = prepare_data(train_email, test_email, mode) # 모드에 따라서 데이터를 전처리
    score = fit_and_evaluate(X_train, y_train, X_test, y_test) # 모델을 훈련하고 평가.
    print(mode+' 모드의 테스트 정확도:', score)