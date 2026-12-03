import pandas as pd
import numpy as np
from string import punctuation

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

df = pd.read_csv('dataset/ArticlesApril2018.csv')

headline = []

headline.extend(list(df.headline.values))

headline = [ i for i in headline if i != 'Unknown']

def repreprocessing(raw_sentence):
    preproceseed_sentence = raw_sentence.encode('utf8').decode('ascii','ignore')

    return''.join(word for word in preproceseed_sentence if word not in punctuation).lower()

preprocessed_headline = [repreprocessing(i) for i in headline]


token = Tokenizer()

token.fit_on_texts(preprocessed_headline)

vocab_size  = len(token.word_index) + 1

print(vocab_size) #3494

sequences = list()

for word in preprocessed_headline:

    encoded = token.texts_to_sequences([word])[0]

    for i in range(1, len(encoded)):

        sequence = encoded[:i+1]
        sequences.append(sequence)


index_to_word = {}

for key, value in token.word_index.items():

    index_to_word[value] = key

max_len = max( len(i) for i in sequences)

print(max_len)


sequences = pad_sequences(sequences, maxlen=max_len, padding='pre')

sequences = np.array(sequences)

X = sequences[:,:-1]
y = sequences[:,-1]

y = to_categorical(y, num_classes= vocab_size)


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Dense, LSTM

embedding_dim = 10
hidden_units = 128

model = Sequential()

model.add(Embedding(vocab_size, embedding_dim))
model.add(LSTM(hidden_units))
model.add(Dense(vocab_size, activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])
model.fit(X, y, verbose= 2, epochs= 200)

def sentence_generation(model, tokenizer, current_word, n):

    init_word = current_word
    sentence = ''

    for _ in range(n):
        encoded = tokenizer.texts_to_sequences([current_word])[0]
        encoded = pad_sequences([encoded], maxlen=max_len-1, padding='pre')

        result = model.predict(encoded, verbose=0)
        result = np.argmax(result, axis=1)

        for word, index in tokenizer.word_index.items():

            if index == result:
                break

        current_word = current_word + ' ' + word
        sentence = sentence + ' ' + word

    sentence = init_word + sentence
    return sentence



print(sentence_generation(model, token, 'i', 10))