# %%
import tensorflow as tf
import tensorflow_hub as hub
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

data = pd.read_csv("dataset/spam.csv", encoding="latin-1")
# %%
print(data.head(5))
# %%
data['v1'] = data["v1"].replace(['ham','spam'], [0,1])
X = data['v2'].to_numpy()
y = data['v1'].to_numpy()

print(X[:5])

# %%

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size= 0.2, random_state= 42, stratify= y)
print(X_train.shape)
print(X_test.shape)

# %%
elmo = hub.load("https://tfhub.dev/google/elmo/3")
print(elmo.signatures.keys())

#%%

def get_elmo_embeddings(texts, batch_size=32):

    result = []

    for i in range(0, len(texts), batch_size):

        batch = tf.constant(texts[i:i+batch_size], dtype=tf.string)

        output = elmo.signatures['default'](
            text=batch
        )

        result.append(output['default'].numpy())

    return np.concatenate(result, axis=0)

#%%

X_train_elmo = get_elmo_embeddings(X_train)
X_test_elmo = get_elmo_embeddings(X_test)

#%%
y_train = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)

#%%

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input, Dropout



input_layer = Input(shape=(1024,))
hideen_layer = Dense(256, activation='relu')(input_layer)
output_layer = Dense(1, activation='sigmoid')(hideen_layer)
model = Model(input_layer, output_layer)
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['acc'])

#%%
history = model.fit(X_train_elmo, y_train, epochs=10, batch_size=32, validation_split=0.2)

# %%
loss, accuracy = model.evaluate(X_test_elmo, np.asarray(y_test, dtype=np.float32).reshape(-1,1))

print('Loss:', loss)
print('Accuracy:', accuracy)


# %%

y_pred = model.predict(X_test_elmo)
y_pred = y_pred.reshape(-1)
y_pred = (y_pred >= 0.5).astype(np.int32)
y_test_eval = np.asarray(y_test).reshape(-1).astype(np.int32)
print(classification_report(
    y_test_eval,
    y_pred,
    target_names=['ham', 'spam']
))


# %%
