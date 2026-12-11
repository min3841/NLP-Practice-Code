import urllib.request
from lxml import etree
import re
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from gensim.models import Word2Vec
from gensim.models import KeyedVectors

urllib.request.urlretrieve("https://raw.githubusercontent.com/ukairia777/tensorflow-nlp-tutorial/main/09.%20Word%20Embedding/dataset/ted_en-20160408.xml",
                           filename='dataset/ted_en.xml')

targetXML = open('dataset/ted_en.xml', 'r', encoding='utf8')

target_text = etree.parse(targetXML)

parse_text = target_text.xpath('//content/text()')

sent_text = []

for text in parse_text:

    token = re.sub(r'\([^)]*\)','',text)
    token = sent_tokenize(token)
    sent_text.extend(token)

normalized_text = []
for sent in sent_text:

    normalized = re.sub(r'[^a-z0-9]+',' ',sent.lower())
    normalized_text.append(normalized)


word_token = []

for sent in normalized_text:

    token = word_tokenize(sent)

    word_token.append(token)


stop_words = stopwords.words('english')

result = [[word for word in words if word not in stop_words]
          for words in word_token]


models = Word2Vec(sentences=result, vector_size=100, window=5, min_count=5, workers=4, sg=0)

models.wv.save_word2vec_format('dataset/eng_w2v')

# load_model = KeyedVectors.load_word2vec_format('dataset/eng_w2v')

print(models.wv.most_similar('man'))