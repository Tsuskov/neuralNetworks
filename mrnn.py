from data import train_data, test_data
import numpy as np

vocab = list(set([word for sentence in train_data.keys() for word in sentence.split()]))
vocab_size = len(vocab)
print('%d unique words found' % vocab_size)

word_to_index = {word: i for i, word in enumerate(vocab)}
index_to_word = {i: word for i, word in enumerate(vocab)}
print(word_to_index['good']) 
print(index_to_word[0])

def createInputs(text):
  '''
  Returns an array of one-hot vectors representing the words
  in the input text string.
  - text is a string
  - Each one-hot vector has shape (vocab_size, 1)
  '''
  inputs = []
  for w in text.split(' '):
    v = np.zeros((vocab_size, 1))
    v[word_to_index[w]] = 1
    inputs.append(v)
  return inputs
