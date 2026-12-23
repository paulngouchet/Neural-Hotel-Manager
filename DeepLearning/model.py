# things we need for NLP
import numpy as np
# This code is for tensorflow 1, this gives the same functions with tensorflow 2
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import os
import random
import json
from nltk.stem.lancaster import LancasterStemmer
from nltk.tokenize import NLTKWordTokenizer

# Number of passes on all the questions
STEPS = int(os.environ.get('TRAINING_STEPS', '150000'))

stemmer = LancasterStemmer()
# Cuts a sentence in words. nltk.word_tokenize does the same but it needs a download
tokenizer = NLTKWordTokenizer()
with open('contexts.json') as json_data:
    contexts = json.load(json_data)

words = []
classes = []
documents = []
ignore_words = ['?']

# loop through each sentence in our contexts patterns
for intent in contexts['contexts']:
    for pattern in intent['patterns']:
        # tokenize each word in the sentence
        w = tokenizer.tokenize(pattern)
        print(w)
        # add to our words list
        words.extend(w)
        # add to documents in our corpus
        documents.append((w, intent['tag']))
        # add to our classes list
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

# stem and lower each word and remove duplicates
words = [stemmer.stem(w.lower()) for w in words if w not in ignore_words]
words = sorted(list(set(words)))
# remove duplicates
classes = sorted(list(set(classes)))
print (len(documents), "documents")
print (len(classes), "classes", classes)
print (len(words), "unique stemmed words", words)
# create our training data
training = []
output = []
# create an empty array for our output
output_empty = [0] * len(classes)

# training set, bag of words for each sentence
for doc in documents:
    # initialize our bag of words
    bag = []
    # list of tokenized words for the pattern
    pattern_words = doc[0]
    # stem each word
    pattern_words = [stemmer.stem(word.lower()) for word in pattern_words]
    # create our bag of words array
    for w in words:
        bag.append(1) if w in pattern_words else bag.append(0)
    # output is a '0' for each tag and '1' for current tag
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    training.append([bag, output_row])

# shuffle our features and turn into np.array
random.shuffle(training)
# The bag and the tag do not have the same size, numpy needs dtype=object to accept it
training = np.array(training, dtype=object)
# create train and test lists
train_x = list(training[:,0])
train_y = list(training[:,1])
#print (train_x, train_y)
D = len(train_x[0])
M1 = 8
M2 = 8
K = len(train_y[0])
# tensor flow variables are not the same as regular Python variables

def init_weights(shape):
    return tf.Variable(tf.random_normal(shape, stddev=0.02))

def forward(X, W1, b1, W2, b2, W3, b3):
    Z1 = tf.nn.sigmoid(tf.matmul(X, W1) + b1)
    Z2 = tf.nn.sigmoid(tf.matmul(Z1, W2) + b2)
    return tf.matmul(Z2, W3) + b3

tfX = tf.placeholder(tf.float32, [None, D], name="input")
tfY = tf.placeholder(tf.float32, [None, K])
W1 = init_weights([D, M1]) # create symbolic variables
b1 = init_weights([M1])
W2 = init_weights([M1, M2])
b2 = init_weights([M2])
W3 = init_weights([M2, K])
b3 = init_weights([K])
logits = forward(tfX, W1, b1, W2, b2, W3, b3)
cost = tf.reduce_mean(
  tf.nn.softmax_cross_entropy_with_logits(
    labels=tfY,
    logits=logits
  )
)
train_op = tf.train.GradientDescentOptimizer(0.1).minimize(cost) # Building an optimizer
# softmax like in the cost, so the scores of the tags add up to 1
predict_op = tf.nn.softmax(logits, name="output")
sess = tf.Session()
init = tf.global_variables_initializer()
sess.run(init)

for i in range(STEPS):
    sess.run(train_op, feed_dict={tfX: train_x, tfY: train_y})
    if i % 1000 == 0:                               #This is just for testing purpose don't worry about it
        print(float(i)/STEPS, "cost", sess.run(cost, feed_dict={tfX: train_x, tfY: train_y}))

# On the questions of the training. There are no other ones, so this says nothing about new questions
pred = sess.run(predict_op, feed_dict={tfX: train_x})
print("Accuracy on the training questions:", np.mean(np.argmax(pred, axis=1) == np.argmax(train_y, axis=1)))

saver = tf.train.Saver()
save_path = saver.save(sess, "saved_chatbot.ckpt")
print("Model saved to %s" % save_path)
# save all of our data structures
# json and not pickle, because opening a pickle file can run code
with open( "training_data.json", "w" ) as data_file:
    json.dump( {'words':words, 'classes':classes}, data_file )
