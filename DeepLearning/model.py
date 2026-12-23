# Train the hotel chatbot: turns each question in a bag of words and learns which intent (tag) it belongs to
# Run once by hand before response.py, writes saved_chatbot.ckpt and training_data
# Written for tensorflow 1. contexts.json is not in the repo
# things we need for NLP
import nltk
import numpy as np
import tensorflow as tf
import random
import json
from nltk.stem.lancaster import LancasterStemmer

# Keeps the root of the words, so "rooms" and "room" are the same
stemmer = LancasterStemmer()
# {"contexts": [{"tag": ..., "patterns": [questions], "responses": [answers]}]}
with open('contexts.json') as json_data:
    contexts = json.load(json_data)

# All the words, all the tags, and the list of (words of the question, tag)
words = []
classes = []
documents = []
ignore_words = ['?']

# loop through each sentence in our contexts patterns
for intent in contexts['contexts']:
    for pattern in intent['patterns']:
        # tokenize each word in the sentence
        w = nltk.word_tokenize(pattern)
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
# Each training row is [bag of words, one hot vector of the tag]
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
training = np.array(training)
# create train and test lists
train_x = list(training[:,0])
# The 2 parts do not have the same size, new versions of numpy refuse this without dtype=object
train_y = list(training[:,1])
#print (train_x, train_y)
# D is the number of words (input), K the number of tags (output), 2 hidden layers of 8 neurons
D = len(train_x[0])
M1 = 8
M2 = 8
K = len(train_y[0])
# tensor flow variables are not the same as regular Python variables

# Random start values with the given shape, also used for the bias
def init_weights(shape):
    return tf.Variable(tf.random_normal(shape, stddev=0.02))

# X shape (questions, D), returns one score per tag, shape (questions, K)
def forward(X, W1, b1, W2, b2, W3, b3):
    Z1 = tf.nn.sigmoid(tf.matmul(X, W1) + b1)
    Z2 = tf.nn.sigmoid(tf.matmul(Z1, W2) + b2)
    return tf.matmul(Z2, W3) + b3

# The names "input" and "output" are used by response.py to find them again
tfX = tf.placeholder(tf.float32, [None, D], name="input")
tfY = tf.placeholder(tf.float32, [None, K])
W1 = init_weights([D, M1]) # create symbolic variables
b1 = init_weights([M1])
W2 = init_weights([M1, M2])
b2 = init_weights([M2])
W3 = init_weights([M2, K])
b3 = init_weights([K])
logits = forward(tfX, W1, b1, W2, b2, W3, b3)
# Softmax loss: only one tag is right for each question
cost = tf.reduce_mean(
  tf.nn.softmax_cross_entropy_with_logits(
    labels=tfY,
    logits=logits
  )
)
# 0.1 is the learning rate
train_op = tf.train.GradientDescentOptimizer(0.1).minimize(cost) # Building an optimizer
# The scores saved for response.py go through a sigmoid and not a softmax
predict_op = tf.nn.sigmoid(logits, name="output")
sess = tf.Session()
init = tf.global_variables_initializer()
sess.run(init)

# 150000 passes on all the questions
for i in range(150000):
    sess.run(train_op, feed_dict={tfX: train_x, tfY: train_y})
    # pred is not used, it doubles the work of each turn
    pred = sess.run(predict_op, feed_dict={tfX: train_x})
    if i % 100 == 0:                               #This is just for testing purpose don't worry about it
        print(float(i)/150000)
        #print("The predicted value is ")
        #print(pred)
        #print("label is ")
        #print(Y)
        #print("Accuracy:", np.mean(Y == pred))

# Saving the network and the lists needed to rebuild the bag of words
saver = tf.train.Saver()
save_path = saver.save(sess, "saved_chatbot.ckpt")
print("Model saved to %s" % save_path)
# save all of our data structures
import pickle
pickle.dump( {'words':words, 'classes':classes, 'train_x':train_x, 'train_y':train_y}, open( "training_data", "wb" ) )
