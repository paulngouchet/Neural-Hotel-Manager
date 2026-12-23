# Chat with the hotel bot in the terminal, uses the files written by model.py
# Everything runs when the file is imported, the questions start at the bottom
# things we need for NLP
import nltk
import pickle
import sys
import os
import numpy as np
import tensorflow as tf
import random
# import our chat-bot contexts file
import json
from nltk.stem.lancaster import LancasterStemmer

stemmer = LancasterStemmer()
# Too late to hide the tensorflow messages, tensorflow is already imported
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
# restore all of our data structures
# Loading a pickle file can run code, only use the file made by model.py
data = pickle.load( open("training_data", "rb" ) )
words = data['words']
classes = data['classes']
train_x = data['train_x']
train_y = data['train_y']
# things we need for Tensorflow

with open("contexts.json") as json_data:
    contexts = json.load(json_data)

# Load the network trained by model.py
sess = tf.InteractiveSession()
new_saver = tf.train.import_meta_graph("saved_chatbot.ckpt.meta")
new_saver.restore(sess, "saved_chatbot.ckpt")
data_in = sess.graph.get_tensor_by_name("input:0")
predict_op = sess.graph.get_tensor_by_name("output:0")

#print('checkpoint')
# Cut the sentence and keep the root of each word, same steps as the training
def clean_up_sentence(sentence):
    # tokenize the pattern
    sentence_words = nltk.word_tokenize(sentence)
    # stem each word
    sentence_words = [stemmer.stem(word.lower()) for word in sentence_words]
    return sentence_words

# return bag of words array: 0 or 1 for each word in the bag that exists in the sentence
def bow(sentence, words, show_details=False):
    # tokenize the pattern
    sentence_words = clean_up_sentence(sentence)
    # bag of words
    bag = [0]*len(words)
    
    for s in sentence_words:
        for i,w in enumerate(words):
            if w == s:
                bag[i] = 1
                if show_details:
                    print ("found in bag: %s" % w)
    return(np.array(bag))

# Minimum score to accept a tag
ERROR_THRESHOLD = 0.25
# Returns the list of (tag, score) above the threshold, best first
def classify(sentence):
    # generate probabilities from the model
    #results = model.predict([bow(sentence, words)])[0]
    results = sess.run(predict_op, feed_dict= {data_in:[bow(sentence, words)]})[0]
    # filter out predictions below a threshold
    results = [[i,r] for i,r in enumerate(results) if r>ERROR_THRESHOLD]
    # sort by strength of probability
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    
    for r in results:
        return_list.append((classes[r[0]], r[1]))
    # return tuple of intent and probability
    return return_list

# Print a random answer of the best tag, prints nothing when no tag is good enough
# userID is not used
def response(sentence, userID='123', show_details=False):
    results = classify(sentence)
    
    if show_details:
        print(results)
    # if we have a classification then find the matching intent tag
    if results:
        # loop as long as there are matches to process
        # If the best tag is not in contexts.json, try the next one
        while results:
            #print('\nresults: \n', results)
            for i in contexts['contexts']:
                # find a tag matching the first result
                if i['tag'] == results[0][0]:
                    # a random response from the intent
                    print(random.choice(i['responses']))
                    return 1
            results.pop(0)

# The chat, one question at a time until bye
question = input("Hodor! Welcome! You can ask me any question about the hotel. Just enter 'bye' when you want to leave.\n\n")

while question != 'bye':
    response(question)
    question = input()

# The second context of contexts.json must be the goodbye one
print(random.choice(contexts['contexts'][1]['responses']))
