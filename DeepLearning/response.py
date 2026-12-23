# things we need for NLP
import os
import numpy as np
# Must be set before the import of tensorflow to hide its messages
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
# This code is for tensorflow 1, this gives the same functions with tensorflow 2
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import random
# import our chat-bot contexts file
import json
from nltk.stem.lancaster import LancasterStemmer
from nltk.tokenize import NLTKWordTokenizer

stemmer = LancasterStemmer()
tokenizer = NLTKWordTokenizer() # the same as in model.py
# restore all of our data structures
with open("training_data.json") as data_file:
    data = json.load( data_file )
words = data['words']
classes = data['classes']
# things we need for Tensorflow

with open("contexts.json") as json_data:
    contexts = json.load(json_data)

sess = tf.InteractiveSession()
new_saver = tf.train.import_meta_graph("saved_chatbot.ckpt.meta")
new_saver.restore(sess, "saved_chatbot.ckpt")
data_in = sess.graph.get_tensor_by_name("input:0")
predict_op = sess.graph.get_tensor_by_name("output:0")

#print('checkpoint')
def clean_up_sentence(sentence):
    # tokenize the pattern
    sentence_words = tokenizer.tokenize(sentence)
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

# The scores add up to 1. Above 0.5 a tag is more likely than all the others together
ERROR_THRESHOLD = 0.5
def classify(sentence):
    # generate probabilities from the model
    #results = model.predict([bow(sentence, words)])[0]
    bag = bow(sentence, words)
    # No known word, the network would answer anyway
    if not bag.any():
        return []
    results = sess.run(predict_op, feed_dict= {data_in:[bag]})[0]
    # filter out predictions below a threshold
    results = [[i,r] for i,r in enumerate(results) if r>ERROR_THRESHOLD]
    # sort by strength of probability
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    
    for r in results:
        return_list.append((classes[r[0]], r[1]))
    # return tuple of intent and probability
    return return_list

def response(sentence, userID='123', show_details=False):
    results = classify(sentence)
    
    if show_details:
        print(results)
    # if we have a classification then find the matching intent tag
    if results:
        # loop as long as there are matches to process
        while results:
            #print('\nresults: \n', results)
            for i in contexts['contexts']:
                # find a tag matching the first result
                if i['tag'] == results[0][0]:
                    # a random response from the intent
                    print(random.choice(i['responses']))
                    return 1
            results.pop(0)

    # No tag was good enough, the bot was printing nothing
    print("Sorry, i did not understand. Can you ask it in another way?")

if __name__ == '__main__':
    question = input("Hodor! Welcome! You can ask me any question about the hotel. Just enter 'bye' when you want to leave.\n\n")

    while question != 'bye':
        response(question)
        question = input()

    # The tag goodbye can be anywhere in the file
    goodbye = [i for i in contexts['contexts'] if i['tag'] == 'goodbye']
    print(random.choice(goodbye[0]['responses']) if goodbye else "Bye!")
