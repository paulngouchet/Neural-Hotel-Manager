# Deep Learning Chatbot acting as Hotel Manager


An hotel manager chatbot was built from scratch using Deep learning. The chatbot is retrieval based. The model is a feedforward neural network with 2 hidden layers
each layer with 8 neurons. The input is the question converted into a vector and the output is the index of the answer to the question in a predefined array.

## What is in the folder
| Path | What |
|---|---|
| `DeepLearning/model.py` | trains the network with the questions of `contexts.json` |
| `DeepLearning/response.py` | the chat in the terminal |
| `DeepLearning/contexts.example.json` | small example of questions and answers |
| `tests/` | test without training |

## Install
Python 3.12:
```
pip install -r requirements.txt
```

## Run
The questions and answers of the hotel are not in the repository. Start from the example and write yours:
```
cd DeepLearning
cp contexts.example.json contexts.json
python model.py
python response.py
```
`model.py` trains the network with 150000 passes on the questions, `TRAINING_STEPS=1000 python model.py` does less. The training was not run for this README, the rest was tried with 0 step.

In the chat, write `bye` to stop.

## Tests
```
pip install pytest
python -m pytest tests
```

## How it works
1. The words of all the questions make a list. Each word is reduced to its root, "rooms" becomes "room".
2. A question becomes a list of 0 and 1, one for each known word.
3. The network gives a score to each tag (greeting, price...). The scores add up to 1.
4. Above 0.5, a random answer of the best tag is printed. If not, the bot says that it did not understand.

## Known limits
- The order of the words is lost, and a new word is ignored.
- There is no test set, so nothing says how good it is on new questions.
- After a change in `contexts.json`, run `model.py` again.

## State
Project of 2017, not in use.
