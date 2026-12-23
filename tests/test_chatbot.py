# python -m pytest tests. TRAINING_STEPS=0: the network keeps its random weights, nothing is trained
import json
import os
import shutil
import subprocess
import sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'DeepLearning')


def test_build_save_and_chat(tmp_path):
    for name in ('model.py', 'response.py'): shutil.copy(os.path.join(root, name), tmp_path)
    shutil.copy(os.path.join(root, 'contexts.example.json'), tmp_path / 'contexts.json')
    env = {**os.environ, 'TRAINING_STEPS': '0'}
    run = lambda *a, **k: subprocess.run([sys.executable, *a], cwd=tmp_path, env=env, capture_output=True, text=True, **k)

    model = run('model.py')
    assert model.returncode == 0, model.stderr
    data = json.loads((tmp_path / 'training_data.json').read_text())
    assert data['classes'] == ['goodbye', 'greeting', 'price'] and 'room' in data['words'] and '?' not in data['words']

    chat = run('response.py', input='xyz\nbye\n')
    assert chat.returncode == 0, chat.stderr
    assert 'Sorry, i did not understand' in chat.stdout and 'Have a good day' in chat.stdout

    # A fake network, to see what is done with its scores
    code = '''
import numpy as np
import response as r
assert abs(sum(r.sess.run(r.predict_op, feed_dict={r.data_in: [r.bow("How much is a room?", r.words)]})[0]) - 1) < 1e-5
class Fake:
    def run(self, op, feed_dict): return [np.array(scores)]
r.sess = Fake()
scores = [0.1, 0.1, 0.8]
assert r.classify("price of the rooms") == [("price", 0.8)]
r.response("price of the rooms")
scores = [0.3, 0.3, 0.4]
assert r.classify("price of the rooms") == []
'''
    fake = run('-c', code)
    assert fake.returncode == 0, fake.stderr
    assert '100 dollars' in fake.stdout
