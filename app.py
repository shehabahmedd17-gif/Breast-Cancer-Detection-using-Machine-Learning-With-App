# from flask import Flask, render_template, request
# import numpy as np
# import pickle

# # load model + scaler
# model = pickle.load(open('models/model.pkl', 'rb'))
# scaler = pickle.load(open('models/scaler.pkl', 'rb'))

# app = Flask(__name__)

# @app.route('/')
# def home():
#     return render_template('index.html')


# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         features = [float(x) for x in request.form.values()]
#         np_features = np.array(features).reshape(1, -1)

#         pred = model.predict(np_features)[0]
#         prob = model.predict_proba(np_features)[0][1]

#         if pred == 1:
#             message = f"Cancerous  (Prob: {prob:.2f})"
#         else:
#             message = f"Not Cancerous  (Prob: {prob:.2f})"

#         return render_template('index.html', message=message)

#     except Exception as e:
#         return render_template('index.html', message="Error in input ")

# if __name__ == '__main__':
#     app.run(debug=True)
from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import pickle

# loading model
model = pickle.load(open('models/model.pkl', 'rb'))

# flask app
app = Flask(__name__)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    features = request.form['feature']
    features = features.split(',')
    np_features = np.asarray(features, dtype=np.float32)

    # prediction
    pred = model.predict(np_features.reshape(1, -1))
    message = ['Cancrouse' if pred[0] == 1 else 'Not Cancrouse']
    # print(message[0])
    return render_template('index.html', message=message)


if __name__ == '__main__':
    app.run(debug=True)