from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np
import os
import time

app = Flask(__name__)

# ===== DATASET =====
data = pd.read_csv('data.csv')
X = data[['area']]
y = data['price']

# ===== MODEL =====
model = LinearRegression()
model.fit(X, y)

# ===== HOME PAGE =====
@app.route('/')
def home():
    return render_template('home.html')

# ===== MAIN APP =====
@app.route('/app', methods=['GET', 'POST'])
def index():
    filename = None
    prediction = None

    if request.method == 'POST':
        form_type = request.form.get('type')

        # ===== LINE GRAPH =====
        if form_type == 'line':
            m = float(request.form.get('slope'))
            b = float(request.form.get('intercept'))

            x = np.linspace(-10, 10, 100)
            y_line = m * x + b

            plt.figure()
            plt.plot(x, y_line)

            filename = f"graph_{int(time.time())}.png"
            plt.savefig(f'static/{filename}')
            plt.close()

        # ===== ML PREDICTION =====
        elif form_type == 'ml':
            area = request.form.get('area')

            if area:
                area = float(area)
                prediction = model.predict([[area]])[0]

                plt.figure()
                plt.scatter(X, y)
                plt.plot(X, model.predict(X))

                filename = f"graph_{int(time.time())}.png"
                plt.savefig(f'static/{filename}')
                plt.close()

    return render_template('index.html', prediction=prediction, graph=filename)


# ===== RUN APP =====
if __name__ == '__main__':
    import os

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))