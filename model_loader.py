import numpy as np
from tensorflow.keras.models import load_model

model = load_model('iris_model.keras')
class_names = ['setosa', 'versicolor', 'virginica']

def predict_iris(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float) -> str:
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]], dtype=float)
    prediction = model.predict(features, verbose=0)
    predicted_class = int(np.argmax(prediction, axis=1)[0])
    return class_names[predicted_class]