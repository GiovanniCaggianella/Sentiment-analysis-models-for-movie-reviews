import time

from sklearn.svm import LinearSVC


def train_svm(x_train, y_train):
    model = LinearSVC(C=1.0, max_iter=10000, dual=True, random_state=42)
    start = time.time()
    model.fit(x_train, y_train)
    training_time = time.time() - start
    print(f"  SVM trained in {training_time:.3f} seconds")
    return model, training_time


def predict_svm(model, x_test):
    start = time.time()
    predictions = model.predict(x_test)
    prediction_time = time.time() - start
    return predictions, prediction_time
