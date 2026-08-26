import time

from sklearn.naive_bayes import MultinomialNB


def train_naive_bayes(x_train, y_train):
    model = MultinomialNB()
    start = time.time()
    model.fit(x_train, y_train)
    training_time = time.time() - start
    print(f"  Naive Bayes trained in {training_time:.3f} seconds")
    return model, training_time


def predict_naive_bayes(model, x_test):
    start = time.time()
    predictions = model.predict(x_test)
    prediction_time = time.time() - start
    return predictions, prediction_time
