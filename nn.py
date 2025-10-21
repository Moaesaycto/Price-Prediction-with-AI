import pandas as pd
import numpy as np
import keras as ks
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

print("------===[ TFIDF Vector Data ]===------")

class NN():
    def fit(self, X_train, y_train):
        input_layer = ks.Input(shape=(X_train.shape[1],), dtype='float32', sparse=True)
        model_layers = ks.layers.Dense(192, activation='relu')(input_layer)
        model_layers = ks.layers.Dense(64, activation='relu')(model_layers)
        output_layer = ks.layers.Dense(1)(model_layers)
        model = ks.Model(inputs=input_layer, outputs=output_layer)
        model.compile(loss='mean_squared_error', optimizer=ks.optimizers.Adam(learning_rate=3e-3))
        for i in range(3): model.fit(x=X_train, y=y_train, batch_size=2**(11 + i), epochs=1, verbose=0)
        self.model = model
    
    def predict(self, X):
        return self.model.predict(X)[:, 0]

y_scaler = StandardScaler()
train, test = train_test_split(pd.read_csv('train10.csv'), test_size=0.2, random_state=42)
y_train = y_scaler.fit_transform(np.log1p(train['price'].values.reshape(-1, 1)))
for key in train.keys(): train[key] = train[key].fillna('')
for key in test.keys(): test[key] = test[key].fillna('')

vectoriser = make_union(
        make_pipeline(FunctionTransformer(lambda df: df['name']), TfidfVectorizer()),
        make_pipeline(FunctionTransformer(lambda df: df['category_name']), TfidfVectorizer()),
        make_pipeline(FunctionTransformer(lambda df: df['brand_name']), TfidfVectorizer()),
        make_pipeline(FunctionTransformer(lambda df: df['item_description']), TfidfVectorizer()),
        make_pipeline(FunctionTransformer(lambda df: df['shipping']), FunctionTransformer(lambda x: [[v] for v in x])),
        make_pipeline(FunctionTransformer(lambda df: df['item_condition_id']), FunctionTransformer(lambda x: [[v] for v in x]))
    )

X_train = vectoriser.fit_transform(train).astype(np.float32)
X_test = vectoriser.transform(test).astype(np.float32)

model = NN()
model.fit(X_train, y_train)

y_preds = y_scaler.inverse_transform(model.predict(X_test).reshape(-1, 1)).flatten()
y_test = np.log1p(test['price'].values.reshape(-1, 1))
mse = mean_squared_error(y_test, y_preds)
rmse = np.sqrt(mse)
print("NN:\nMSE:\t{}\nRMSE:\t{}".format(mse, rmse))
