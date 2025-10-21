import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error

print("------===[ TFIDF Vector Data ]===------")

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

ridge = Ridge(fit_intercept=True, alpha=0.001, max_iter=100, tol=0.05)
ridge.fit(X_train, y_train)
y_preds = y_scaler.inverse_transform(ridge.predict(X_test)).flatten()
y_test = np.log1p(test['price'])
mse = mean_squared_error(y_test, y_preds)
rmse = np.sqrt(mse)
print("Standard Ridge Regression:\nMSE:\t{}\nRMSE:\t{}".format(mse, rmse))

lasso = Lasso(fit_intercept=True, alpha=0.001, max_iter=100, tol=0.05)
lasso.fit(X_train, y_train)
y_preds = y_scaler.inverse_transform([lasso.predict(X_test)]).flatten()
y_test = np.log1p(test['price'])
mse = mean_squared_error(y_test, y_preds)
rmse = np.sqrt(mse)
print("Standard Lasso Regression:\nMSE:\t{}\nRMSE:\t{}".format(mse, rmse))