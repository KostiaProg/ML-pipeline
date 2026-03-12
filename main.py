# add README and train model

import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import Ridge
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, mean_squared_error


# Get data
fraud_path = "D:/Code/Code/Languages/Python/AI_ML/Actual Projects/ML Pipeline/ML-pipeline/data/fraud.csv"
car_sales_path = "D:/Code/Code/Languages/Python/AI_ML/Actual Projects/ML Pipeline/ML-pipeline/data/car_sales.csv"
# 0 - no, 1 - mid (balanced_accuracy), 2 - strong (f1)
imbalance_level = 0

# step - keys are numerical columns and vals are steps to cut them to bins 
# momv - mean of missing values: dict with keys as strs (columns with missing values) and vals are columns to group by
# cat_num - keys are columns, vals are bool where false - categorical, true - numerical data
def process_dataset(data_path: str, predict: str, step: dict, momv: dict, cat_num: dict) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    grouped_df = df

    # group numeric vals
    for (col, st) in step: 
        bins = [i for i in range(df[col].min(), df[col].max(), st)]
        labels = [i for i in range(df[col].min(), df[col].max()-st, st)]
        grouped_df[col] = pd.to_numeric(pd.cut(df[col], bins=bins, labels=labels, right=True, include_lowest=True))

    # replace missing values
    for (col, group_cols) in momv:
        grouped = grouped_df.groupby([group_cols], as_index=False)[col]
        if cat_num[col]:
            avg = grouped.mean() # mean for numerical
        else:
            avg = grouped.agg(pd.Series.mode) # mode for categorical

        df[col] = df[col].fillna(avg)


    # if imbalanced - use SMOTE later
    if not cat_num[predict]:
        amount = df[predict].value_counts()
        proportion = amount.min() / amount.max()
        if proportion <= 0.2: # proportion of minority to majority
            imbalance_level = 2 if proportion <= 0.1 else 1

    # splitting
    x = df.drop(predict, axis=1)
    y = df[predict]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=67, stratify=y)

    # SMOTE
    if imbalance_level > 0:
        sm = SMOTE(random_state=67)
        x_train, y_train = sm.fit_resample(x_train, y_train)

    # return cat_num[predict] so we can pass the return of this def right into the find find_model
    return x_train, x_test, y_train, y_test, cat_num[predict]


# create pipelines pipelines with their hyperparams
def create_models(is_numerical: bool) -> list:
    if is_numerical:
        ridge = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge())
        ])
        ridge_params = {
            "model__alpha": [0.0, 0.01, 0.1, 1.0, 5.0, 10.0]
        }

        svr = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC())
        ])
        svr_params = {
            "model__kernel": ["linear", "rbf"],
            "model__C": [0.1, 1, 10],
            "model__epsilon": [0.01, 0.1, 0.5]
        }

        rfr = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor())
        ])
        rfr_params = {
            "model__n_estimators": [100, 250, 500, 1000],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__random_state": [64]
        }

        return [(ridge, ridge_params), (svr, svr_params), (rfr, rfr_params)] # put them in list for iteration
    
    else:
        logistic = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR())
        ])
        logistic_params = {
            "model__l1_ratio": [0.0, 0.5, 1.0],
            "model__C": [0.1, 1, 10],
            "model__random_state": [64]
        }

        svc = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression())
        ])
        svc_params = {
            "model__kernel": ["linear", "rbf"],
            "model__C": [0.1, 1, 10]
        }
    
        rfc = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier())
        ])
        rfc_params = {
            "model__n_estimators": [100, 250, 500, 1000],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__random_state": [64]
        }

        return [(logistic, logistic_params), (svc, svc_params), (rfc, rfc_params)]


# hyperparams - Dict where key is param to tune and val is list of choices
def tune_model_with_params(x, y, model_pipeline, hyperparams, metric):
    grid = GridSearchCV(
        estimator=model_pipeline,
        param_grid=hyperparams,
        cv=5,
        scoring=metric,
        n_jobs=1
    )
    grid.fit(x, y)

    return grid.best_estimator_

def model_evaluation(model_pipelines, is_numerical, x_train, x_test, y_train, y_test):
    if is_numerical:
        metric = "neg_mean_squared_error"
    else:
        if imbalance_level > 0:
            metric = "f1_micro" if imbalance_level == 2 else "balanced_accuracy"
        else:
            metric = "accruracy"

    best_model = None
    best_score = 0
    for model_pipeline in model_pipelines:
        model = tune_model_with_params(x_train, y_train, model_pipeline[0], model_pipeline[1], metric)

        y_pred = model.predict(x_test)
        if is_numerical:
            score = mean_squared_error(y_test, y_pred)
        else:
            if imbalance_level > 0:
                metric = f1_score(y_test, y_pred, average="micro") if imbalance_level == 2 else balanced_accuracy_score(y_test, y_pred)
            else:
                score = accuracy_score(y_test, y_pred)

        if score > best_score:
            best_model = model
            best_score = score

    return best_model, best_score

def find_model(x_train, x_test, y_train, y_test, is_numerical: bool):
    if is_numerical:
        return model_evaluation(create_models(is_numerical), is_numerical, x_train, x_test, y_train, y_test)
    else:
        return model_evaluation(create_models(is_numerical), is_numerical, x_train, x_test, y_train, y_test)