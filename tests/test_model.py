
from preprocessing import load_data, preprocess_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

def test_preprocessing():
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert "air_quality" not in X_train.columns

def test_model_training():
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=100, random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)

    score = f1_score(
        y_test, predictions, average="macro"
    )

    assert score >= 0.60
