import joblib

model = joblib.load('/Users/sonya/Downloads/JobMatching/model/matching-model.pkl')  # Random Forest
vectorizer = joblib.load('/Users/sonya/Downloads/JobMatching/model/tf-idfvectorizer.pkl')  # TF-IDF

print(type(model))        # <class 'sklearn.ensemble._forest.RandomForestClassifier'>
print(type(vectorizer))   # <class 'sklearn.feature_extraction.text.TfidfVectorizer'>

