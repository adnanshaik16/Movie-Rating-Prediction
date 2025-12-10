import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import pickle
import os

print("✅ Step 1: Loading data...")
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

print("✅ Step 2: Merging and cleaning...")
movies = movies.merge(credits, on='title')
movies = movies[['movie_id', 'title', 'genres', 'overview', 'cast', 'crew', 'vote_average']]
movies.dropna(inplace=True)

# Helper functions
def extract_names(text):
    try:
        return [i['name'] for i in ast.literal_eval(text)]
    except:
        return []

def extract_director(text):
    try:
        crew = ast.literal_eval(text)
        for i in crew:
            if i['job'] == 'Director':
                return i['name']
    except:
        return ''
    return ''

# Apply transformations
movies['genres'] = movies['genres'].apply(extract_names)
movies['cast'] = movies['cast'].apply(lambda x: extract_names(x)[:3])
movies['crew'] = movies['crew'].apply(extract_director)
movies['overview'] = movies['overview'].apply(lambda x: x.split())
movies['tags'] = movies['overview'] + movies['genres'] + movies['cast'] + movies['crew'].apply(lambda x: [x])
movies['tags'] = movies['tags'].apply(lambda x: " ".join(x).lower())

print("✅ Step 3: Vectorizing text...")
cv = CountVectorizer(max_features=5000, stop_words='english')
X = cv.fit_transform(movies['tags']).toarray()
y = movies['vote_average']

print("✅ Step 4: Training model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Ensure model folder exists
os.makedirs("model", exist_ok=True)

print("✅ Step 5: Saving model and vectorizer...")
with open("model/movie_model.pkl", "wb") as f:
    pickle.dump(model, f)
    print("🎉 Model saved as model/movie_model.pkl")

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(cv, f)
    print("🎉 Vectorizer saved as model/vectorizer.pkl")

print("✅ All steps completed successfully.")
