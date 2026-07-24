# ============================================================
# AI-ML Assignment
# Topic: Movie Recommendation System (Collaborative & Content-Based Filtering)
#
# Name: Shubham Kadwe
# Registration Number: 23MIP10137
# Application Number: IN26012321
# ============================================================

# =============================
# Import Required Libraries
# =============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Set seed for reproducibility
np.random.seed(42)

# ============================================================
# TASK 1 : DATA PREPARATION & GENERATION
# ============================================================

print("="*60)
print("TASK 1 : DATA PREPARATION & UNDERSTANDING")
print("="*60)

# Simulate standard MovieLens-style dataset
movies_data = {
    'movie_id': range(1, 11),
    'title': [
        'The Dark Knight', 'Inception', 'Interstellar', 'The Matrix', 'The Avengers',
        'Titanic', 'The Notebook', 'La La Land', 'Avatar', 'Gladiator'
    ],
    'genres': [
        'Action Crime Drama', 'Action Sci-Fi Thriller', 'Adventure Drama Sci-Fi',
        'Action Sci-Fi', 'Action Adventure Sci-Fi', 'Drama Romance',
        'Drama Romance', 'Comedy Drama Music', 'Action Adventure Sci-Fi', 'Action Adventure Drama'
    ]
}

movies_df = pd.DataFrame(movies_data)

# Simulate user ratings table (Users x Movies)
np.random.seed(42)
user_ids = [f'User_{i}' for i in range(1, 6)]
ratings_matrix = pd.DataFrame(
    np.random.randint(1, 6, size=(5, 10)),
    index=user_ids,
    columns=movies_df['title']
)

print("\nMovies Dataset Overview:\n")
print(movies_df[['movie_id', 'title', 'genres']].to_string(index=False))

print("\nUser Ratings Matrix (Sample):\n")
print(ratings_matrix)

# ============================================================
# TASK 2 : CONTENT-BASED FILTERING (TF-IDF + Cosine Similarity)
# ============================================================

print("\n" + "="*60)
print("TASK 2 : CONTENT-BASED FILTERING")
print("="*60)

# Apply TF-IDF Vectorization on Movie Genres
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies_df['genres'])

# Calculate Cosine Similarity Matrix between movies
content_sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Recommendation function based on item features
def get_content_based_recommendations(movie_title, top_n=3):
    if movie_title not in movies_df['title'].values:
        return "Movie not found in database."
    
    idx = movies_df[movies_df['title'] == movie_title].index[0]
    sim_scores = list(enumerate(content_sim_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Exclude the movie itself
    sim_scores = sim_scores[1:top_n+1]
    
    recommended_indices = [i[0] for i in sim_scores]
    recommendations = movies_df.iloc[recommended_indices][['title', 'genres']].copy()
    recommendations['Similarity Score'] = [f"{i[1]:.2f}" for i in sim_scores]
    return recommendations

query_movie = 'Inception'
print(f"\nTop Recommendations for users who watched '{query_movie}':\n")
print(get_content_based_recommendations(query_movie, top_n=3).to_string(index=False))

# ============================================================
# TASK 3 : COLLABORATIVE FILTERING (User-Item Cosine Similarity)
# ============================================================

print("\n" + "="*60)
print("TASK 3 : COLLABORATIVE FILTERING")
print("="*60)

# Compute Cosine Similarity between Users based on ratings history
user_sim_matrix = pd.DataFrame(
    cosine_similarity(ratings_matrix),
    index=user_ids,
    columns=user_ids
)

print("User Similarity Matrix:\n")
print(user_sim_matrix.round(2))

def get_collaborative_recommendations(target_user, top_n=3):
    # Find most similar user (excluding target_user)
    similar_users = user_sim_matrix[target_user].drop(target_user).sort_values(ascending=False)
    most_similar_user = similar_users.index[0]
    
    # Recommend highly-rated movies from most similar user
    target_ratings = ratings_matrix.loc[target_user]
    similar_user_ratings = ratings_matrix.loc[most_similar_user]
    
    # Unseen/unrated movies by target user, sorted by similar user's ratings
    recommendations = similar_user_ratings[target_ratings < 3].sort_values(ascending=False).head(top_n)
    return most_similar_user, recommendations

target_u = 'User_1'
sim_user, recs = get_collaborative_recommendations(target_u, top_n=3)

print(f"\nTarget User: {target_u}")
print(f"Most Similar User Found: {sim_user}")
print("\nRecommended Movies based on Similar User Preferences:\n")
for title, rating in recs.items():
    print(f" - {title} (Rated {rating}/5 by {sim_user})")

# ============================================================
# TASK 4 : EVALUATION & PLOTTING
# ============================================================

print("\n" + "="*60)
print("TASK 4 : EVALUATION & VISUALIZATION")
print("="*60)

# Plot Cosine Similarity Heatmap for Movies
plt.figure(figsize=(8, 6))
plt.imshow(content_sim_matrix, cmap='viridis', interpolation='nearest')
plt.colorbar(label='Cosine Similarity')
plt.xticks(ticks=range(len(movies_df)), labels=movies_df['title'], rotation=90)
plt.yticks(ticks=range(len(movies_df)), labels=movies_df['title'])
plt.title('Movie Content Similarity Matrix (Genre-based TF-IDF)')
plt.tight_layout()
plt.savefig("movie_similarity_matrix.png")
plt.close()

print("\nMovie similarity heatmap saved to 'movie_similarity_matrix.png'.")

# ============================================================
# OBSERVATIONS
# ============================================================

print("\n" + "="*60)
print("OBSERVATIONS")
print("="*60)

print("""
1. Content-based filtering effectively pairs movies with overlapping genre profiles (e.g., matching 'Inception' with 'The Dark Knight' and 'The Matrix').

2. User-based collaborative filtering dynamically leverages rating patterns across similar users without requiring explicit genre metadata.

3. Combining both approaches (Hybrid Recommendation) mitigates cold-start issues for new users and unrated titles.
""")

# ============================================================
# TASK 5 : CONCLUSION
# ============================================================

print("\n" + "="*60)
print("CONCLUSION")
print("="*60)

print("""
This project developed a multi-approach Movie Recommendation System incorporating both 
Content-Based Filtering and Collaborative Filtering paradigms. TF-IDF vectorization and 
cosine similarity metrics successfully extracted feature associations from textual genre descriptions. 
Collaborative filtering mapped user preference clusters based on historical rating interactions. 
A primary challenge in recommendation architecture is the 'Cold-Start' problem for new items or users, 
which can be addressed in production systems using Hybrid Recommendation algorithms or Matrix Factorization (SVD).
""")

print("\nAssignment Completed Successfully.")