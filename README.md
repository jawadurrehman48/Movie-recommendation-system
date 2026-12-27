# Movie Recommendation System

Recommends five similar movies for any title in the TMDB 5000 dataset. It compares each movie's overview, genres, keywords, top cast and director.

## How it works

1. **Combine:** each movie's overview, genres, keywords, first three cast members and director become one set of tags.
2. **Clean:** words are reduced to their stems with NLTK's Porter stemmer.
3. **Vectorize:** the tags become word-count vectors with scikit-learn's `CountVectorizer` (5,000 words).
4. **Compare:** cosine similarity finds the five closest movies.

```python
recommend('Batman Begins')
```

The repository also includes two small experiments that predict a movie's revenue from its budget, popularity, runtime and votes.

## Files

| File | Contents |
|---|---|
| `Final Code.ipynb` | The recommendation system |
| `KNN.py` | Revenue prediction with K-nearest neighbors |
| `Neural Network.py` | Revenue prediction with a neural network |
| `tmdb_5000_movies.csv`, `tmdb_5000_credits.csv` | The dataset |

## Run it

You need Python 3.

```bash
git clone https://github.com/jawadurrehman48/Movie-recommendation-system.git
cd Movie-recommendation-system
pip install numpy pandas scikit-learn nltk matplotlib notebook
jupyter notebook "Final Code.ipynb"
```

Run all the cells, then call `recommend('Movie Title')` with a title from the dataset.

To run the revenue experiments:

```bash
python KNN.py
python "Neural Network.py"
```

## Built with

Python · pandas · NumPy · scikit-learn · NLTK · Matplotlib

## Author

[Jawad Ur Rehman](https://github.com/jawadurrehman48)
