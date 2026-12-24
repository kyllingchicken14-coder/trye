# Film recommender with alternating ridge regression

Predicts film ratings on MovieLens 100K by matrix factorisation. Each viewer and
film gets a short vector, and their dot product predicts the rating. With the film
vectors fixed, each viewer's update is a ridge problem, and vice versa.

## Run it

1. `pip install -r requirements.txt`
2. Download `ml-100k.zip` from https://grouplens.org/datasets/movielens/100k/ and
   unzip it so that `data/ml-100k/u1.base` exists. The data is not in this repository.
3. `python tiny_check.py`
4. `python run_movielens.py`

## Files

- `als.py`: the ridge update, objective and alternating loop
- `tiny_check.py`: checks against a hand calculation and a tiny table
- `run_movielens.py`: validation, test comparison and plots
- `results/`: output table and plots

## Method

- 10% of `u1.base` is held out to choose d from 2, 5, 10 and lambda from 1, 5, 10, 20.
- The chosen model is refitted on all of `u1.base` and scored on `u1.test`.
- Baseline: each film's training mean, or the overall training mean for unseen films.
- Pairs with an untrained viewer or film use the baseline prediction.

## Reference

Koren, Bell and Volinsky (2009), *Matrix Factorization Techniques for Recommender Systems*.
