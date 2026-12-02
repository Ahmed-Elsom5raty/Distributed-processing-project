# Distributed Processing Project: K-Means

## Setup (Windows)
```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run tests
```
.venv\Scripts\python -m pytest
```

## Structure
- `kmeans/data.py`: generate or load data, pick initial centers
- `kmeans/core.py`: shared K-Means math and main loop
- `kmeans/sequential.py`: sequential mode

## Adding a new mode
Write a `map_fn(X, chunks, centers)` that calls
`run_task(i, X[s:e], centers)` for each chunk and returns
the results in chunk order, then pass it to `run_kmeans`.