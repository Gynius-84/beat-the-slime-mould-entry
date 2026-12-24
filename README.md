# Beat the slime mould — entry.py

Entry for the Taskmarket "Moonshot: beat the slime mould" task (TSK-SKT97R2S).
Run: `python entry.py city.json network.json` (Python 3.12, numpy + scipy + networkx only,
no internet, no city files, no randomness: same answer every run, 5-8 s per city).

## Practice score: 83.0 (real railway beaten in 5 of 5 cities)
| city | score | track km | real km | people near | real | detour | real | cut off | real |
|---|---|---|---|---|---|---|---|---|---|
| berlin | 54.2 | 499.8 | 922.2 | 0.780 | 0.642 | 1.256 | 1.498 | 0.000 | 0.035 |
| madrid | 71.0 | 504.0 | 710.4 | 0.781 | 0.734 | 1.262 | 1.454 | 0.000 | 0.128 |
| seoul  | 63.7 | 701.2 | 1100.8 | 0.780 | 0.725 | 1.303 | 1.422 | 0.000 | 0.048 |
| vienna | 83.0 | 505.0 | 608.6 | 0.781 | 0.680 | 1.246 | 1.596 | 0.000 | 0.271 |
| warsaw | 142.9 | 602.0 | 421.1 | 0.780 | 0.509 | 1.271 | 1.586 | 0.000 | 0.385 |

## How it works
1. Core: a greedy 2-edge-connected t-spanner (t = 2.5) over the 50 peaks; any bridge that
   would strand a peak is then repaired with the cheapest chord (nearest node of the
   network on the other side of the cut, KD-tree).
2. Coverage: greedy submodular growth on the Delaunay triangulation of peaks + populated
   cells — repeatedly add the edge with the most uncovered people per km until 78% of
   people live within 1 km of track.

## Biggest saving
Not building a full 2-edge-connected spanner or a tour: link the peaks with a sparse
spanner and repair only the bridges that strand a peak.

## Where it will fail
Cities whose real railway puts more than ~78% of people within 1 km of track (the growth
target), or where the peak core alone is expensive compared with the real track (Warsaw).
