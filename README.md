# Beat the slime mould — entry

`entry.py` designs a railway from where people live. Usage: `python entry.py city.json network.json`
(reads `people` and `peaks` only; deterministic; numpy/scipy/networkx only).

## Recipe

1. **Detour backbone** — start from the minimum spanning tree of the 50 peaks; repeatedly add the
   peak-to-peak link that cuts the mean detour the most per km, until mean detour <= 1.35.
2. **Cycle closing** — add the link that removes the most stranding bridge km per km until the
   cut-off share <= 0.02 (splitting bridges so no peak is stranded).
3. **Coverage spurs** — lazy-greedy: from any network node to a dense cell, best new people per km
   first, until people_near >= 0.76 (1 km radius, 20 samples per km, same as the scorer).
4. **Prune and polish** — drop any link whose removal still passes all three tests, shortcut
   degree-2 non-peak nodes, re-attach leaves to a nearer node, re-prune.

## Practice score (official `repo/score.py`)

| city   | score | track km | real km | people_near | real | detour | real | cut off | real |
|--------|------:|---------:|--------:|------------:|-----:|-------:|-----:|--------:|-----:|
| berlin |  46.5 |      429 |     922 | 0.760 | 0.642 | 1.288 | 1.498 | 0.020 | 0.035 |
| madrid |  61.6 |      438 |     710 | 0.760 | 0.734 | 1.288 | 1.454 | 0.019 | 0.128 |
| seoul  |  55.7 |      614 |    1101 | 0.760 | 0.725 | 1.349 | 1.422 | 0.010 | 0.048 |
| vienna |  70.1 |      427 |     609 | 0.760 | 0.680 | 1.327 | 1.596 | 0.015 | 0.271 |
| warsaw | 117.6 |      495 |     421 | 0.760 | 0.509 | 1.236 | 1.586 | 0.000 | 0.385 |

**SCORE 70.3** — real railway beaten in 5 of 5 cities (about 20-45 s per city here).
