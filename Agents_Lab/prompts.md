# Prompts and decisions (Task 3)

## What I decided before prompting (DRAFT – edit to match what I really thought)

- Model the map as a grid, with four-direction moves and one unit of cost per move.
- Ask for the fewest moves, because the lab map has unit costs.
- Expect the path length to be around 18 to 22: the straight-line distance is 18 and the wall at column 6 of the top row forces a detour.
- Expect a search algorithm such as BFS. I was not sure whether the LLM would pick BFS, DFS or A*.


## Iterations

| Round | What happened |
|-------|---------------|
| 1 | `warehouse_agent.py` was generated and run. It worked: 20 moves, goal reached. |
| 2 | Tests were written. One test (`test_single_corridor_forces_route`) had a wrong expected value (3 moves instead of 4). The test was fixed, not the agent. |
| 3 | `scaling_experiment.py` was simplified (free-square count) after its first run. |

## What I expected vs what happened

| Expected | Result |
|----------|--------|
| Path length about 18–22 | 20 moves |
| BFS, DFS or A* | BFS |
| Working code on first try | Yes |
