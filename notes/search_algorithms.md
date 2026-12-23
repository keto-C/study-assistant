# Search algorithms

Breadth-first search (BFS): expands the shallowest node first using a FIFO queue. It is complete, and it is optimal when every step has the same cost. Its main weakness is high memory use.

Depth-first search (DFS): expands the deepest node first using a stack. It needs little memory but can get lost in infinite paths and is not optimal.

A* search: expands the node with the lowest f(n) = g(n) + h(n), where g is the cost so far and h is the estimated cost to the goal. Tree search with A* is optimal when the heuristic h is admissible, meaning it never overestimates.
