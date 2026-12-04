# Project 4: Maze Solver Using A* Search

## Problem Statement
Find and visualize the shortest path from a start cell (`S`) to a goal cell (`G`) in a 2D grid containing open paths (`.`) and obstacle walls (`#`), while handling unreachable goals gracefully.

## Approach & Algorithm
- **Grid Representation:** A 2D list of characters supports four-directional movement (up, down, left, right) across non-wall cells.
- **A* Search (`heapq`):** Prioritizes nodes by `f(n) = g(n) + h(n)`, where `g(n)` is the step cost from `S` and `h(n)` is the Manhattan distance `|r1 - r2| + |c1 - c2|` to `G`.
- **Visualization & Edge Cases:** Reconstructed shortest paths are drawn onto the grid with `*` markers. Built-in test cases demonstrate both solvable mazes and a blocked unsolvable maze.

## How to Run

```bash
cd 04-maze-solver-astar
python maze_solver.py
```

## Sample Output

```text
==========================================
       Maze Solver (A* Search)            
==========================================

=== Test Case 1: Solvable Maze (6x8) ===
Initial Maze:
S . # . . . . .
. # . # . # # #
. # . . . # . .
. # # # . # . #
. . . . . # . #
# # # # . . . G

Shortest path found! Length: 12 step(s)
Solved Maze ('*' marks optimal path):
S . # . . . . .
* # . # . # # #
* # . . . # . .
* # # # . # . #
* * * * * # . #
# # # # * * * G
...
=== Test Case 3: Unsolvable Blocked Maze (6x8) ===
Initial Maze:
S . . # . . . .
. # . # . # # .
. # . # . . . .
# # # # . # # #
. . . . . # . .
. . . # . . . G

Result: No path found! The goal 'G' is blocked or unreachable from 'S'.
```

## Demo Preview

![Maze Solver A* Demo](./demo.png)
