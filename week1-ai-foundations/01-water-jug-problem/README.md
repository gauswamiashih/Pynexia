# Project 1: Water Jug Problem (BFS)

## Problem Statement
Given two water jugs with fixed capacities (`cap1` and `cap2`) and no measurement markings, find a sequence of fill, empty, and pour operations to measure an exact `target` amount of water in either jug.

## Approach & Algorithm
- **State Representation:** Each state is modeled as a tuple `(jug1, jug2)` representing the liters currently in Jug 1 and Jug 2, starting from `(0, 0)`.
- **Valid Transitions:** From any state, up to 6 actions are generated: fill Jug 1, fill Jug 2, empty Jug 1, empty Jug 2, pour Jug 1 → Jug 2, and pour Jug 2 → Jug 1.
- **Search Strategy:** Breadth-First Search (`collections.deque`) explores states level-by-level while tracking visited states in a `set`, guaranteeing the shortest possible sequence of steps or reporting when no solution exists.

## How to Run

```bash
cd 01-water-jug-problem
python water_jug.py
```

## Sample Output

### Solvable Case (`cap1=4`, `cap2=3`, `target=2`)

```text
==========================================
   Water Jug Problem Solver (BFS Search)  
==========================================
Enter capacity of Jug 1 (liters): 4
Enter capacity of Jug 2 (liters): 3
Enter target amount (liters): 2

--- Water Jug Problem (Jug 1: 4L, Jug 2: 3L, Target: 2L) ---
Solution found in 4 step(s):

Step  0: Initial state                    -> State: (0, 0)
Step  1: Fill Jug 2 (3L)                  -> State: (0, 3)
Step  2: Pour 3L from Jug 2 -> Jug 1      -> State: (3, 0)
Step  3: Fill Jug 2 (3L)                  -> State: (3, 3)
Step  4: Pour 1L from Jug 2 -> Jug 1      -> State: (4, 2)
```

### Unsolvable Case (`cap1=4`, `cap2=6`, `target=3`)

```text
--- Water Jug Problem (Jug 1: 4L, Jug 2: 6L, Target: 3L) ---
No solution exists to measure 3L using 4L and 6L jugs.
```

## Demo Preview

![Water Jug Problem Demo](./demo.png)
