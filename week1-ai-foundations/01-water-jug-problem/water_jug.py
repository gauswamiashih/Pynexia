"""
Water Jug Problem Solver using Breadth-First Search (BFS).

Models the classic two-jug state-space search problem where each state is
represented as a tuple (jug1, jug2) denoting the current water levels in
Jug 1 and Jug 2. BFS guarantees finding the shortest sequence of actions
to measure the target quantity in either jug.
"""

from collections import deque
from typing import List, Optional, Tuple

State = Tuple[int, int]
Step = Tuple[str, State]


def get_next_states(state: State, cap1: int, cap2: int) -> List[Step]:
    """Generate all valid transitions (action_description, next_state) from a state."""
    jug1, jug2 = state
    transitions: List[Step] = []

    # 1. Fill Jug 1 completely
    if jug1 < cap1:
        transitions.append((f"Fill Jug 1 ({cap1}L)", (cap1, jug2)))

    # 2. Fill Jug 2 completely
    if jug2 < cap2:
        transitions.append((f"Fill Jug 2 ({cap2}L)", (jug1, cap2)))

    # 3. Empty Jug 1 completely
    if jug1 > 0:
        transitions.append(("Empty Jug 1", (0, jug2)))

    # 4. Empty Jug 2 completely
    if jug2 > 0:
        transitions.append(("Empty Jug 2", (jug1, 0)))

    # 5. Pour from Jug 1 into Jug 2 until Jug 1 is empty or Jug 2 is full
    if jug1 > 0 and jug2 < cap2:
        pour_amount = min(jug1, cap2 - jug2)
        transitions.append(
            (f"Pour {pour_amount}L from Jug 1 -> Jug 2", (jug1 - pour_amount, jug2 + pour_amount))
        )

    # 6. Pour from Jug 2 into Jug 1 until Jug 2 is empty or Jug 1 is full
    if jug2 > 0 and jug1 < cap1:
        pour_amount = min(jug2, cap1 - jug1)
        transitions.append(
            (f"Pour {pour_amount}L from Jug 2 -> Jug 1", (jug1 + pour_amount, jug2 - pour_amount))
        )

    return transitions


def solve_water_jug_bfs(cap1: int, cap2: int, target: int) -> Optional[List[Step]]:
    """
    Find the shortest sequence of actions to measure `target` liters in either jug.

    Returns a list of (action, state) pairs starting from the initial state (0, 0),
    or None if no solution exists.
    """
    if target < 0 or target > max(cap1, cap2):
        return None

    start_state: State = (0, 0)
    if target == 0:
        return [("Initial state (already at target)", start_state)]

    # Queue stores (current_state, path_of_steps_taken_so_far)
    queue: deque[Tuple[State, List[Step]]] = deque()
    queue.append((start_state, [("Initial state", start_state)]))
    visited = {start_state}

    while queue:
        current_state, path = queue.popleft()

        for action, next_state in get_next_states(current_state, cap1, cap2):
            if next_state in visited:
                continue

            new_path = path + [(action, next_state)]

            # Goal check: target achieved in either Jug 1 or Jug 2
            if next_state[0] == target or next_state[1] == target:
                return new_path

            visited.add(next_state)
            queue.append((next_state, new_path))

    return None


def print_solution(cap1: int, cap2: int, target: int, solution: Optional[List[Step]]) -> None:
    """Display the BFS search result in a clean, readable step-by-step format."""
    print(f"\n--- Water Jug Problem (Jug 1: {cap1}L, Jug 2: {cap2}L, Target: {target}L) ---")
    if solution is None:
        print(
            f"No solution exists to measure {target}L using {cap1}L and {cap2}L jugs."
        )
        return

    print(f"Solution found in {len(solution) - 1} step(s):\n")
    for idx, (action, state) in enumerate(solution):
        print(f"Step {idx:>2}: {action:<32} -> State: {state}")


def read_positive_int(prompt: str) -> int:
    """Prompt the user until a valid positive integer (> 0) is entered."""
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
            if value <= 0:
                print("Please enter a positive integer greater than 0.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter a whole number.")


def read_non_negative_int(prompt: str) -> int:
    """Prompt the user until a valid non-negative integer (>= 0) is entered."""
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
            if value < 0:
                print("Please enter a non-negative integer (0 or greater).")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter a whole number.")


def main() -> None:
    """Run the interactive CLI for the Water Jug Problem solver."""
    print("==========================================")
    print("   Water Jug Problem Solver (BFS Search)  ")
    print("==========================================")

    try:
        cap1 = read_positive_int("Enter capacity of Jug 1 (liters): ")
        cap2 = read_positive_int("Enter capacity of Jug 2 (liters): ")
        target = read_non_negative_int("Enter target amount (liters): ")
    except (EOFError, KeyboardInterrupt):
        print("\nInput cancelled. Exiting.")
        return

    solution = solve_water_jug_bfs(cap1, cap2, target)
    print_solution(cap1, cap2, target, solution)


if __name__ == "__main__":
    main()
