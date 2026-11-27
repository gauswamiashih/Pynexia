"""
Maze Solver using the A* (A-Star) Search Algorithm.

Grid legend:
  'S' : Start position
  'G' : Goal position
  '.' : Open walkable cell
  '#' : Wall / obstacle
  '*' : Optimal shortest path found by A*
"""

import heapq
from typing import Dict, List, Optional, Tuple

Position = Tuple[int, int]
Grid = List[List[str]]

# Four-directional movement (up, down, left, right)
DIRECTIONS: Tuple[Position, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def parse_maze(maze_lines: List[str]) -> Grid:
    """Convert a list of maze strings into a mutable 2D grid of characters."""
    return [list(row) for row in maze_lines]


def find_marker(grid: Grid, marker: str) -> Optional[Position]:
    """Locate the (row, col) coordinates of a marker ('S' or 'G') in the grid."""
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell == marker:
                return (r, c)
    return None


def manhattan_distance(a: Position, b: Position) -> int:
    """Compute the Manhattan distance heuristic h(n) = |r1 - r2| + |c1 - c2|."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def get_neighbors(grid: Grid, pos: Position) -> List[Position]:
    """Return valid walkable neighbor coordinates inside grid bounds."""
    rows, cols = len(grid), len(grid[0])
    neighbors: List[Position] = []

    for dr, dc in DIRECTIONS:
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#":
            neighbors.append((nr, nc))

    return neighbors


def reconstruct_path(came_from: Dict[Position, Position], start: Position, goal: Position) -> List[Position]:
    """Backtrack from goal to start using parent pointers to build the shortest path."""
    path: List[Position] = [goal]
    current = goal
    while current != start:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar_search(grid: Grid) -> Optional[List[Position]]:
    """
    Run A* search from 'S' to 'G' using Manhattan distance.

    Returns the shortest path as a list of (row, col) coordinates from 'S' to 'G',
    or None if no valid path exists.
    """
    start = find_marker(grid, "S")
    goal = find_marker(grid, "G")
    if start is None or goal is None:
        return None

    # Min-heap items: (f_score, g_score, position)
    open_heap: List[Tuple[int, int, Position]] = []
    heapq.heappush(open_heap, (manhattan_distance(start, goal), 0, start))

    came_from: Dict[Position, Position] = {}
    g_score: Dict[Position, int] = {start: 0}
    closed_set = set()

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue
        if current == goal:
            return reconstruct_path(came_from, start, goal)

        closed_set.add(current)

        for neighbor in get_neighbors(grid, current):
            if neighbor in closed_set:
                continue

            tentative_g = current_g + 1
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + manhattan_distance(neighbor, goal)
                heapq.heappush(open_heap, (f_score, tentative_g, neighbor))

    return None


def format_grid(grid: Grid, path: Optional[List[Position]] = None) -> str:
    """Return a string representation of the maze, optionally overlaying `*` on path cells."""
    display = [row[:] for row in grid]
    if path:
        for r, c in path:
            if display[r][c] not in ("S", "G"):
                display[r][c] = "*"
    return "\n".join(" ".join(row) for row in display)


def run_maze_case(title: str, maze_lines: List[str]) -> None:
    """Solve and display a single maze test case."""
    print(f"=== {title} ===")
    grid = parse_maze(maze_lines)

    print("Initial Maze:")
    print(format_grid(grid))

    path = astar_search(grid)
    if path is None:
        print("\nResult: No path found! The goal 'G' is blocked or unreachable from 'S'.\n")
        return

    print(f"\nShortest path found! Length: {len(path) - 1} step(s)")
    print("Solved Maze ('*' marks optimal path):")
    print(format_grid(grid, path))
    print()


def main() -> None:
    """Run built-in solvable and unsolvable test mazes."""
    print("==========================================")
    print("       Maze Solver (A* Search)            ")
    print("==========================================\n")

    solvable_maze_small = [
        "S.#.....",
        ".#.#.###",
        ".#...#..",
        ".###.#.#",
        ".....#.#",
        "####...G",
    ]

    solvable_maze_detour = [
        "S....#....",
        "###.##.##.",
        "..#....#..",
        ".####.##.#",
        "....#....#",
        ".##.####.#",
        ".#.......G",
    ]

    unsolvable_maze = [
        "S..#....",
        ".#.#.##.",
        ".#.#....",
        "####.###",
        ".....#..",
        "...#...G",
    ]

    run_maze_case("Test Case 1: Solvable Maze (6x8)", solvable_maze_small)
    run_maze_case("Test Case 2: Solvable Maze with Detours (7x10)", solvable_maze_detour)
    run_maze_case("Test Case 3: Unsolvable Blocked Maze (6x8)", unsolvable_maze)


if __name__ == "__main__":
    main()
