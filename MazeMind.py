"""
MazeMind - maze generation and pathfinding (AI-211, Fall 2026)
Run: pip install pygame, then python mazemind.py
"""

import heapq
import random
import time
from collections import deque

import pygame

WHITE = (240, 240, 240)
BLACK = (30, 30, 40)
BLUE = (150, 195, 255)
RED = (220, 40, 40)
GREEN = (30, 160, 70)
PURPLE = (140, 60, 200)
GRAY = (160, 160, 170)


# Maze generation

def make_maze(size):
    width = 2 * size + 1
    grid = [[1] * width for _ in range(width)]
    grid[1][1] = 0
    carved = [(1, 1)]
    stack = [(1, 1)]

    while stack:
        x, y = stack[-1]

        choices = []
        for dx, dy in [(0, -2), (0, 2), (-2, 0), (2, 0)]:
            nx, ny = x + dx, y + dy
            if 0 < nx < width and 0 < ny < width and grid[ny][nx] == 1:
                choices.append((nx, ny))

        if choices:
            nx, ny = random.choice(choices)
            wx, wy = (x + nx) // 2, (y + ny) // 2
            grid[wy][wx] = 0
            grid[ny][nx] = 0
            carved += [(wx, wy), (nx, ny)]
            stack.append((nx, ny))
        else:
            stack.pop()

    return grid, carved


# Search algorithms
# Each one returns (path, explored).

def neighbors(grid, cell):
    x, y = cell
    for nx, ny in [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]:
        if grid[ny][nx] == 0:  # outer border is all walls, so no range check
            yield (nx, ny)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def build_path(parent, goal):
    path = []
    cell = goal
    while cell is not None:
        path.append(cell)
        cell = parent[cell]
    return path[::-1]


def astar(grid, start, goal):
    parent = {start: None}
    g = {start: 0}
    h = manhattan(start, goal)
    frontier = [(h, h, start)]  # (f, h, cell), h breaks ties
    explored = []
    visited = set()

    while frontier:
        _, _, cell = heapq.heappop(frontier)
        if cell in visited:
            continue
        visited.add(cell)
        explored.append(cell)

        if cell == goal:
            return build_path(parent, goal), explored

        for nxt in neighbors(grid, cell):
            cost = g[cell] + 1
            if nxt not in g or cost < g[nxt]:
                g[nxt] = cost
                parent[nxt] = cell
                h = manhattan(nxt, goal)
                heapq.heappush(frontier, (cost + h, h, nxt))

    return [], explored


def bfs(grid, start, goal):
    parent = {start: None}
    frontier = deque([start])
    explored = []

    while frontier:
        cell = frontier.popleft()
        explored.append(cell)

        if cell == goal:
            return build_path(parent, goal), explored

        for nxt in neighbors(grid, cell):
            if nxt not in parent:
                parent[nxt] = cell
                frontier.append(nxt)

    return [], explored


def greedy(grid, start, goal):
    parent = {start: None}
    frontier = [(manhattan(start, goal), start)]
    explored = []

    while frontier:
        _, cell = heapq.heappop(frontier)
        explored.append(cell)

        if cell == goal:
            return build_path(parent, goal), explored

        for nxt in neighbors(grid, cell):
            if nxt not in parent:
                parent[nxt] = cell
                heapq.heappush(frontier, (manhattan(nxt, goal), nxt))

    return [], explored


ALGORITHMS = {"A*": astar, "BFS": bfs, "Greedy": greedy}


# Performance evaluation

def measure(name, grid):
    start = (1, 1)
    goal = (len(grid) - 2, len(grid) - 2)

    begin = time.perf_counter()
    for _ in range(3):  # average of 3 runs
        path, explored = ALGORITHMS[name](grid, start, goal)
    ms = (time.perf_counter() - begin) / 3 * 1000

    return {
        "path": path,
        "explored": explored,
        "ms": ms,
        "nodes": len(explored),
        "length": len(path) - 1,
    }


# Pygame interface

def main():
    pygame.init()
    screen = pygame.display.set_mode((1000, 700))
    pygame.display.set_caption("MazeMind")
    font = pygame.font.SysFont("consolas", 16)
    big_font = pygame.font.SysFont("consolas", 30, bold=True)
    clock = pygame.time.Clock()

    size = 20
    grid = []
    board = None
    cell_px = 0
    animation = deque()  # (cell, color) pairs still to be drawn
    results = {}

    def paint(cell, color):
        x, y = cell
        board.fill(color, (x * cell_px, y * cell_px, cell_px, cell_px))

    def clear_board():
        animation.clear()
        for y, row in enumerate(grid):
            for x, value in enumerate(row):
                paint((x, y), BLACK if value else WHITE)

    def new_maze():
        nonlocal grid, board, cell_px
        grid, carved = make_maze(size)
        cell_px = 660 // len(grid)
        board = pygame.Surface((cell_px * len(grid), cell_px * len(grid)))
        board.fill(BLACK)
        results.clear()
        animation.clear()
        animation.extend((cell, WHITE) for cell in carved)

    def write(text, x, y, color=WHITE, f=font):
        screen.blit(f.render(text, True, color), (x, y))

    new_maze()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type != pygame.KEYDOWN:
                continue

            key = event.key
            if key == pygame.K_ESCAPE:
                running = False
            elif key == pygame.K_SPACE:
                new_maze()
            elif key in (pygame.K_1, pygame.K_2, pygame.K_3):
                name = {pygame.K_1: "A*", pygame.K_2: "BFS", pygame.K_3: "Greedy"}[key]
                clear_board()
                results[name] = measure(name, grid)
                animation.extend((c, BLUE) for c in results[name]["explored"])
                animation.extend((c, RED) for c in results[name]["path"])
            elif key == pygame.K_c:
                clear_board()
                for name in ALGORITHMS:
                    results[name] = measure(name, grid)
            elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                size = min(size + 5, 60)
                new_maze()
            elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                size = max(size - 5, 5)
                new_maze()

        for _ in range(min(8, len(animation))):
            paint(*animation.popleft())

        screen.fill((20, 22, 30))
        screen.blit(board, (20, 20))

        end = (len(grid) - 2) * cell_px
        screen.fill(GREEN, (20 + cell_px, 20 + cell_px, cell_px, cell_px))
        screen.fill(PURPLE, (20 + end, 20 + end, cell_px, cell_px))

        write("MazeMind", 710, 20, f=big_font)
        write(f"Size:  {size} x {size}", 710, 75)

        write("Algorithm Nodes  Path     ms", 710, 175, GRAY)
        for i, name in enumerate(ALGORITHMS):
            row = f"{name:<9}"
            if name in results:
                r = results[name]
                row += f"{r['nodes']:>6}{r['length']:>6}{r['ms']:>7.2f}"
            write(row, 710, 200 + i * 25)

        help_lines = [
            "SPACE    new maze",
            "1 2 3    A* / BFS / Greedy",
            "C        compare all",
            "+ -      maze size",
            "ESC      quit",
        ]
        for i, line in enumerate(help_lines):
            write(line, 710, 320 + i * 24, GRAY)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
