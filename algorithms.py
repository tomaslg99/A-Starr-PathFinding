"""
algorithms.py — Implementaciones de A*, BFS y Dijkstra
Todos operan sobre un GridMap y devuelven resultados homogéneos.
"""

import heapq
import math
import time
from collections import deque
from grid import GridMap


# ── Heurísticas ─────────────────────────────────────────────

def heuristic_euclidean(a: tuple, b: tuple) -> float:
    """Distancia Euclidiana — admisible para 8 direcciones."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def heuristic_chebyshev(a: tuple, b: tuple) -> float:
    """Distancia Chebyshev — admisible para 8 direcciones."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def heuristic_manhattan(a: tuple, b: tuple) -> float:
    """Distancia Manhattan — solo válida para 4 direcciones."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


HEURISTICS = {
    "euclidean": heuristic_euclidean,
    "chebyshev": heuristic_chebyshev,
    "manhattan": heuristic_manhattan,
}

# Las 8 direcciones: (Δfila, Δcol, es_diagonal)
DIRECTIONS = [
    (-1,  0, False),  # arriba
    ( 1,  0, False),  # abajo
    ( 0, -1, False),  # izquierda
    ( 0,  1, False),  # derecha
    (-1, -1,  True),  # diagonal ↖
    (-1,  1,  True),  # diagonal ↗
    ( 1, -1,  True),  # diagonal ↙
    ( 1,  1,  True),  # diagonal ↘
]


def _make_result(path, g_score, explored, elapsed_ms, algo):
    """Construye el diccionario de resultado estándar."""
    if path is None:
        return {
            "found": False,
            "path": [],
            "cost": None,
            "steps": 0,
            "explored": explored,
            "explored_count": len(explored),
            "elapsed_ms": round(elapsed_ms, 3),
            "algorithm": algo,
        }
    goal = path[-1]
    return {
        "found": True,
        "path": path,
        "cost": round(g_score[goal], 4),
        "steps": len(path) - 1,
        "explored": explored,
        "explored_count": len(explored),
        "elapsed_ms": round(elapsed_ms, 3),
        "algorithm": algo,
    }


# ── A* ──────────────────────────────────────────────────────

def astar(
    gmap: GridMap,
    start: tuple,
    goal: tuple,
    heuristic_name: str = "euclidean",
) -> dict:
    """
    Algoritmo A* con soporte de 8 direcciones y costes de terreno.

    Estructura de datos:
    - open_heap: min-heap de (f, g, nodo) — prioriza menor coste estimado total
    - g_score: diccionario nodo → coste real desde inicio
    - came_from: diccionario nodo → padre para reconstruir el camino
    """
    h = HEURISTICS.get(heuristic_name, heuristic_euclidean)
    t0 = time.perf_counter()

    open_heap = []
    came_from = {}
    g_score = {start: 0.0}
    explored = []

    heapq.heappush(open_heap, (h(start, goal), 0.0, start))

    while open_heap:
        f, g, current = heapq.heappop(open_heap)

        # Entrada obsoleta (el nodo fue actualizado a menor g)
        if g > g_score.get(current, math.inf):
            continue

        explored.append(list(current))  # JSON-serializable

        if current == goal:
            path = _reconstruct(came_from, current)
            elapsed = (time.perf_counter() - t0) * 1000
            return _make_result(path, g_score, explored, elapsed, "A*")

        for dr, dc, diagonal in DIRECTIONS:
            nr, nc = current[0] + dr, current[1] + dc
            neighbor = (nr, nc)

            if not gmap.in_bounds(nr, nc) or gmap.is_blocked(nr, nc):
                continue

            move = gmap.move_cost(nr, nc, diagonal)
            new_g = g_score[current] + move

            if new_g < g_score.get(neighbor, math.inf):
                g_score[neighbor] = new_g
                came_from[neighbor] = current
                heapq.heappush(open_heap, (new_g + h(neighbor, goal), new_g, neighbor))

    elapsed = (time.perf_counter() - t0) * 1000
    return _make_result(None, {}, explored, elapsed, "A*")


# ── Dijkstra ─────────────────────────────────────────────────

def dijkstra(gmap: GridMap, start: tuple, goal: tuple) -> dict:
    """
    Dijkstra: como A* pero h(n) = 0 siempre.
    Óptimo pero explora más nodos sin guía heurística.
    """
    t0 = time.perf_counter()

    heap = [(0.0, start)]
    came_from = {}
    g_score = {start: 0.0}
    explored = []

    while heap:
        g, current = heapq.heappop(heap)

        if g > g_score.get(current, math.inf):
            continue

        explored.append(list(current))

        if current == goal:
            path = _reconstruct(came_from, current)
            elapsed = (time.perf_counter() - t0) * 1000
            return _make_result(path, g_score, explored, elapsed, "Dijkstra")

        for dr, dc, diagonal in DIRECTIONS:
            nr, nc = current[0] + dr, current[1] + dc
            neighbor = (nr, nc)

            if not gmap.in_bounds(nr, nc) or gmap.is_blocked(nr, nc):
                continue

            new_g = g_score[current] + gmap.move_cost(nr, nc, diagonal)

            if new_g < g_score.get(neighbor, math.inf):
                g_score[neighbor] = new_g
                came_from[neighbor] = current
                heapq.heappush(heap, (new_g, neighbor))

    elapsed = (time.perf_counter() - t0) * 1000
    return _make_result(None, {}, explored, elapsed, "Dijkstra")


# ── BFS ──────────────────────────────────────────────────────

def bfs(gmap: GridMap, start: tuple, goal: tuple) -> dict:
    """
    BFS: explora en anchura, sin costes ni heurística.
    Encuentra el camino con menos pasos, no el de menor coste.
    """
    t0 = time.perf_counter()

    queue = deque([(start, [start])])
    visited = {start}
    explored = []
    g_score = {start: 0.0}

    while queue:
        current, path = queue.popleft()
        explored.append(list(current))

        if current == goal:
            # Calcular coste real del camino hallado por BFS
            for i in range(1, len(path)):
                pr, pc = path[i - 1]
                cr, cc = path[i]
                diag = (abs(cr - pr) == 1 and abs(cc - pc) == 1)
                g_score[(cr, cc)] = g_score.get((pr, pc), 0.0) + gmap.move_cost(cr, cc, diag)

            path_lists = [list(p) for p in path]
            elapsed = (time.perf_counter() - t0) * 1000
            return _make_result(path, g_score, explored, elapsed, "BFS")

        for dr, dc, diagonal in DIRECTIONS:
            nr, nc = current[0] + dr, current[1] + dc
            neighbor = (nr, nc)

            if (
                gmap.in_bounds(nr, nc)
                and not gmap.is_blocked(nr, nc)
                and neighbor not in visited
            ):
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    elapsed = (time.perf_counter() - t0) * 1000
    return _make_result(None, {}, explored, elapsed, "BFS")


# ── Utilidades ───────────────────────────────────────────────

def _reconstruct(came_from: dict, current: tuple) -> list:
    """Reconstruye el camino desde el diccionario de padres."""
    path = []
    while current in came_from:
        path.append(list(current))
        current = came_from[current]
    path.append(list(current))
    return path[::-1]


def run_all(gmap: GridMap, start: tuple, goal: tuple, heuristic: str = "euclidean") -> dict:
    """Ejecuta los tres algoritmos y devuelve un resumen comparativo."""
    results = {
        "astar": astar(gmap, start, goal, heuristic),
        "dijkstra": dijkstra(gmap, start, goal),
        "bfs": bfs(gmap, start, goal),
    }
    return results
