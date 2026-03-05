"""
app.py — Servidor Flask (Backend API)
Expone endpoints REST para el frontend de navegación A*.
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import sys

# Asegurar que backend/ está en el path
sys.path.insert(0, os.path.dirname(__file__))

from grid import GridMap
from algorithms import astar, dijkstra, bfs, run_all, HEURISTICS

# ── Configuración de Flask ───────────────────────────────────

app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(__file__), "..", "frontend", "static"),
    template_folder=os.path.join(os.path.dirname(__file__), "..", "frontend", "templates"),
)
CORS(app)  # Permite peticiones desde el frontend en desarrollo

# Estado global del mapa (una sola instancia por servidor)
_current_map: GridMap | None = None


def get_map() -> GridMap:
    global _current_map
    if _current_map is None:
        _current_map = GridMap(15)
    return _current_map


# ── Servir frontend ──────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(
        os.path.join(os.path.dirname(__file__), "..", "frontend", "templates"),
        "index.html",
    )


# ── API: Mapa ────────────────────────────────────────────────

@app.route("/api/map", methods=["GET"])
def get_map_state():
    """Devuelve el estado actual del mapa."""
    return jsonify(get_map().to_dict())


@app.route("/api/map/create", methods=["POST"])
def create_map():
    """
    Crea un nuevo mapa vacío.
    Body: { "n": 15 }
    """
    global _current_map
    data = request.get_json()
    n = data.get("n", 15)

    try:
        _current_map = GridMap(int(n))
        return jsonify({"ok": True, "map": _current_map.to_dict()})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/map/cell", methods=["POST"])
def set_cell():
    """
    Establece el tipo de una celda.
    Body: { "row": 2, "col": 3, "type": 1 }
    """
    data = request.get_json()
    try:
        gmap = get_map()
        gmap.set_cell(int(data["row"]), int(data["col"]), int(data["type"]))
        return jsonify({"ok": True})
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/map/cells", methods=["POST"])
def set_cells_bulk():
    """
    Aplica múltiples celdas de una vez.
    Body: { "cells": [{"row":r,"col":c,"type":t}, ...] }
    """
    data = request.get_json()
    try:
        gmap = get_map()
        gmap.set_cells(data.get("cells", []))
        return jsonify({"ok": True, "map": gmap.to_dict()})
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/map/reset", methods=["POST"])
def reset_map():
    """Limpia el mapa manteniendo el tamaño."""
    get_map().reset()
    return jsonify({"ok": True, "map": get_map().to_dict()})


@app.route("/api/map/scenario/<int:scenario_id>", methods=["POST"])
def load_scenario(scenario_id: int):
    """
    Carga un escenario predefinido.
    IDs: 1=simple, 2=obstáculos, 3=costes variables
    """
    global _current_map
    try:
        _current_map = _build_scenario(scenario_id)
        return jsonify({"ok": True, "map": _current_map.to_dict()})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


# ── API: Algoritmos ──────────────────────────────────────────

@app.route("/api/solve", methods=["POST"])
def solve():
    """
    Ejecuta un algoritmo de pathfinding.
    Body: {
      "algorithm": "astar" | "dijkstra" | "bfs",
      "start": [row, col],
      "goal":  [row, col],
      "heuristic": "euclidean" | "chebyshev" | "manhattan"  (solo A*)
    }
    """
    data = request.get_json()

    try:
        gmap = get_map()
        start = tuple(data["start"])
        goal = tuple(data["goal"])
        algo = data.get("algorithm", "astar")
        heuristic = data.get("heuristic", "euclidean")

        # Validar posiciones
        gmap.validate_position(*start, "Inicio")
        gmap.validate_position(*goal, "Destino")

        if algo == "astar":
            result = astar(gmap, start, goal, heuristic)
        elif algo == "dijkstra":
            result = dijkstra(gmap, start, goal)
        elif algo == "bfs":
            result = bfs(gmap, start, goal)
        else:
            return jsonify({"ok": False, "error": f"Algoritmo desconocido: {algo}"}), 400

        return jsonify({"ok": True, "result": result})

    except (KeyError, TypeError) as e:
        return jsonify({"ok": False, "error": f"Parámetros inválidos: {e}"}), 400
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 422


@app.route("/api/compare", methods=["POST"])
def compare():
    """
    Ejecuta A*, Dijkstra y BFS y devuelve los tres resultados.
    Body: { "start": [r,c], "goal": [r,c], "heuristic": "euclidean" }
    """
    data = request.get_json()
    try:
        gmap = get_map()
        start = tuple(data["start"])
        goal = tuple(data["goal"])
        heuristic = data.get("heuristic", "euclidean")

        gmap.validate_position(*start, "Inicio")
        gmap.validate_position(*goal, "Destino")

        results = run_all(gmap, start, goal, heuristic)
        return jsonify({"ok": True, "results": results})

    except (KeyError, TypeError) as e:
        return jsonify({"ok": False, "error": f"Parámetros inválidos: {e}"}), 400
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 422


# ── Escenarios predefinidos ──────────────────────────────────

def _build_scenario(scenario_id: int) -> GridMap:
    if scenario_id == 1:
        # Mapa simple sin obstáculos
        return GridMap(12)

    elif scenario_id == 2:
        # Laberinto con muros y huecos
        n = 15
        gmap = GridMap(n)
        for r in range(n):
            if r != 3:  gmap.set_cell(r, 4, 1)
            if r != 8:  gmap.set_cell(r, 9, 1)
            if r != 12: gmap.set_cell(r, 12, 1)
        for c in range(3, 9):
            if c != 6: gmap.set_cell(7, c, 1)
        return gmap

    elif scenario_id == 3:
        # Zonas de coste variable
        n = 15
        gmap = GridMap(n)
        for i in range(6, 14):
            gmap.set_cell(i, i - 4, 3)   # autopista
        for r in range(5, 10):
            for c in range(5, 10):
                gmap.set_cell(r, c, 2)   # obras
        for r, c in [(2,2),(2,3),(3,2),(10,12),(11,12),(12,12)]:
            gmap.set_cell(r, c, 1)       # edificios
        return gmap

    else:
        raise ValueError(f"Escenario {scenario_id} no existe. Usa 1, 2 ó 3.")


# ── Arranque ─────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚗 Servidor A* Navigation arrancado en http://localhost:5000")
    app.run(debug=True, port=5000)
