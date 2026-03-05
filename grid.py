"""
grid.py — Modelo del mapa de navegación
Cuadrícula NxN con tipos de celda y costes diferenciados.
"""

import math


# Costes por tipo de celda
CELL_COST = {
    0: 1.0,    # libre
    1: None,   # bloqueada (no transitable)
    2: 3.0,    # zona lenta (obras)
    3: 0.5,    # zona rápida (autopista)
}

CELL_NAMES = {
    0: "libre",
    1: "bloqueada",
    2: "lenta",
    3: "rápida",
}


class GridMap:
    """
    Mapa de navegación como cuadrícula NxN.
    Tipos de celda:
      0 = libre       (coste 1)
      1 = bloqueada   (no transitable)
      2 = zona lenta  (coste 3)
      3 = zona rápida (coste 0.5)
    """

    MIN_SIZE = 5
    MAX_SIZE = 30

    def __init__(self, n: int):
        if not (self.MIN_SIZE <= n <= self.MAX_SIZE):
            raise ValueError(
                f"Tamaño debe estar entre {self.MIN_SIZE} y {self.MAX_SIZE}. Recibido: {n}"
            )
        self.n = n
        # Inicializar todas las celdas como libres (0)
        self.grid = [[0] * n for _ in range(n)]

    # ── Métodos de edición ──────────────────────────────────

    def set_cell(self, row: int, col: int, cell_type: int) -> None:
        """Asigna un tipo a una celda tras validar coordenadas y tipo."""
        self._validate_coords(row, col)
        if cell_type not in CELL_COST:
            raise ValueError(f"Tipo de celda inválido: {cell_type}. Usa 0, 1, 2 ó 3.")
        self.grid[row][col] = cell_type

    def set_cells(self, cells: list[dict]) -> None:
        """Aplica una lista de {'row': r, 'col': c, 'type': t}."""
        for cell in cells:
            self.set_cell(cell["row"], cell["col"], cell["type"])

    def reset(self) -> None:
        """Limpia todo el mapa a celdas libres."""
        self.grid = [[0] * self.n for _ in range(self.n)]

    # ── Consultas ───────────────────────────────────────────

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.n and 0 <= col < self.n

    def is_blocked(self, row: int, col: int) -> bool:
        return self.grid[row][col] == 1

    def cell_type(self, row: int, col: int) -> int:
        return self.grid[row][col]

    def move_cost(self, row: int, col: int, diagonal: bool = False) -> float:
        """
        Coste de entrar en (row, col).
        Si es movimiento diagonal, multiplica por √2 para reflejar
        la distancia real recorrida.
        """
        base = CELL_COST[self.grid[row][col]]
        if base is None:
            return math.inf
        return base * (math.sqrt(2) if diagonal else 1.0)

    def to_dict(self) -> dict:
        """Serializa el mapa a un diccionario JSON-friendly."""
        return {"n": self.n, "grid": self.grid}

    # ── Validación ──────────────────────────────────────────

    def validate_position(self, row: int, col: int, label: str = "Posición") -> None:
        """Lanza ValueError si la posición es inválida o bloqueada."""
        self._validate_coords(row, col)
        if self.is_blocked(row, col):
            raise ValueError(f"{label} ({row},{col}) está en una celda bloqueada.")

    def _validate_coords(self, row: int, col: int) -> None:
        if not self.in_bounds(row, col):
            raise ValueError(
                f"Coordenadas ({row},{col}) fuera del mapa {self.n}×{self.n}."
            )
