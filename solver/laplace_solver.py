"""
laplace_solver.py
-----------------
Servicio matemático puro para resolver EDOs de primer y segundo orden
mediante la Transformada de Laplace usando SymPy.

Módulo independiente de Django — sin efectos secundarios ni estado global mutable.
"""

import io
import re
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")           # backend sin GUI, obligatorio en servidor
import matplotlib.pyplot as plt

from sympy import (
    symbols, Function, laplace_transform, inverse_laplace_transform,
    Eq, solve, apart, simplify, latex, exp, sin, cos,
)
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, implicit_multiplication_application,
)


# ── Símbolos globales ─────────────────────────────────────────────────────────
t, s = symbols("t s", real=True, positive=True)
Y    = symbols("Y")       # incógnita algebraica Y(s)


# ── Parser de expresiones del lado derecho ────────────────────────────────────

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)

_LOCAL_DICT = {"t": t, "s": s, "exp": exp, "sin": sin, "cos": cos, "e": exp}


def _parse_rhs(expr_str: str):
    """Convierte una cadena como 'exp(t)' o 'sin(2*t)' en expresión SymPy."""
    # Normalizar notación alternativa: e^t → exp(t), e^(2t) → exp(2t)
    expr_str = re.sub(r'\be\^\(([^)]+)\)', r'exp(\1)', expr_str.strip())
    expr_str = re.sub(r'\be\^t\b', 'exp(t)', expr_str)
    return parse_expr(expr_str or "0", local_dict=_LOCAL_DICT,
                      transformations=_TRANSFORMATIONS)


# ── Parser de ecuaciones en texto natural ────────────────────────────────────

def parse_ode_string(eq_str: str) -> dict:
    """
    Convierte una ecuación escrita en texto natural en el dict de coeficientes
    que espera LaplaceSolver.solve().

    Ejemplos válidos:
        "y' + 2y = 0"
        "y'' + 3y' + 2y = 0"
        "y' - y = exp(t)"
        "2y'' - 3y' + y = sin(t)"
        "y'' + y = sin(t)"

    Retorna:
        {
          "order": 1 | 2,
          "coefficients": { ... },   # según orden
        }

    Lanza ValueError con mensaje descriptivo si la ecuación es inválida.
    """
    if "=" not in eq_str:
        raise ValueError("La ecuación debe contener '='. Ejemplo: y' + 2y = 0")

    idx     = eq_str.index("=")
    lhs_raw = eq_str[:idx]
    rhs_raw = eq_str[idx + 1:].strip() or "0"

    # Eliminar espacios del LHS para simplificar la regex
    lhs = lhs_raw.replace(" ", "")

    if not lhs:
        raise ValueError("El lado izquierdo de la ecuación está vacío.")

    has_second = "y''" in lhs
    has_first  = "y'"  in lhs

    if not has_first and not has_second:
        raise ValueError(
            "La ecuación debe contener al menos y' (1.er orden) o y'' (2.º orden)."
        )

    order = 2 if has_second else 1

    # Asegurar signo explícito al inicio para que la regex funcione siempre
    if lhs[0] not in "+-":
        lhs = "+" + lhs

    def _coef(pattern: str) -> float:
        """Extrae el coeficiente numérico de un término usando la regex dada."""
        m = re.search(pattern, lhs)
        if m is None:
            return 0.0
        g = m.group(1)
        if g in ("+", ""):
            return 1.0
        if g == "-":
            return -1.0
        try:
            return float(g)
        except ValueError:
            return 1.0

    # Patrones:
    #   y''        →  ([+-]?\d*\.?\d*)y''
    #   y' (no y'')→  ([+-]?\d*\.?\d*)y'(?!')
    #   y  (no y') →  ([+-]?\d*\.?\d*)y(?!')
    if order == 2:
        return {
            "order": 2,
            "coefficients": {
                "y_double_prime": _coef(r"([+-]?\d*\.?\d*)y''"),
                "y_prime":        _coef(r"([+-]?\d*\.?\d*)y'(?!')"),
                "y":              _coef(r"([+-]?\d*\.?\d*)y(?!')"),
                "rhs":            rhs_raw,
            },
        }
    else:
        return {
            "order": 1,
            "coefficients": {
                "y_prime": _coef(r"([+-]?\d*\.?\d*)y'"),
                "y":       _coef(r"([+-]?\d*\.?\d*)y(?!')"),
                "rhs":     rhs_raw,
            },
        }


# ── Clase principal ───────────────────────────────────────────────────────────

class LaplaceSolver:
    """
    Resuelve EDOs de 1.º y 2.º orden con condiciones iniciales usando
    la Transformada de Laplace.
    """

    def solve(self, order: int, coefficients: dict,
              initial_conditions: dict) -> dict:
        """
        Parámetros
        ----------
        order              : 1 o 2
        coefficients       : {"y_prime": a, "y": b, "rhs": "expr"}  (orden 1)
                             {"y_double_prime": a, "y_prime": b, "y": c, "rhs": "expr"}  (orden 2)
        initial_conditions : {"y0": v}  (orden 1)
                             {"y0": v, "y_prime0": v}  (orden 2)

        Retorna
        -------
        dict con claves:
            laplace_equation, Y_s_expr, y_t_expr, y_t_str,
            plot_base64, plot_points
        """
        if order not in (1, 2):
            raise ValueError("El orden debe ser 1 o 2.")

        y0       = float(initial_conditions.get("y0", 0))
        y_prime0 = float(initial_conditions.get("y_prime0", 0))
        rhs_expr = _parse_rhs(str(coefficients.get("rhs", "0")))

        if order == 1:
            return self._order1(coefficients, y0, rhs_expr)
        return self._order2(coefficients, y0, y_prime0, rhs_expr)

    # ── Orden 1: a·y' + b·y = f(t) ──────────────────────────────────

    def _order1(self, coeff, y0, rhs_expr):
        a = float(coeff.get("y_prime", 1))
        b = float(coeff.get("y", 0))

        # L{y'} = sY − y0  →  a(sY − y0) + bY = F(s)
        F_s = laplace_transform(rhs_expr, t, s, noconds=True)
        eq  = Eq(a * (s * Y - y0) + b * Y, F_s)

        Y_sol = solve(eq, Y)[0]
        Y_sol = apart(Y_sol, s)

        y_t = simplify(inverse_laplace_transform(Y_sol, s, t))
        return self._pack(eq, Y_sol, y_t)

    # ── Orden 2: a·y'' + b·y' + c·y = f(t) ─────────────────────────

    def _order2(self, coeff, y0, y_prime0, rhs_expr):
        a = float(coeff.get("y_double_prime", 1))
        b = float(coeff.get("y_prime", 0))
        c = float(coeff.get("y", 0))

        # L{y''} = s²Y − s·y0 − y'0
        # L{y'}  = sY  − y0
        F_s = laplace_transform(rhs_expr, t, s, noconds=True)
        eq  = Eq(
            a * (s**2 * Y - s * y0 - y_prime0)
            + b * (s * Y - y0)
            + c * Y,
            F_s,
        )

        Y_sol = solve(eq, Y)[0]
        Y_sol = apart(Y_sol, s)

        y_t = simplify(inverse_laplace_transform(Y_sol, s, t))
        return self._pack(eq, Y_sol, y_t)

    # ── Empaquetado de resultados ────────────────────────────────────

    def _pack(self, laplace_eq, Y_sol, y_t) -> dict:
        b64, pts = self._plot(y_t)
        return {
            "laplace_equation": latex(laplace_eq),
            "Y_s_expr":         latex(Y_sol),
            "y_t_expr":         latex(y_t),
            "y_t_str":          str(y_t),
            "plot_base64":      b64,
            "plot_points":      pts,
        }

    # ── Gráfica ──────────────────────────────────────────────────────

    def _plot(self, y_t_sympy) -> tuple[str, dict]:
        from sympy import lambdify

        y_func = lambdify(t, y_t_sympy, modules=["numpy"])
        x_vals = np.linspace(0, 10, 600)

        try:
            y_vals = np.asarray(y_func(x_vals), dtype=float)
            y_vals = np.where(np.isfinite(y_vals), y_vals, np.nan)
        except Exception:
            y_vals = np.full_like(x_vals, np.nan)

        # Recortar rango vertical para evitar gráficas desbordadas
        finite = y_vals[np.isfinite(y_vals)]
        if finite.size > 0:
            vmin, vmax = finite.min(), finite.max()
            margin     = max((vmax - vmin) * 0.15, 0.5)
            ylim       = (vmin - margin, vmax + margin)
        else:
            ylim = (-1, 1)

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(x_vals, y_vals, color="#4F46E5", linewidth=2.2, label="y(t)")
        ax.axhline(0, color="#94A3B8", linewidth=0.8, linestyle="--")
        ax.set_xlabel("t", fontsize=12)
        ax.set_ylabel("y(t)", fontsize=12)
        ax.set_title("Solución y(t)", fontsize=13, fontweight="bold")
        ax.set_ylim(ylim)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=11)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")

        mask = np.isfinite(y_vals)
        return b64, {"x": x_vals[mask].tolist(), "y": y_vals[mask].tolist()}
