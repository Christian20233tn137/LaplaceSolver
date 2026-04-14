"""
views.py
--------
Endpoint POST /api/solve/

Acepta JSON con la ecuación en texto natural:

    {
        "equation":  "y'' + 3y' + 2y = 0",   ← escrita por el usuario
        "y0":        0,                         ← y(0)
        "y_prime0":  1                          ← y'(0)  (omitir en orden 1)
    }
"""

import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .laplace_solver import LaplaceSolver, parse_ode_string


_solver = LaplaceSolver()


@csrf_exempt
@require_http_methods(["POST"])
def solve_ode(request):
    # ── Parsear body ──────────────────────────────────────────────────
    try:
        payload = json.loads(request.body)
    except json.JSONDecodeError:
        return _error("El cuerpo de la petición no es JSON válido.", 400)

    equation = payload.get("equation", "").strip()
    if not equation:
        return _error("El campo 'equation' es obligatorio.", 400)

    y0       = payload.get("y0", 0)
    y_prime0 = payload.get("y_prime0", 0)

    # ── Parsear ecuación → coeficientes ──────────────────────────────
    try:
        parsed = parse_ode_string(equation)
    except ValueError as exc:
        return _error(str(exc), 400)

    initial_conditions = {"y0": float(y0), "y_prime0": float(y_prime0)}

    # ── Resolver ──────────────────────────────────────────────────────
    try:
        result = _solver.solve(
            order=parsed["order"],
            coefficients=parsed["coefficients"],
            initial_conditions=initial_conditions,
        )
    except (ValueError, KeyError) as exc:
        return _error(f"Error en los parámetros: {exc}", 400)
    except Exception as exc:
        return _error(f"No se pudo resolver la ecuación: {exc}", 500)

    # ── Respuesta ────────────────────────────────────────────────────
    return JsonResponse({
        "success": True,
        "order":   parsed["order"],
        "results": {
            "laplace_equation": result["laplace_equation"],
            "Y_s":              result["Y_s_expr"],
            "y_t":              result["y_t_expr"],
            "y_t_readable":     result["y_t_str"],
            "plot_base64":      result["plot_base64"],
            "plot_points":      result["plot_points"],
        },
    }, status=200)


def _error(message: str, status: int) -> JsonResponse:
    return JsonResponse({"success": False, "error": message}, status=status)
