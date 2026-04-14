"""
urls.py  (app: solver)
-----------------------
Rutas URL de la aplicación solver.
Se incluyen desde config/urls.py bajo el prefijo /api/.
"""

from django.urls import path
from . import views

app_name = "solver"

urlpatterns = [
    # POST /api/solve/  →  resuelve la EDO recibida en el body JSON
    path("solve/", views.solve_ode, name="solve_ode"),
]
