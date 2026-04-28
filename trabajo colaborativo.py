"""
=============================================================================
TRABAJO COLABORATIVO - MÉTODOS NUMÉRICOS
Asignatura : Métodos Numéricos  |  NRC 27170  |  Período 202650
Carrera    : Ingeniería de Software
Tema       : Optimización del rendimiento de un servidor web mediante la
             estimación de la raíz de funciones de latencia.
Modelo     : IMRyD
=============================================================================

DESCRIPCIÓN DEL PROBLEMA
─────────────────────────
Se modela la latencia L(x) de un servidor web en función del número de
usuarios concurrentes x:

    L(x)  = 0.001·x³ − 0.05·x² + x          [ms]
    F(x)  = L(x) − Lmax  =  0.001·x³ − 0.05·x² + x − 200

La raíz F(x*) = 0 corresponde al punto crítico de rendimiento: número
máximo de usuarios antes de superar el umbral Lmax = 200 ms.

MÉTODOS IMPLEMENTADOS
──────────────────────
  1. Bisección
  2. Secante
  3. Newton-Raphson

CRITERIO DE PARADA
──────────────────
  - Error absoluto < 1e-6
  - Máximo de iteraciones: 100
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tabulate import tabulate   # pip install tabulate

# ─────────────────────────────────────────────────────────────────────────────
# 1.  DEFINICIÓN DE LA FUNCIÓN Y SU DERIVADA
# ─────────────────────────────────────────────────────────────────────────────

def F(x: float) -> float:
    """Función de latencia centrada en Lmax = 200 ms.

    F(x) = 0.001·x³ − 0.05·x² + x − 200
    """
    return 0.001 * x**3 - 0.05 * x**2 + x - 200


def dF(x: float) -> float:
    """Derivada de F respecto a x (necesaria para Newton-Raphson).

    F'(x) = 0.003·x² − 0.10·x + 1
    """
    return 0.003 * x**2 - 0.10 * x + 1


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MÉTODOS NUMÉRICOS
# ─────────────────────────────────────────────────────────────────────────────

def biseccion(f, a: float, b: float, tol: float = 1e-6, max_iter: int = 100):
    """Método de Bisección.

    Parámetros
    ----------
    f        : función F(x)
    a, b     : extremos del intervalo inicial con f(a)·f(b) < 0
    tol      : tolerancia del error absoluto
    max_iter : número máximo de iteraciones

    Retorna
    -------
    raiz     : valor aproximado de la raíz
    historial: lista de tuplas (k, a, b, c, F(c), error)
    tiempo   : tiempo de ejecución en segundos
    """
    if f(a) * f(b) >= 0:
        raise ValueError("f(a) y f(b) deben tener signos opuestos.")

    historial = []
    t0 = time.perf_counter()

    for k in range(1, max_iter + 1):
        c   = (a + b) / 2.0
        fc  = f(c)
        err = abs(b - a) / 2.0
        historial.append((k, a, b, c, fc, err))

        if abs(fc) < tol or err < tol:
            break
        if f(a) * fc < 0:
            b = c
        else:
            a = c

    tiempo = time.perf_counter() - t0
    return c, historial, tiempo


def secante(f, x0: float, x1: float, tol: float = 1e-6, max_iter: int = 100):
    """Método de la Secante.

    Parámetros
    ----------
    f        : función F(x)
    x0, x1  : dos aproximaciones iniciales (no necesitan cambio de signo)
    tol      : tolerancia del error absoluto
    max_iter : número máximo de iteraciones

    Retorna
    -------
    raiz     : valor aproximado de la raíz
    historial: lista de tuplas (k, x0, x1, x2, F(x2), error)
    tiempo   : tiempo de ejecución en segundos
    """
    historial = []
    t0 = time.perf_counter()

    for k in range(1, max_iter + 1):
        f0 = f(x0)
        f1 = f(x1)
        denominador = f1 - f0

        if abs(denominador) < 1e-14:
            raise ZeroDivisionError("División por cero en el método de la Secante.")

        x2  = x1 - f1 * (x1 - x0) / denominador
        err = abs(x2 - x1)
        historial.append((k, x0, x1, x2, f(x2), err))

        if err < tol:
            break
        x0, x1 = x1, x2

    tiempo = time.perf_counter() - t0
    return x2, historial, tiempo


def newton(f, df, x0: float, tol: float = 1e-6, max_iter: int = 100):
    """Método de Newton-Raphson.

    Parámetros
    ----------
    f        : función F(x)
    df       : derivada F'(x)
    x0       : aproximación inicial
    tol      : tolerancia del error absoluto
    max_iter : número máximo de iteraciones

    Retorna
    -------
    raiz     : valor aproximado de la raíz
    historial: lista de tuplas (k, x0, x1, F(x1), error)
    tiempo   : tiempo de ejecución en segundos
    """
    historial = []
    t0 = time.perf_counter()

    x = x0
    for k in range(1, max_iter + 1):
        fx  = f(x)
        dfx = df(x)

        if abs(dfx) < 1e-14:
            raise ZeroDivisionError("Derivada nula en Newton-Raphson.")

        x_new = x - fx / dfx
        err   = abs(x_new - x)
        historial.append((k, x, x_new, f(x_new), err))

        if err < tol:
            break
        x = x_new

    tiempo = time.perf_counter() - t0
    return x_new, historial, tiempo


# ─────────────────────────────────────────────────────────────────────────────
# 3.  EJECUCIÓN DE LOS MÉTODOS
# ─────────────────────────────────────────────────────────────────────────────

TOL      = 1e-6
MAX_ITER = 100

# — Bisección ─────────────────────────────────────────────────────────────────
# F(50) < 0  y  F(100) > 0  →  raíz en [50, 100]
raiz_bis, hist_bis, t_bis = biseccion(F, 50, 100, tol=TOL, max_iter=MAX_ITER)

# — Secante ───────────────────────────────────────────────────────────────────
raiz_sec, hist_sec, t_sec = secante(F, 50, 100, tol=TOL, max_iter=MAX_ITER)

# — Newton-Raphson ─────────────────────────────────────────────────────────────
raiz_newt, hist_newt, t_newt = newton(F, dF, 80, tol=TOL, max_iter=MAX_ITER)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  IMPRESIÓN DE RESULTADOS EN CONSOLA
# ─────────────────────────────────────────────────────────────────────────────

SEPARADOR = "=" * 72

def imprimir_tabla_biseccion(hist):
    cabecera = ["Iter", "a", "b", "c (raíz aprox.)", "F(c)", "Error abs."]
    filas = [(k, f"{a:.6f}", f"{b:.6f}", f"{c:.6f}", f"{fc:.2e}", f"{err:.2e}")
             for k, a, b, c, fc, err in hist]
    print(tabulate(filas, headers=cabecera, tablefmt="grid"))

def imprimir_tabla_secante(hist):
    cabecera = ["Iter", "x₀", "x₁", "x₂ (nueva)", "F(x₂)", "Error abs."]
    filas = [(k, f"{x0:.6f}", f"{x1:.6f}", f"{x2:.6f}", f"{fx2:.2e}", f"{err:.2e}")
             for k, x0, x1, x2, fx2, err in hist]
    print(tabulate(filas, headers=cabecera, tablefmt="grid"))

def imprimir_tabla_newton(hist):
    cabecera = ["Iter", "xₙ", "xₙ₊₁", "F(xₙ₊₁)", "Error abs."]
    filas = [(k, f"{xn:.6f}", f"{xn1:.6f}", f"{fxn1:.2e}", f"{err:.2e}")
             for k, xn, xn1, fxn1, err in hist]
    print(tabulate(filas, headers=cabecera, tablefmt="grid"))


print(f"\n{SEPARADOR}")
print("  TRABAJO COLABORATIVO – MÉTODOS NUMÉRICOS")
print("  Tema: Punto crítico de rendimiento de un servidor web")
print(f"{SEPARADOR}\n")

print("FUNCIÓN MODELADA")
print("  L(x)  = 0.001·x³ − 0.05·x² + x           [ms]")
print("  F(x)  = L(x) − 200  =  0.001·x³ − 0.05·x² + x − 200")
print("  Lmax  = 200 ms   |   Tolerancia = 1e-6   |   Máx. iter = 100\n")

# Bisección
print(f"{SEPARADOR}")
print("  1. MÉTODO DE BISECCIÓN   [a₀ = 50, b₀ = 100]")
print(f"{SEPARADOR}")
imprimir_tabla_biseccion(hist_bis)
print(f"\n  ► Raíz aproximada : {raiz_bis:.8f} usuarios")
print(f"  ► Iteraciones     : {len(hist_bis)}")
print(f"  ► F(raíz)         : {F(raiz_bis):.2e}")
print(f"  ► Tiempo          : {t_bis*1e3:.4f} ms\n")

# Secante
print(f"{SEPARADOR}")
print("  2. MÉTODO DE LA SECANTE  [x₀ = 50, x₁ = 100]")
print(f"{SEPARADOR}")
imprimir_tabla_secante(hist_sec)
print(f"\n  ► Raíz aproximada : {raiz_sec:.8f} usuarios")
print(f"  ► Iteraciones     : {len(hist_sec)}")
print(f"  ► F(raíz)         : {F(raiz_sec):.2e}")
print(f"  ► Tiempo          : {t_sec*1e3:.4f} ms\n")

# Newton
print(f"{SEPARADOR}")
print("  3. MÉTODO DE NEWTON-RAPHSON  [x₀ = 80]")
print(f"{SEPARADOR}")
imprimir_tabla_newton(hist_newt)
print(f"\n  ► Raíz aproximada : {raiz_newt:.8f} usuarios")
print(f"  ► Iteraciones     : {len(hist_newt)}")
print(f"  ► F(raíz)         : {F(raiz_newt):.2e}")
print(f"  ► Tiempo          : {t_newt*1e3:.4f} ms\n")

# Tabla comparativa
print(f"{SEPARADOR}")
print("  TABLA COMPARATIVA")
print(f"{SEPARADOR}")
comparativa = [
    ["Bisección",       f"{raiz_bis:.8f}",  len(hist_bis),  f"{F(raiz_bis):.2e}",  f"{t_bis*1e3:.4f} ms"],
    ["Secante",         f"{raiz_sec:.8f}",  len(hist_sec),  f"{F(raiz_sec):.2e}",  f"{t_sec*1e3:.4f} ms"],
    ["Newton-Raphson",  f"{raiz_newt:.8f}", len(hist_newt), f"{F(raiz_newt):.2e}", f"{t_newt*1e3:.4f} ms"],
]
print(tabulate(comparativa,
               headers=["Método", "Raíz aprox.", "Iteraciones", "F(raíz)", "Tiempo"],
               tablefmt="grid"))
print()


# ─────────────────────────────────────────────────────────────────────────────
# 5.  VISUALIZACIÓN
# ─────────────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(16, 12), constrained_layout=True)
fig.suptitle(
    "Optimización del rendimiento de un servidor web\n"
    "Estimación de la raíz de F(x) = 0.001x³ − 0.05x² + x − 200",
    fontsize=14, fontweight="bold"
)
gs = gridspec.GridSpec(2, 3, figure=fig)

COLORES = {
    "Bisección":       "#2196F3",
    "Secante":         "#4CAF50",
    "Newton-Raphson":  "#F44336",
}

# ── Gráfico 1: F(x) con las tres raíces marcadas ─────────────────────────────
ax0 = fig.add_subplot(gs[0, :])
x_plot = np.linspace(30, 110, 500)
y_plot = F(x_plot)
ax0.plot(x_plot, y_plot, color="#37474F", linewidth=2, label="F(x)")
ax0.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax0.axvline(raiz_bis,  color=COLORES["Bisección"],      linewidth=1.2, linestyle=":", label=f"Bisección  x* ≈ {raiz_bis:.4f}")
ax0.axvline(raiz_sec,  color=COLORES["Secante"],        linewidth=1.2, linestyle=":", label=f"Secante    x* ≈ {raiz_sec:.4f}")
ax0.axvline(raiz_newt, color=COLORES["Newton-Raphson"], linewidth=1.2, linestyle=":", label=f"Newton     x* ≈ {raiz_newt:.4f}")
for raiz, col in [(raiz_bis, COLORES["Bisección"]),
                  (raiz_sec, COLORES["Secante"]),
                  (raiz_newt, COLORES["Newton-Raphson"])]:
    ax0.scatter([raiz], [F(raiz)], color=col, zorder=5, s=80)
ax0.set_xlabel("Usuarios concurrentes (x)", fontsize=11)
ax0.set_ylabel("F(x) = L(x) − 200  [ms]", fontsize=11)
ax0.set_title("Función F(x) y localización de la raíz", fontsize=12)
ax0.legend(fontsize=9)
ax0.grid(True, alpha=0.3)
ax0.fill_between(x_plot, y_plot, 0, where=(y_plot <= 0), alpha=0.08, color="#2196F3", label="Zona segura")

# ── Gráficos 2-4: Convergencia del error por método ──────────────────────────
datos_conv = [
    (hist_bis,  "Bisección",       gs[1, 0], COLORES["Bisección"]),
    (hist_sec,  "Secante",         gs[1, 1], COLORES["Secante"]),
    (hist_newt, "Newton-Raphson",  gs[1, 2], COLORES["Newton-Raphson"]),
]

for hist, nombre, posicion, color in datos_conv:
    ax = fig.add_subplot(posicion)
    iters  = [row[0] for row in hist]
    errores = [row[-1] for row in hist]
    ax.semilogy(iters, errores, color=color, marker="o", markersize=4,
                linewidth=1.8, label=nombre)
    ax.axhline(TOL, color="gray", linewidth=1, linestyle="--", label=f"Tol = {TOL:.0e}")
    ax.set_xlabel("Iteración", fontsize=10)
    ax.set_ylabel("Error absoluto (escala log)", fontsize=10)
    ax.set_title(f"Convergencia – {nombre}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

plt.savefig("convergencia_metodos.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔ Gráfico guardado: convergencia_metodos.png\n")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  GRÁFICO ADICIONAL: Latencia vs Usuarios
# ─────────────────────────────────────────────────────────────────────────────

fig2, ax2 = plt.subplots(figsize=(10, 5))
x_u = np.linspace(0, 110, 400)
L_x = 0.001 * x_u**3 - 0.05 * x_u**2 + x_u
ax2.plot(x_u, L_x, color="#37474F", linewidth=2, label="L(x) – Latencia del servidor")
ax2.axhline(200, color="#F44336", linewidth=1.5, linestyle="--", label="Lmax = 200 ms")
ax2.axvline(raiz_newt, color="#FF9800", linewidth=1.5, linestyle=":", label=f"Punto crítico x* ≈ {raiz_newt:.2f} usuarios")
ax2.fill_between(x_u, L_x, 200, where=(L_x >= 200), alpha=0.15, color="#F44336", label="Zona de saturación")
ax2.scatter([raiz_newt], [200], color="#FF9800", zorder=6, s=100)
ax2.set_xlabel("Usuarios concurrentes (x)", fontsize=11)
ax2.set_ylabel("Latencia L(x)  [ms]", fontsize=11)
ax2.set_title("Curva de latencia del servidor web y punto crítico de rendimiento", fontsize=12)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 110)
ax2.set_ylim(-10, 350)
plt.tight_layout()
plt.savefig("latencia_servidor.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔ Gráfico guardado: latencia_servidor.png\n")

print(f"{SEPARADOR}")
print("  CONCLUSIÓN")
print(f"{SEPARADOR}")
print(f"  Los tres métodos convergen a la misma raíz x* ≈ {raiz_newt:.4f} usuarios.")
print( "  Esto significa que el servidor alcanza su límite de latencia (200 ms)")
print(f"  con aproximadamente {round(raiz_newt)} usuarios concurrentes.")
print()
print( "  • Newton-Raphson es el más eficiente: menor número de iteraciones.")
print( "  • La Secante ofrece un buen equilibrio sin necesitar la derivada.")
print( "  • La Bisección garantiza convergencia pero requiere más iteraciones.")
print(f"{SEPARADOR}\n")