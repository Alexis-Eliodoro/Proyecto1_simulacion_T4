import random
import statistics
import simpy
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# FUNCIÓN: Solicitar historial al usuario
# ----------------------------------------------------------
def pedir_historial():
    historial = []
    print("\n--- Ingrese historial reciente del jugador ---")
    print("Formato por partido: fuerza_rival, localia (1=local,0=visita), pases, tiros, goles")
    print("Escribe 'fin' cuando ya no quieras agregar más partidos\n")

    while True:
        entrada = input("Partido (o 'fin'): ")
        if entrada.lower() == "fin":
            break
        try:
            f, loc, p, t, g = map(int, entrada.split(","))
            historial.append((f, loc, p, t, g))
        except:
            print("Formato incorrecto. Intenta de nuevo.")
    
    return historial


# ----------------------------------------------------------
# 1. Regresión Lineal (pases vs fuerza_rival)
# ----------------------------------------------------------
def regresion_lineal(datos):
    X = [d[0] for d in datos]
    Y = [d[2] for d in datos]  # pases

    x_prom = statistics.mean(X)
    y_prom = statistics.mean(Y)

    num = sum((x - x_prom)*(y - y_prom) for x, y in zip(X, Y))
    den = sum((x - x_prom)**2 for x in X)

    b = num / den
    a = y_prom - b * x_prom
    return a, b


# ----------------------------------------------------------
# 2. Predicción con distribución normal
# ----------------------------------------------------------
def rendimiento_esperado(a, b, fuerza_rival, localia):
    pases_estimados = a + b * fuerza_rival

    # Ajuste por localía
    if localia == 1:
        pases_estimados *= 1.10
    else:
        pases_estimados *= 0.90

    pases = max(0, random.gauss(pases_estimados, 3))
    tiros = max(0, random.gauss(4, 1))

    # probabilidad base de gol
    prob_gol = 0.25
    goles = 1 if random.random() < prob_gol else 0

    return pases, tiros, goles


# ----------------------------------------------------------
# 3. Simulación Monte Carlo con SimPy
# ----------------------------------------------------------
def sim_montecarlo(env, a, b, fuerza_rival, localia, resultados):
    while True:
        p, t, g = rendimiento_esperado(a, b, fuerza_rival, localia)
        resultados["pases"].append(p)
        resultados["tiros"].append(t)
        resultados["goles"].append(g)
        yield env.timeout(1)


def ejecutar_simulacion(a, b, fuerza_rival, localia, n=300):
    env = simpy.Environment()
    resultados = {"pases": [], "tiros": [], "goles": []}
    env.process(sim_montecarlo(env, a, b, fuerza_rival, localia, resultados))
    env.run(until=n)
    return resultados


# ----------------------------------------------------------
# Gráfica visual con matplotlib
# ----------------------------------------------------------
def grafica_pases(vals):
    plt.figure(figsize=(8,4))
    plt.plot(vals[:50], marker='o')
    plt.title("Pases simulados (primeras 50 simulaciones)")
    plt.xlabel("Partido simulado")
    plt.ylabel("Pases")
    plt.grid(True)
    plt.show()


# ----------------------------------------------------------
# PROGRAMA PRINCIPAL
# ----------------------------------------------------------
print("=== SIMULACIÓN DE RENDIMIENTO DE UN JUGADOR (SimPy + Monte Carlo) ===\n")

jugador = input("Nombre del jugador: ")
rival = input("Nombre del rival: ")
fuerza_rival = int(input("Fuerza del rival (0-100): "))
localia = int(input("Localía (1=local, 0=visitante): "))

historial = pedir_historial()

if len(historial) < 2:
    print("Se necesitan al menos 2 partidos para realizar regresión.")
    exit()

# Calculamos regresión
a, b = regresion_lineal(historial)

# Ejecutamos simulación
resultados = ejecutar_simulacion(a, b, fuerza_rival, localia, n=300)

# Resultados promedios
p_prom = statistics.mean(resultados["pases"])
t_prom = statistics.mean(resultados["tiros"])
g_prom = statistics.mean(resultados["goles"])

# Probabilidades
prob_gol = g_prom * 100

# Crear score por simulación
scores = [
    (p * 0.05) + (t * 2) + (g * 8)
    for p, t, g in zip(resultados["pases"], resultados["tiros"], resultados["goles"])
]

prom_score = statistics.mean(scores)
std_score = statistics.stdev(scores)

# Criterio más realista: MVP si su score supera media + 1 desviación
umbral = prom_score + std_score

mvp = [1 if s > umbral else 0 for s in scores]

prob_mvp = (sum(mvp) / len(mvp)) * 100


# ----------------------------------------------------------
# RESULTADOS EN TABLA
# ----------------------------------------------------------
print("\n==============================================")
print("      RENDIMIENTO ESPERADO DEL JUGADOR        ")
print("==============================================")
print(f"Jugador: {jugador}")
print(f"Rival: {rival} (Fuerza {fuerza_rival})")
print(f"Localía: {'Local' if localia==1 else 'Visitante'}")
print("----------------------------------------------")
print(f"Pases esperados:        {p_prom:.2f}")
print(f"Tiros esperados:        {t_prom:.2f}")
print(f"Goles esperados:        {g_prom:.2f}")
print(f"Probabilidad de GOL:    {prob_gol:.2f}%")
print(f"Probabilidad de MVP:    {prob_mvp:.2f}%")
print("==============================================\n")

# Mostrar gráfica
grafica_pases(resultados["pases"])
