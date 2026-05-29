# EUR/USD Neural Network Trading Bot con Aprendizaje Online

Este es un sistema de trading automatizado profesional de nivel cuantitativo desarrollado en Python para el par forex EUR/USD. El bot integra redes neuronales profundas del tipo Multi-Layer Perceptron (MLP) que aprenden en tiempo real (Aprendizaje Online / Incremental) usando amortiguación por amortiguador de repetición (Experience Replay Buffer), y combina indicadores técnicos de alta eficacia como Medias Móviles Exponenciales (EMA), Índice de Fuerza Relativa (RSI), MACD, y Niveles/Extensiones de Fibonacci con dimensionamiento dinámico de riesgo y stops basados en volatilidad ATR.

---

## 1. Arquitectura y Componentes del Sistema

El bot está estructurado en módulos desacoplados y probados, cada uno con responsabilidades específicas:

*   **Carga de datos e ingeniería de características:** Implementado en [data_loader.py](data_loader.py). Descarga automáticamente datos históricos y en tiempo real del par EUR/USD a través de Yahoo Finance (usando yfinance). Posee un generador de fallbacks sintéticos altamente realistas que simula procesos estocásticos de tipo movimiento browniano con ruido, estacionalidad intradía (Londres/Nueva York) y picos de volatilidad por noticias macro para asegurar la operación fuera de línea. Calcula EMAs, diferencias porcentuales, RSI, MACD, niveles de retroceso y extensión de Fibonacci en ventanas móviles y normaliza las distancias mediante ATR.
*   **Red Neuronal con Regularización Robustecida:** Implementado en [model.py](model.py). Estructura un MLP multicapa (64x32x16 neuronas) con funciones de activación ReLU, regularización por Dropout (20%), normalización LayerNorm (que garantiza estabilidad numérica y previene fallos numéricos para el entrenamiento incremental en batch de tamaño 1) y regularización L2 (weight decay). Contiene un búfer de repetición de experiencias (ReplayBuffer) optimizado para evitar el olvido catastrófico durante el aprendizaje en vivo.
*   **Gestor de Riesgos Computacional:** Implementado en [risk_manager.py](risk_manager.py). Determina de manera exacta y dinámica el stop-loss en base a un multiplicador ATR (ej. 1.5x) y dimensiona el tamaño del lote (lote micro, mini o estándar u órdenes por unidades) para garantizar que nunca se exponga más del porcentaje de capital configurado (ej. 1.5% del balance por trade). Calcula el margen estimado requerido y limita el flujo si se supera el apalancamiento máximo permitido (ej. 1:30).
*   **Simulador y Validador de Estrategias:** Implementado en [backtester.py](backtester.py). Ejecuta simulaciones vela a vela sin sesgo de anticipación (no look-ahead bias). Ofrece métricas completas de trading profesional como el Sharpe Ratio anualizado, el Drawdown Máximo, el factor de ganancia (Profit Factor), la expectativa matemática de ganancias por operación, y el porcentaje de aciertos (Win Rate).
*   **Ejecutor de Trading en Vivo y Ciclo Online:** Implementado en [bot_live.py](bot_live.py). Configura un simulador de broker ECN e integra el bucle reactivo continuo donde el bot recibe datos en tiempo real, predice probabilidades con filtros de sesgo de confianza y tendencia, envía posiciones y ejerce un paso de gradiente de actualización inmediato (online update) al cerrarse cada vela de acuerdo al resultado del mercado futuro (triple barrera).
*   **Pipeline de Orquestación Unificado:** Implementado en [main.py](main.py). Sirve como el punto de entrada oficial para configurar hiperparámetros, realizar el entrenamiento inicial (offline pre-training), ejecutar pruebas de backtesting frente a baselines técnicos y lanzar la simulación de trading online incremental en el mercado en vivo.

---

## 2. Instrucciones de Instalación y Uso

### Prerrequisitos
*   Python 3.10 o superior instalado.
*   Docker (opcional, para empaquetamiento).

### Configuración del Entorno Local

1.  Clonar o copiar los archivos al directorio del proyecto.
2.  Instalar las dependencias listadas en [requirements.txt](requirements.txt) ejecutando:

```bash
python -m pip install -r requirements.txt
```

### Ejecutar el Bot

Para iniciar el ciclo completo de pre-entrenamiento, backtesting comparativo y simulación de trading online, ejecuta:

```bash
python main.py
```

#### Parámetros Personalizables de Consola

Puedes ajustar el comportamiento del motor usando banderas en la terminal:

*   `--period`: El tamaño total del dataset histórico a procesar (ej. `60d`, `1y`, `2y`). Por defecto: `60d`.
*   `--interval`: Intervalo de tiempo de cada vela o barra (ej. `5m`, `15m`, `1h`, `1d`). Por defecto: `1h`.
*   `--risk`: Porcentaje máximo de riesgo por operación sobre el capital total disponible. Por defecto: `0.015` (1.5%).
*   `--threshold`: Umbral mínimo de certeza/probabilidad de la red para validar y ejecutar una señal. Por defecto: `0.60` (60%).
*   `--epochs`: Épocas de entrenamiento offline inicial para ajustar los pesos del MLP. Por defecto: `30`.

**Ejemplo de ejecución con velas de 15 minutos e inicio refinado:**

```bash
python main.py --period 60d --interval 15m --risk 0.02 --threshold 0.65 --epochs 40
```

---

## 3. Estrategias de Comparación (Baselines)

Para confirmar el valor agregado de la red neuronal, el módulo [backtester.py](backtester.py) ejecuta en paralelo dos estrategias tradicionales probadas en la misma sección de datos no vistos (test dataset):

1.  **Cruce de Medias Exponenciales (EMA Crossover):** Entra en señal larga (BUY) cuando la EMA 20 cruza por encima de la EMA 50 y en corta (SELL) cuando cruza por debajo, manejando stops fijos mediante ATR.
2.  **Rebotes en Niveles Fibonacci (Fibonacci Support/Resistance):** Analiza retrocesos del 38.2% y 61.8% en relación a rangos altos/bajos retrospectivos para comprar si hay sobreventa extrema (RSI <= 35) o vender si hay sobrecompra extrema (RSI >= 65).

Ampliando las métricas en la matriz comparativa de la consola, el bot genera el gráfico [equity_comparison.png](equity_comparison.png) de curvas de patrimonio donde se valida cómo el filtro neuronal de confianza previene falsas señales y mejora la consistencia del ratio beneficio/riesgo en entornos volátiles.

---

## 4. Proceso de Aprendizaje Incremental (Online Learning)

Una de las joyas del sistema es su capacidad de adaptación dinámica:

1.  Después de que una vela se cierra, el bot extrae sus características de entrada normalizadas.
2.  Se aplica una regla de etiquetado futuro para calcular la dirección hacia donde se dirigió el precio (Triple-Barrier labelling).
3.  Se ejecuta un paso de actualización (`loss.backward()` y `optimizer.step()`) sobre la propia red con esta nueva tupla.
4.  Esta experiencia se ingresa al Experience Replay Buffer. Si el búfer está lleno, se muestrea un lote de experiencias pasadas y se actualiza la red con ellas, manteniendo la memoria histórica de patrones aprendidos y neutralizando la inestabilidad en cambios de régimen del EUR/USD.

---

## 5. Arquitectura Dockerizada

Para ejecutar el bot dentro de un entorno contenedorizado aislado sin necesidad de configuraciones de sistema adicionales, puedes construir la imagen Docker y lanzarla:

```bash
# 1. Construir la imagen Docker
docker build -t eurusd-nn-bot .

# 2. Correr el bot con parámetros específicos
docker run -it eurusd-nn-bot --period 60d --interval 1h --epochs 20
```

¡Disfruta del trading cuantitativo de avanzada con EUR/USD!
