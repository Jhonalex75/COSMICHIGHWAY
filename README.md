# Simulación Orbital Didáctica: Trayectoria de Cometas y Satélites Interestelares

## Descripción General
Este proyecto simula el movimiento de planetas y objetos interestelares (como 'Oumuamua, Borisov y 3I/Atlas) al ingresar al sistema solar, usando las leyes de Newton y la mecánica orbital clásica. Es ideal como introducción a la ingeniería mecánica y astrodinámica, con un enfoque didáctico y comentarios detallados en el código.

## Propósito Educativo
- **Visualizar trayectorias reales** de objetos interestelares y planetas gigantes.
- **Comprender la influencia gravitacional** de los planetas sobre objetos que atraviesan el sistema solar.
- **Aprender métodos numéricos** (como Runge-Kutta) y conceptos de mecánica orbital (leyes de Kepler, resonancias, perturbaciones).
- **Fomentar la exploración científica** y la curiosidad en estudiantes de ingeniería.

## Estructura del Código
El script principal es `Nivel_2_Impro.py`, que representa la versión más avanzada y didáctica del proyecto. Está organizado en una clase principal `OrbitalSimulation` y funciones auxiliares.

### Principales Componentes y Variables
- **Constantes físicas:**
  - `GM_SUN`, `GM_JUPITER`, ...: Parámetros gravitacionales (G × Masa) de Sol y planetas, en unidades astronómicas.
  - `AU_KM`, `DAY_SEC`: Factores de conversión de unidades.
  - `INTEGRATION_TOLERANCE`, `MIN_DISTANCE`: Tolerancias numéricas para evitar errores de precisión.
- **Planetas:**
  - Diccionario `self.planets` con elementos orbitales reales de Júpiter, Saturno, Urano y Neptuno (semieje mayor, excentricidad, inclinación, etc.).
- **Perturbation Log:**
  - Lista para registrar efectos de perturbación gravitacional durante la simulación.

### Métodos Clave
- `setup_constants()`: Define todas las constantes físicas y de conversión necesarias.
- `setup_planets()`: Configura los elementos orbitales de los planetas gigantes usando datos de NASA/JPL.
- `planetary_position(planet_name, time_days)`: Calcula la posición exacta de un planeta en cualquier momento usando las leyes de Kepler y rotaciones espaciales.
- `solve_kepler_equation(M, e, tolerance)`: Resuelve la ecuación de Kepler numéricamente (Newton-Raphson) para encontrar la posición orbital.
- `gravitational_acceleration(pos, time_days)`: Calcula la aceleración gravitacional total sobre un objeto, considerando el Sol y los planetas perturbadores.
- `runge_kutta_4(pos, vel, time_days, dt)`: Integra la ecuación de movimiento usando el método de Runge-Kutta de 4to orden (alta precisión).
- `detect_resonances(orbital_period, planet_periods)`: Detecta resonancias orbitales (relaciones matemáticas especiales entre períodos).
- `create_trajectory_advanced(orbit_elements, num_points, time_span_days)`: Genera trayectorias completas de entrada y salida de objetos interestelares.
- `elements_to_cartesian(elements)`: Convierte elementos orbitales a coordenadas cartesianas.
- `estimate_orbital_period(positions, times)`: Estima el período orbital a partir de posiciones simuladas.

### Visualización
- Utiliza la librería **VPython** para mostrar en 3D las trayectorias, planetas y objetos.
- Los colores y tamaños de los planetas están ajustados para facilitar la visualización didáctica.

## Ejecución y Requisitos
### Requisitos
- Python 3.7+
- numpy
- vpython

Instala dependencias con:
```bash
pip install numpy vpython
```

### Cómo ejecutar
Simplemente ejecuta el script principal:
```bash
python Nivel_2_Impro.py
```

Aparecerá una ventana 3D mostrando el sistema solar y las trayectorias simuladas.

## Notas Didácticas
- El código está **altamente comentado en español**, ideal para principiantes.
- Cada método incluye explicaciones físicas y matemáticas.
- Se recomienda modificar parámetros y experimentar para afianzar conceptos.

## Evolución del Proyecto
Este script es la versión más avanzada, integrando mejoras de visualización, precisión numérica y comentarios didácticos. Si se agregan versiones previas, pueden usarse para comparar enfoques más simples y observar la evolución hacia este modelo completo.

## Créditos y Referencias
- Datos orbitales: NASA/JPL Planetary and Lunar Ephemeris DE440/DE441
- Inspirado en la curiosidad científica y la enseñanza de la ingeniería mecánica.

---

¿Dudas, sugerencias o quieres contribuir? ¡Bienvenido a explorar y aprender!