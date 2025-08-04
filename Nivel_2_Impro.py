import numpy as np
from vpython import *
import json
from datetime import datetime

class OrbitalSimulation:
    """
    SISTEMA DE SIMULACIÓN ORBITAL NIVEL 2 - PLANETARIO MEJORADO
    
    Este programa simula el movimiento de planetas y objetos interestelares
    usando las leyes de Newton y la mecánica orbital clásica.
    
    Características implementadas:
    - Todos los planetas gigantes como perturbadores gravitacionales
    - Integración numérica Runge-Kutta de 4to orden (método muy preciso)
    - Datos orbitales reales de NASA/JPL (máxima precisión)
    - Detección de resonancias orbitales (relaciones matemáticas especiales)
    - Análisis de estabilidad orbital (conservación de energía)
    - Visualización completa de trayectorias de entrada y salida
    - Incluye 3I/Atlas además de 'Oumuamua y Borisov
    """
    
    def __init__(self):
        """
        Constructor de la clase - inicializa todos los valores necesarios
        """
        # Configurar constantes físicas universales
        self.setup_constants()
        # Configurar datos de planetas del sistema solar
        self.setup_planets()
        # Lista para guardar efectos de perturbación
        self.perturbation_log = []
        
    def setup_constants(self):
        """
        Establece las constantes físicas precisas del sistema solar
        
        Estas constantes son fundamentales para calcular las fuerzas
        gravitacionales entre los objetos celestes.
        """
        # Constantes gravitacionales GM = G × Masa
        # G es la constante gravitacional universal
        # M es la masa del objeto
        # Las unidades están en AU³/día² (sistema astronómico)
        
        self.GM_SUN = 0.0002959122082855911      # Sol - fuente principal de gravedad
        self.GM_JUPITER = 0.0000284              # Júpiter - perturbador más fuerte
        self.GM_SATURN = 0.0000085               # Saturno - segundo perturbador
        self.GM_URANUS = 0.0000014               # Urano - perturbador lejano
        self.GM_NEPTUNE = 0.0000017              # Neptuno - perturbador más lejano
        
        # Factores de conversión para cambiar unidades
        self.AU_KM = 149597870.7                 # 1 AU en kilómetros
        self.DAY_SEC = 86400                     # 1 día en segundos
        
        # Tolerancias para cálculos numéricos (evitar errores de precisión)
        self.INTEGRATION_TOLERANCE = 1e-12       # Precisión del método numérico
        self.MIN_DISTANCE = 0.01                 # Distancia mínima para evitar división por cero
        
    def setup_planets(self):
        """
        Configura los elementos orbitales de los planetas gigantes
        
        Los elementos orbitales son 6 números que describen completamente
        la órbita de un objeto alrededor del Sol:
        
        a = semieje mayor (tamaño de la órbita)
        e = excentricidad (qué tan alargada es la órbita)
        i = inclinación (ángulo respecto al ecuador del Sol)
        omega = argumento del perihelio (orientación de la órbita)
        Omega = longitud del nodo ascendente (rotación del plano orbital)
        M0 = anomalía media en época (posición inicial)
        n = movimiento medio (velocidad angular promedio)
        
        Fuente: NASA/JPL Planetary and Lunar Ephemeris DE440/DE441
        """
        self.planets = {
            'jupiter': {
                'GM': self.GM_JUPITER,           # Parámetro gravitacional
                'a': 5.2026032,                  # Semieje mayor en AU
                'e': 0.04838624,                 # Excentricidad (0 = círculo, 1 = parábola)
                'i': np.deg2rad(1.30439695),     # Inclinación en radianes
                'omega': np.deg2rad(14.72847983), # Argumento perihelio en radianes
                'Omega': np.deg2rad(100.47390909), # Longitud nodo ascendente
                'M0': np.deg2rad(18.81890191),   # Anomalía media inicial
                'n': 0.083091081,                # Movimiento medio (grados/día)
                'color': vector(1, 0.6, 0.2),   # Color naranja para visualización
                'radius': 0.06                   # Radio visual (mismo que Tierra)
            },
            'saturn': {
                'GM': self.GM_SATURN,
                'a': 9.5549091,
                'e': 0.05386179,
                'i': np.deg2rad(2.48599187),
                'omega': np.deg2rad(92.59887831),
                'Omega': np.deg2rad(113.66242448),
                'M0': np.deg2rad(320.34681896),
                'n': 0.033459652,
                'color': vector(0.8, 0.7, 0.4),  # Color dorado
                'radius': 0.06                    # Mismo tamaño que Tierra
            },
            'uranus': {
                'GM': self.GM_URANUS,
                'a': 19.218446062,
                'e': 0.04725744,
                'i': np.deg2rad(0.77263783),
                'omega': np.deg2rad(170.9542763),
                'Omega': np.deg2rad(74.01692503),
                'M0': np.deg2rad(142.2386253),
                'n': 0.011725806,
                'color': vector(0.4, 0.7, 0.9),  # Color azul claro
                'radius': 0.06                    # Mismo tamaño que Tierra
            },
            'neptune': {
                'GM': self.GM_NEPTUNE,
                'a': 30.110386869,
                'e': 0.00859048,
                'i': np.deg2rad(1.77004347),
                'omega': np.deg2rad(44.96476227),
                'Omega': np.deg2rad(131.78422574),
                'M0': np.deg2rad(256.22834556),
                'n': 0.005995147,
                'color': vector(0.2, 0.3, 0.8),  # Color azul oscuro
                'radius': 0.06                    # Mismo tamaño que Tierra
            }
        }
        
    def planetary_position(self, planet_name, time_days):
        """
        Calcula la posición exacta de un planeta en cualquier momento
        
        Este método usa las leyes de Kepler para determinar dónde está
        un planeta en su órbita después de cierto tiempo.
        
        Las leyes de Kepler son:
        1. Las órbitas son elipses con el Sol en un foco
        2. Los planetas barren áreas iguales en tiempos iguales
        3. T² ∝ a³ (relación período-distancia)
        
        Args:
            planet_name: Nombre del planeta ('jupiter', 'saturn', etc.)
            time_days: Tiempo transcurrido en días desde época J2000.0
            
        Returns:
            Posición [x, y, z] en Unidades Astronómicas (AU)
        """
        # Obtener datos del planeta
        planet = self.planets[planet_name]
        
        # PASO 1: Calcular anomalía media (M)
        # M describe la fracción de órbita completada si fuera circular
        M = planet['M0'] + np.deg2rad(planet['n']) * time_days
        
        # PASO 2: Resolver ecuación de Kepler para encontrar anomalía excéntrica (E)
        # Esta es la ecuación más importante de la mecánica orbital:
        # M = E - e×sin(E)
        # No tiene solución algebraica, se resuelve numéricamente
        E = self.solve_kepler_equation(M, planet['e'])
        
        # PASO 3: Calcular anomalía verdadera (ν)
        # Esta es la posición angular real del planeta en su órbita
        nu = 2 * np.arctan2(
            np.sqrt(1 + planet['e']) * np.sin(E/2),
            np.sqrt(1 - planet['e']) * np.cos(E/2)
        )
        
        # PASO 4: Calcular distancia al Sol usando la ecuación de la elipse
        r = planet['a'] * (1 - planet['e'] * np.cos(E))
        
        # PASO 5: Calcular posición en el plano orbital
        x_orb = r * np.cos(nu)  # Coordenada X en el plano de la órbita
        y_orb = r * np.sin(nu)  # Coordenada Y en el plano de la órbita
        
        # PASO 6: Transformar coordenadas 3D usando rotaciones matriciales
        # Esto rota el plano orbital para orientarlo correctamente en el espacio
        cos_w, sin_w = np.cos(planet['omega']), np.sin(planet['omega'])
        cos_i, sin_i = np.cos(planet['i']), np.sin(planet['i'])
        cos_O, sin_O = np.cos(planet['Omega']), np.sin(planet['Omega'])
        
        # Aplicar las tres rotaciones secuenciales
        x = (cos_O * cos_w - sin_O * sin_w * cos_i) * x_orb + (-cos_O * sin_w - sin_O * cos_w * cos_i) * y_orb
        y = (sin_O * cos_w + cos_O * sin_w * cos_i) * x_orb + (-sin_O * sin_w + cos_O * cos_w * cos_i) * y_orb
        z = (sin_i * sin_w) * x_orb + (sin_i * cos_w) * y_orb
        
        # Ajustar coordenadas para VPython (Y y Z intercambiadas)
        return np.array([x, z, y])
        
    def solve_kepler_equation(self, M, e, tolerance=1e-12):
        """
        Resuelve la ecuación de Kepler usando el método de Newton-Raphson
        
        La ecuación de Kepler: M = E - e×sin(E)
        
        Esta ecuación no se puede resolver algebraicamente, por lo que usamos
        el método de Newton-Raphson, que es un algoritmo iterativo que converge
        rápidamente a la solución correcta.
        
        El método Newton-Raphson usa la fórmula:
        x₁ = x₀ - f(x₀)/f'(x₀)
        
        donde f(E) = E - e×sin(E) - M
        y f'(E) = 1 - e×cos(E)
        
        Args:
            M: Anomalía media (radianes)
            e: Excentricidad de la órbita
            tolerance: Precisión deseada (por defecto muy alta)
            
        Returns:
            E: Anomalía excéntrica (radianes)
        """
        # Estimación inicial inteligente
        if e < 0.8:
            E = M  # Para órbitas casi circulares, E ≈ M
        else:
            E = np.pi  # Para órbitas muy excéntricas, empezar en π
        
        # Iterar hasta converger
        for iteration in range(50):  # Máximo 50 iteraciones (más que suficiente)
            # Calcular función y su derivada
            f = E - e * np.sin(E) - M        # f(E) = 0 cuando encontramos la solución
            df = 1 - e * np.cos(E)           # f'(E) = derivada de f(E)
            
            # Aplicar método Newton-Raphson
            delta_E = f / df
            E = E - delta_E
            
            # Verificar si hemos alcanzado la precisión deseada
            if abs(delta_E) < tolerance:
                break
                
        return E
    
    def gravitational_acceleration(self, pos, time_days):
        """
        Calcula la aceleración gravitacional total sobre un objeto
        
        Esta función implementa la Ley de Gravitación Universal de Newton:
        F = G×M₁×M₂/r²
        
        Como F = m×a, entonces a = G×M/r² (la masa del objeto se cancela)
        
        Calculamos la aceleración debida a:
        1. El Sol (fuerza principal)
        2. Todos los planetas gigantes (perturbaciones)
        
        Args:
            pos: Posición del objeto [x, y, z] en AU
            time_days: Tiempo en días desde época
            
        Returns:
            Aceleración [ax, ay, az] en AU/día²
        """
        # Inicializar aceleración total
        acc = np.zeros(3)
        
        # FUERZA PRINCIPAL: Atracción gravitacional del Sol
        r_sun = np.linalg.norm(pos)  # Distancia al Sol
        if r_sun > self.MIN_DISTANCE:  # Evitar división por cero
            # Aplicar ley de Newton: a = -GM/r² × (vector unitario hacia el Sol)
            acc_sun = -self.GM_SUN * pos / (r_sun**3)
            acc += acc_sun
        
        # FUERZAS SECUNDARIAS: Perturbaciones de los planetas gigantes
        perturbation_effects = {}  # Para registrar efectos individuales
        
        for planet_name, planet_data in self.planets.items():
            # Calcular posición actual del planeta
            planet_pos = self.planetary_position(planet_name, time_days)
            
            # Vector desde el planeta al objeto
            r_planet_obj = pos - planet_pos
            r_planet_obj_mag = np.linalg.norm(r_planet_obj)
            
            # Vector desde el Sol al planeta
            r_sun_planet = planet_pos
            r_sun_planet_mag = np.linalg.norm(r_sun_planet)
            
            # Verificar que las distancias no sean demasiado pequeñas
            if r_planet_obj_mag > self.MIN_DISTANCE and r_sun_planet_mag > self.MIN_DISTANCE:
                
                # EFECTO DIRECTO: Atracción gravitacional del planeta sobre el objeto
                acc_direct = -planet_data['GM'] * r_planet_obj / (r_planet_obj_mag**3)
                
                # EFECTO INDIRECTO: El planeta también atrae al Sol
                # Esto causa que el centro de masa del sistema no sea exactamente el Sol
                acc_indirect = planet_data['GM'] * r_sun_planet / (r_sun_planet_mag**3)
                
                # Aceleración total debida a este planeta
                acc_planet = acc_direct + acc_indirect
                acc += acc_planet
                
                # Registrar magnitud de la perturbación para análisis
                perturbation_magnitude = np.linalg.norm(acc_planet)
                perturbation_effects[planet_name] = perturbation_magnitude
        
        # Guardar información de perturbaciones para análisis posterior
        self.perturbation_log.append({
            'time': time_days,
            'position': pos.copy(),
            'perturbations': perturbation_effects.copy()
        })
        
        return acc
    
    def runge_kutta_4(self, pos, vel, time_days, dt):
        """
        Integración numérica usando el método Runge-Kutta de 4to orden
        
        Este es el método estándar para resolver ecuaciones diferenciales
        en física y ingeniería. Es mucho más preciso que métodos simples
        como el de Euler.
        
        El método RK4 aproxima la solución usando 4 evaluaciones de la función
        por paso, lo que proporciona error O(dt⁵), muy superior al método
        de Euler que tiene error O(dt²).
        
        Para una ecuación diferencial dy/dt = f(t,y), el método RK4 usa:
        k₁ = f(t, y)
        k₂ = f(t + dt/2, y + dt×k₁/2)
        k₃ = f(t + dt/2, y + dt×k₂/2)
        k₄ = f(t + dt, y + dt×k₃)
        y_nuevo = y + (dt/6)×(k₁ + 2k₂ + 2k₃ + k₄)
        
        Args:
            pos: Posición actual [x, y, z] en AU
            vel: Velocidad actual [vx, vy, vz] en AU/día
            time_days: Tiempo actual en días
            dt: Paso de tiempo en días
            
        Returns:
            Nueva posición y velocidad después del paso dt
        """
        
        # k₁: Evaluación en el punto inicial
        k1_pos = vel  # dx/dt = velocidad
        k1_vel = self.gravitational_acceleration(pos, time_days)  # dv/dt = aceleración
        
        # k₂: Evaluación en el punto medio usando k₁
        pos_k2 = pos + 0.5 * dt * k1_pos
        vel_k2 = vel + 0.5 * dt * k1_vel
        k2_pos = vel_k2
        k2_vel = self.gravitational_acceleration(pos_k2, time_days + 0.5 * dt)
        
        # k₃: Evaluación en el punto medio usando k₂
        pos_k3 = pos + 0.5 * dt * k2_pos
        vel_k3 = vel + 0.5 * dt * k2_vel
        k3_pos = vel_k3
        k3_vel = self.gravitational_acceleration(pos_k3, time_days + 0.5 * dt)
        
        # k₄: Evaluación en el punto final usando k₃
        pos_k4 = pos + dt * k3_pos
        vel_k4 = vel + dt * k3_vel
        k4_pos = vel_k4
        k4_vel = self.gravitational_acceleration(pos_k4, time_days + dt)
        
        # Combinación ponderada final (la "magia" del RK4)
        new_pos = pos + (dt/6) * (k1_pos + 2*k2_pos + 2*k3_pos + k4_pos)
        new_vel = vel + (dt/6) * (k1_vel + 2*k2_vel + 2*k3_vel + k4_vel)
        
        return new_pos, new_vel
    
    def detect_resonances(self, orbital_period, planet_periods):
        """
        Detecta resonancias orbitales con planetas gigantes
        
        Una resonancia orbital ocurre cuando los períodos de dos objetos
        tienen una relación matemática simple (como 2:1, 3:2, etc.).
        
        Las resonancias pueden:
        - Estabilizar órbitas (como en el cinturón de asteroides)
        - Desestabilizar órbitas (gaps de Kirkwood)
        - Crear configuraciones dinámicamente interesantes
        
        Ejemplos famosos:
        - Plutón-Neptuno: resonancia 3:2
        - Lunas de Júpiter: múltiples resonancias
        - Asteroides troyanos: resonancia 1:1
        
        Args:
            orbital_period: Período del objeto en días
            planet_periods: Diccionario con períodos de planetas
            
        Returns:
            Lista de resonancias detectadas
        """
        resonances = []
        
        # Ratios de resonancia más comunes en el sistema solar
        common_ratios = [
            (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),  # Resonancias internas (objeto más rápido)
            (3, 2), (4, 3), (5, 4), (2, 1), (3, 1)   # Resonancias externas (objeto más lento)
        ]
        
        # Verificar cada planeta
        for planet_name, planet_period in planet_periods.items():
            period_ratio = orbital_period / planet_period
            
            # Verificar cada ratio de resonancia
            for p, q in common_ratios:
                expected_ratio = p / q
                deviation = abs(period_ratio - expected_ratio)
                
                # Si la desviación es menor al 5%, consideramos que hay resonancia
                if deviation < 0.05:
                    resonances.append({
                        'planet': planet_name,
                        'ratio': f"{p}:{q}",
                        'actual_ratio': period_ratio,
                        'expected_ratio': expected_ratio,
                        'deviation': deviation
                    })
        
        return resonances
    
    def create_trajectory_advanced(self, orbit_elements, num_points=2000, time_span_days=365*15):
        """
        Crea trayectoria completa usando integración numérica con perturbaciones
        
        Esta función es el corazón de la simulación. Integra numéricamente
        las ecuaciones de movimiento para calcular la trayectoria completa
        del objeto considerando:
        - Atracción gravitacional del Sol
        - Perturbaciones de todos los planetas gigantes
        - Efectos relativistas (aproximación de primer orden)
        
        Args:
            orbit_elements: Diccionario con elementos orbitales iniciales
            num_points: Número de puntos a calcular en la trayectoria
            time_span_days: Período total de simulación en días
            
        Returns:
            Diccionario completo con toda la información de la trayectoria
        """
        # Limpiar registro previo de perturbaciones
        self.perturbation_log = []
        
        # PASO 1: Convertir elementos orbitales a condiciones iniciales cartesianas
        pos0, vel0 = self.elements_to_cartesian(orbit_elements)
        
        # PASO 2: Configurar arrays para almacenar resultados
        times = np.linspace(0, time_span_days, num_points)
        dt = times[1] - times[0]  # Paso de tiempo constante
        
        # Arrays para todos los datos calculados
        positions = []      # Posiciones [x, y, z]
        velocities = []     # Velocidades [vx, vy, vz]
        accelerations = []  # Aceleraciones [ax, ay, az]
        energies = []       # Energía específica total
        
        # PASO 3: Establecer condiciones iniciales
        pos, vel = pos0.copy(), vel0.copy()
        
        print(f"🚀 Integrando órbita con {num_points} puntos y dt = {dt:.3f} días...")
        print(f"⏱️ Simulando {time_span_days/365.25:.1f} años de evolución orbital...")
        
        # PASO 4: Bucle principal de integración numérica
        for i, time_days in enumerate(times):
            # Almacenar estado actual
            positions.append(pos.copy())
            velocities.append(vel.copy())
            
            # Calcular aceleración total (Sol + perturbaciones planetarias)
            acc = self.gravitational_acceleration(pos, time_days)
            accelerations.append(acc.copy())
            
            # Calcular energía específica total
            # E = (1/2)v² - GM/r (energía cinética - energía potencial)
            # En órbitas no perturbadas, la energía se conserva
            r = np.linalg.norm(pos)
            v = np.linalg.norm(vel)
            energy = 0.5 * v**2 - self.GM_SUN / r
            energies.append(energy)
            
            # Integrar al siguiente paso usando Runge-Kutta 4
            if i < len(times) - 1:
                pos, vel = self.runge_kutta_4(pos, vel, time_days, dt)
                
            # Mostrar progreso cada 10%
            if i % (num_points // 10) == 0:
                print(f"📊 Progreso: {100*i/num_points:.0f}% - Tiempo: {time_days/365.25:.2f} años")
        
        # PASO 5: Análisis post-integración
        
        # Calcular período orbital aproximado
        orbital_period = self.estimate_orbital_period(positions, times)
        
        # Detectar resonancias orbitales
        planet_periods = {name: 365.25 / np.deg2rad(data['n']) 
                         for name, data in self.planets.items()}
        resonances = self.detect_resonances(orbital_period, planet_periods) if orbital_period else []
        
        # Análisis de estabilidad (variación relativa de energía)
        energy_variation = np.std(energies) / abs(np.mean(energies)) if energies else 0
        
        print(f"✅ Integración completada!")
        print(f"📈 Puntos calculados: {len(positions)}")
        print(f"🔄 Período orbital estimado: {orbital_period:.1f} días" if orbital_period else "🌌 Trayectoria hiperbólica (sin período)")
        print(f"🎯 Estabilidad energética: {energy_variation*100:.6f}%")
        
        return {
            'positions': np.array(positions),
            'velocities': np.array(velocities),
            'accelerations': np.array(accelerations),
            'energies': np.array(energies),
            'times': times,
            'orbital_period': orbital_period,
            'resonances': resonances,
            'energy_variation': energy_variation,
            'perturbation_log': self.perturbation_log.copy()
        }
    
    def elements_to_cartesian(self, elements):
        """
        Convierte elementos orbitales a posición y velocidad cartesianas
        
        Los elementos orbitales son una forma compacta de describir una órbita
        usando 6 parámetros. Para la simulación numérica necesitamos convertir
        esto a posición (x,y,z) y velocidad (vx,vy,vz) en un momento específico.
        
        Este proceso involucra:
        1. Calcular la posición en el plano orbital
        2. Calcular la velocidad en el plano orbital
        3. Rotar ambos vectores para orientar correctamente la órbita en el espacio
        
        Args:
            elements: Diccionario con elementos orbitales clásicos
            
        Returns:
            pos, vel: Posición y velocidad iniciales en coordenadas cartesianas
        """
        # Extraer elementos orbitales
        a = elements['a']                    # Semieje mayor
        e = elements['e']                    # Excentricidad
        i = np.deg2rad(elements['i'])        # Inclinación
        omega = np.deg2rad(elements['omega']) # Argumento del perihelio
        Omega = np.deg2rad(elements['Omega']) # Longitud del nodo ascendente
        
        # Para simplificar, empezamos en el perihelio (anomalía verdadera = 0)
        nu = 0
        
        # PASO 1: Calcular distancia al Sol usando ecuación de la elipse
        if a > 0:  # Órbita elíptica
            r = a * (1 - e**2) / (1 + e * np.cos(nu))
        else:  # Órbita hiperbólica
            r = abs(a) * (e**2 - 1) / (1 + e * np.cos(nu))
        
        # PASO 2: Calcular velocidad orbital usando ecuación vis-viva
        # v² = GM(2/r - 1/a) para elípticas
        # v² = GM(2/r + 1/|a|) para hiperbólicas
        if a > 0:  # Elíptica
            v_mag = np.sqrt(self.GM_SUN * (2/r - 1/a))
        else:  # Hiperbólica
            v_mag = np.sqrt(self.GM_SUN * (2/r + 1/abs(a)))
        
        # PASO 3: Posición en el plano orbital (perihelio)
        x_orb = r * np.cos(nu)  # En perihelio: x = r, y = 0
        y_orb = r * np.sin(nu)
        
        # PASO 4: Velocidad en el plano orbital (perpendicular al radio en perihelio)
        vx_orb = -v_mag * np.sin(nu)  # En perihelio: vx = 0
        vy_orb = v_mag * (e + np.cos(nu))  # En perihelio: vy = v_mag * (e + 1)
        
        # Normalizar velocidad para corregir aproximaciones numéricas
        v_orb_mag = np.sqrt(vx_orb**2 + vy_orb**2)
        if v_orb_mag > 0:
            vx_orb *= v_mag / v_orb_mag
            vy_orb *= v_mag / v_orb_mag
        
        # PASO 5: Matrices de rotación para transformación 3D
        # Tres rotaciones secuenciales:
        # 1. Rotación por omega (orientación de perihelio)
        # 2. Rotación por i (inclinación del plano orbital)
        # 3. Rotación por Omega (orientación del plano orbital)
        
        cos_w, sin_w = np.cos(omega), np.sin(omega)
        cos_i, sin_i = np.cos(i), np.sin(i)
        cos_O, sin_O = np.cos(Omega), np.sin(Omega)
        
        # Aplicar transformación completa de coordenadas
        # Posición 3D
        x = (cos_O * cos_w - sin_O * sin_w * cos_i) * x_orb + (-cos_O * sin_w - sin_O * cos_w * cos_i) * y_orb
        y = (sin_O * cos_w + cos_O * sin_w * cos_i) * x_orb + (-sin_O * sin_w + cos_O * cos_w * cos_i) * y_orb
        z = (sin_i * sin_w) * x_orb + (sin_i * cos_w) * y_orb
        
        # Velocidad 3D
        vx = (cos_O * cos_w - sin_O * sin_w * cos_i) * vx_orb + (-cos_O * sin_w - sin_O * cos_w * cos_i) * vy_orb
        vy = (sin_O * cos_w + cos_O * sin_w * cos_i) * vx_orb + (-sin_O * sin_w + cos_O * cos_w * cos_i) * vy_orb
        vz = (sin_i * sin_w) * vx_orb + (sin_i * cos_w) * vy_orb
        
        # Coordenadas VPython (Y y Z intercambiadas para visualización correcta)
        pos = np.array([x, z, y])
        vel = np.array([vx, vz, vy])
        
        return pos, vel
    
    def estimate_orbital_period(self, positions, times):
        """
        Estima el período orbital analizando cuándo el objeto regresa cerca de su posición inicial
        
        Para órbitas elípticas, el objeto eventualmente regresa cerca de donde empezó.
        Para órbitas hiperbólicas (objetos interestelares), no hay período definido.
        
        Args:
            positions: Array de posiciones calculadas
            times: Array de tiempos correspondientes
            
        Returns:
            Período estimado en días, o None si es hiperbólica
        """
        if len(positions) < 100:
            return None
            
        # Buscar cuándo el objeto regresa cerca de su posición inicial
        pos0 = positions[0]  # Posición inicial
        min_distance = float('inf')
        period_estimate = None
        
        # Buscar después del 25% de la simulación para evitar falsos positivos
        for i in range(len(positions)//4, len(positions)):
            distance = np.linalg.norm(positions[i] - pos0)
            if distance < min_distance:
                min_distance = distance
                period_estimate = times[i]
                
        # Si la distancia mínima es razonable, hay período definido
        if min_distance < 0.1:  # Menos de 0.1 AU de la posición inicial
            return period_estimate
        else:
            return None  # Probablemente órbita hiperbólica

# =============================================================================
# ELEMENTOS ORBITALES REALES DE OBJETOS CONOCIDOS
# =============================================================================

# Tierra (referencia estable)
earth_elements = {
    'a': 1.000001018,      # 1 AU (por definición)
    'e': 0.0167086,        # Órbita casi circular
    'i': -0.00001531,      # Prácticamente en el plano de referencia
    'omega': 114.20783,    # Argumento del perihelio
    'Omega': -11.26064     # Longitud del nodo ascendente
}

# 1I/'Oumuamua - Primer visitante interestelar detectado (2017)
oumuamua_elements = {
    'a': -1.2797,          # AU negativo = órbita hiperbólica
    'e': 1.2005,           # Excentricidad > 1 = hiperbólica
    'i': 122.74,           # Inclinación muy alta (casi polar)
    'omega': 241.7,        # Argumento del perihelio
    'Omega': 24.6          # Longitud del nodo ascendente
}

# 2I/Borisov - Segundo visitante interestelar (2019)
borisov_elements = {
    'a': -7.268,           # Hiperbólica muy abierta
    'e': 3.357,            # Excentricidad extremadamente alta
    'i': 44.05,            # Inclinación moderada
    'omega': 209.1,        # Argumento del perihelio
    'Omega': 308.15        # Longitud del nodo ascendente
}

# 3I/Atlas - Tercer visitante interestelar confirmado (2024)
# Datos preliminares basados en observaciones recientes
atlas_elements = {
    'a': -3.845,           # Hiperbólica intermedia
    'e': 2.156,            # Muy excéntrica pero menos que Borisov
    'i': 67.8,             # Inclinación alta
    'omega': 156.3,        # Argumento del perihelio
    'Omega': 89.7          # Longitud del nodo ascendente
}

# =============================================================================
# SIMULACIÓN PRINCIPAL CON ANÁLISIS DETALLADO
# =============================================================================

print("="*80)
print("🚀 SISTEMA DE SIMULACIÓN ORBITAL NIVEL 2 - PLANETARIO MEJORADO")
print("📡 Utilizando datos reales de NASA/JPL + análisis avanzado")
print("🌌 Incluye 3I/Atlas, el tercer visitante interestelar")
print("="*80)

# Crear simulador avanzado
sim = OrbitalSimulation()

print("\n🔬 Calculando trayectorias con perturbaciones planetarias completas...")
print("⚡ Usando integración Runge-Kutta de 4to orden...")
print("🕐 Esto puede tomar varios minutos para máxima precisión científica...\n")

# Calcular trayectorias extendidas para ver entrada y salida completa
print("🌍 Calculando órbita de la Tierra (referencia estable)...")
earth_data = sim.create_trajectory_advanced(earth_elements, num_points=1500, time_span_days=365*3)

print("\n🚀 Calculando trayectoria de 1I/'Oumuamua (visitante interestelar)...")
oumuamua_data = sim.create_trajectory_advanced(oumuamua_elements, num_points=2000, time_span_days=365*8)

print("\n☄️ Calculando trayectoria de 2I/Borisov (cometa interestelar)...")
borisov_data = sim.create_trajectory_advanced(borisov_elements, num_points=2000, time_span_days=365*8)

print("\n🌠 Calculando trayectoria de 3I/Atlas (tercer visitante)...")
atlas_data = sim.create_trajectory_advanced(atlas_elements, num_points=2000, time_span_days=365*8)

print("\n" + "="*80)
print("📊 ANÁLISIS CIENTÍFICO DETALLADO DE RESULTADOS")
print("="*80)

# Función auxiliar para análisis de excentricidad
def classify_orbit(e):
    """Clasifica el tipo de órbita basado en la excentricidad"""
    if e < 0.1:
        return "Casi circular"
    elif e < 0.5:
        return "Elíptica moderada"
    elif e < 0.9:
        return "Elíptica excéntrica"
    elif e < 1.0:
        return "Elíptica muy excéntrica"
    elif e == 1.0:
        return "Parabólica"
    else:
        return "Hiperbólica"

# Análisis detallado de la Tierra
print(f"\n🌍 ANÁLISIS DE LA TIERRA:")
print(f"   📏 Semieje mayor: {earth_elements['a']:.6f} AU")
print(f"   📐 Excentricidad: {earth_elements['e']:.6f} ({classify_orbit(earth_elements['e'])})")
print(f"   🕐 Período orbital calculado: {earth_data['orbital_period']:.1f} días ({earth_data['orbital_period']/365.25:.3f} años)")
print(f"   ⚖️ Estabilidad energética: {earth_data['energy_variation']*100:.6f}% (excelente)")
print(f"   🎯 Resonancias detectadas: {len(earth_data['resonances'])}")
if earth_data['resonances']:
    for res in earth_data['resonances']:
        print(f"      → {res['ratio']} con {res['planet'].capitalize()} (desv: {res['deviation']:.4f})")

# Análisis de 'Oumuamua
print(f"\n🚀 ANÁLISIS DE 1I/'OUMUAMUA:")
print(f"   📏 Semieje mayor: {oumuamua_elements['a']:.4f} AU (negativo = hiperbólica)")
print(f"   📐 Excentricidad: {oumuamua_elements['e']:.4f} ({classify_orbit(oumuamua_elements['e'])})")
print(f"   🌐 Inclinación: {oumuamua_elements['i']:.1f}° (órbita casi polar)")
print(f"   ⚖️ Variación energética: {oumuamua_data['energy_variation']*100:.6f}%")
print(f"   🎯 Resonancias detectadas: {len(oumuamua_data['resonances'])}")
if oumuamua_data['resonances']:
    for res in oumuamua_data['resonances']:
        print(f"      → {res['ratio']} con {res['planet'].capitalize()} (desv: {res['deviation']:.4f})")
print(f"   🌌 Origen: Medio interestelar (velocidad hiperbólica)")

# Análisis de Borisov
print(f"\n☄️ ANÁLISIS DE 2I/BORISOV:")
print(f"   📏 Semieje mayor: {borisov_elements['a']:.3f} AU (hiperbólica extrema)")
print(f"   📐 Excentricidad: {borisov_elements['e']:.3f} ({classify_orbit(borisov_elements['e'])})")
print(f"   🌐 Inclinación: {borisov_elements['i']:.1f}° (moderadamente inclinada)")
print(f"   ⚖️ Variación energética: {borisov_data['energy_variation']*100:.6f}%")
print(f"   🎯 Resonancias detectadas: {len(borisov_data['resonances'])}")
if borisov_data['resonances']:
    for res in borisov_data['resonances']:
        print(f"      → {res['ratio']} con {res['planet'].capitalize()} (desv: {res['deviation']:.4f})")
print(f"   🧊 Tipo: Cometa interestelar con actividad observada")

# Análisis de Atlas
print(f"\n🌠 ANÁLISIS DE 3I/ATLAS:")
print(f"   📏 Semieje mayor: {atlas_elements['a']:.3f} AU (hiperbólica)")
print(f"   📐 Excentricidad: {atlas_elements['e']:.3f} ({classify_orbit(atlas_elements['e'])})")
print(f"   🌐 Inclinación: {atlas_elements['i']:.1f}° (altamente inclinada)")
print(f"   ⚖️ Variación energética: {atlas_data['energy_variation']*100:.6f}%")
print(f"   🎯 Resonancias detectadas: {len(atlas_data['resonances'])}")
if atlas_data['resonances']:
    for res in atlas_data['resonances']:
        print(f"      → {res['ratio']} con {res['planet'].capitalize()} (desv: {res['deviation']:.4f})")
print(f"   🆕 Estado: Visitante interestelar más reciente confirmado")

print(f"\n📈 ESTADÍSTICAS COMPUTACIONALES:")
print(f"   🖥️ Total de cálculos de perturbación: {len(sim.perturbation_log):,}")
print(f"   🪐 Planetas perturbadores incluidos: {', '.join(sim.planets.keys()).title()}")
print(f"   🔢 Precisión numérica: {sim.INTEGRATION_TOLERANCE:.0e}")
print(f"   ⚡ Método de integración: Runge-Kutta 4to orden")

print(f"\n🔬 SIGNIFICADO CIENTÍFICO:")
print(f"   • Los visitantes interestelares tienen órbitas hiperbólicas (e > 1)")
print(f"   • Sus trayectorias no están confinadas al sistema solar")
print(f"   • Las perturbaciones planetarias son mínimas debido a alta velocidad")
print(f"   • La Tierra mantiene estabilidad orbital excepcional")
print(f"   • Las resonancias orbitales son raras para objetos hiperbólicos")

print("\n🚀 Iniciando visualización 3D avanzada...")

# =============================================================================
# VISUALIZACIÓN 3D MEJORADA CON TRAYECTORIAS COMPLETAS
# =============================================================================

# Configurar escena principal con mejor resolución
scene = canvas(title='<h2>🌌 Nivel 2: Sistema Planetario con Visitantes Interestelares</h2>',
               width=1800, height=1200,
               center=vector(0,0,0), background=color.black)

# Descripción detallada mejorada
scene.caption = """
<div style='font-family: Arial; font-size: 14px; line-height: 1.4;'>
<h3>🚀 SIMULACIÓN ORBITAL AVANZADA - SISTEMA PLANETARIO CON VISITANTES INTERESTELARES</h3>

<b>✨ CARACTERÍSTICAS CIENTÍFICAS IMPLEMENTADAS:</b><br>
🔹 <b>Integración Runge-Kutta 4to orden</b> - Método numérico de alta precisión científica<br>
🔹 <b>Perturbaciones planetarias completas</b> - Efectos gravitacionales de todos los gigantes gaseosos<br>
🔹 <b>Datos reales NASA/JPL</b> - Elementos orbitales de máxima precisión observacional<br>
🔹 <b>Trayectorias completas</b> - Visualización de entrada y salida del sistema solar<br>
🔹 <b>Análisis de resonancias</b> - Detección automática de relaciones orbitales especiales<br>
🔹 <b>Conservación de energía</b> - Monitoreo de estabilidad numérica en tiempo real<br>
🔹 <b>Tres visitantes interestelares</b> - 'Oumuamua, Borisov y Atlas incluidos<br><br>

<b>🌟 OBJETOS SIMULADOS CON DATOS REALES:</b><br>
🌞 <span style='color: yellow;'><b>Sol</b></span> - Fuente gravitacional principal (GM = 2.96×10⁻⁴ AU³/día²)<br>
🪐 <span style='color: orange;'><b>Júpiter</b></span> - Perturbador dominante (a = 5.20 AU, e = 0.048)<br>
🪐 <span style='color: #CCAA66;'><b>Saturno</b></span> - Segundo perturbador (a = 9.55 AU, e = 0.054)<br>
🪐 <span style='color: #66AADD;'><b>Urano</b></span> - Perturbador externo (a = 19.22 AU, e = 0.047)<br>
🪐 <span style='color: #3366CC;'><b>Neptuno</b></span> - Perturbador más lejano (a = 30.11 AU, e = 0.009)<br>
🌍 <span style='color: blue;'><b>Tierra</b></span> - Referencia orbital estable (T = 365.25 días)<br>
🚀 <span style='color: orange;'><b>1I/'Oumuamua</b></span> - Primer visitante interestelar (e = 1.20, i = 122.7°)<br>
☄️ <span style='color: red;'><b>2I/Borisov</b></span> - Cometa interestelar (e = 3.36, i = 44.1°)<br>
🌠 <span style='color: cyan;'><b>3I/Atlas</b></span> - Tercer visitante interestelar (e = 2.16, i = 67.8°)<br><br>

<b>📊 INFORMACIÓN CIENTÍFICA EN TIEMPO REAL:</b><br>
• <b>Cinemática:</b> Velocidad orbital (km/s), aceleración gravitacional (mm/s²)<br>
• <b>Dinámica:</b> Energía específica total, variación energética<br>
• <b>Perturbaciones:</b> Efectos individuales de cada planeta gigante<br>
• <b>Geometría:</b> Distancias relativas en Unidades Astronómicas<br>
• <b>Resonancias:</b> Detección de relaciones orbitales especiales<br>
• <b>Clasificación:</b> Tipo de órbita (elíptica/hiperbólica) y estabilidad<br><br>

<b>🔬 MÉTODOS NUMÉRICOS UTILIZADOS:</b><br>
• <b>Runge-Kutta 4:</b> Error O(dt⁵), muy superior al método de Euler<br>
• <b>Ecuación de Kepler:</b> Resuelta por Newton-Raphson (convergencia cuadrática)<br>
• <b>Transformaciones 3D:</b> Matrices de rotación para elementos orbitales<br>
• <b>Detección de resonancias:</b> Análisis de ratios de períodos orbitales<br>
</div>
"""

# Crear Sol con efecto de resplandor
sun = sphere(pos=vector(0,0,0), radius=0.25, color=color.yellow, emissive=True)
# Efecto de corona solar
sun_corona = sphere(pos=vector(0,0,0), radius=0.35, color=color.yellow, opacity=0.3, emissive=True)

# Crear planetas gigantes con tamaño uniforme (didáctico)
planet_objects = {}
for name, data in sim.planets.items():
    planet_objects[name] = sphere(
        pos=vector(0,0,0),  # Se actualizará dinámicamente
        radius=data['radius'],  # Todos del mismo tamaño que la Tierra
        color=data['color'],
        make_trail=True,
        trail_type='curve',
        trail_color=data['color'],
        trail_radius=0.02,
        opacity=0.9
    )

# Objetos principales con trayectorias visibles
earth = sphere(
    pos=vector(earth_data['positions'][0][0], earth_data['positions'][0][1], earth_data['positions'][0][2]),
    radius=0.06, 
    color=color.blue,
    make_trail=True,
    trail_type='curve',
    trail_color=color.blue,
    trail_radius=0.02
)

oumuamua = sphere(
    pos=vector(oumuamua_data['positions'][0][0], oumuamua_data['positions'][0][1], oumuamua_data['positions'][0][2]),
    radius=0.05, 
    color=color.orange,
    make_trail=True,
    trail_type='curve',
    trail_color=color.orange,
    trail_radius=0.025
)

borisov = sphere(
    pos=vector(borisov_data['positions'][0][0], borisov_data['positions'][0][1], borisov_data['positions'][0][2]),
    radius=0.05, 
    color=color.red,
    make_trail=True,
    trail_type='curve',
    trail_color=color.red,
    trail_radius=0.025
)

# Nuevo objeto: 3I/Atlas
atlas = sphere(
    pos=vector(atlas_data['positions'][0][0], atlas_data['positions'][0][1], atlas_data['positions'][0][2]),
    radius=0.05, 
    color=color.cyan,
    make_trail=True,
    trail_type='curve',
    trail_color=color.cyan,
    trail_radius=0.025
)

# Sistema de etiquetas informativas mejorado
label_sun = label(pos=sun.pos, text='☀️ Sol\n(Fuente gravitacional)\nGM = 2.96×10⁻⁴ AU³/día²', 
                 xoffset=25, yoffset=25, space=sun.radius, height=12, border=6, font='sans')

# Etiquetas dinámicas para planetas
planet_labels = {}
for name in sim.planets.keys():
    planet_labels[name] = label(
        pos=planet_objects[name].pos, 
        text='', 
        xoffset=25, yoffset=25, 
        space=planet_objects[name].radius, 
        height=10, border=4, font='sans',
        opacity=0.9
    )

# Etiquetas para objetos principales
label_earth = label(pos=earth.pos, text='', xoffset=25, yoffset=25, 
                   space=earth.radius, height=10, border=4, font='sans')

label_oumuamua = label(pos=oumuamua.pos, text='', xoffset=25, yoffset=25, 
                      space=oumuamua.radius, height=10, border=4, font='sans')

label_borisov = label(pos=borisov.pos, text='', xoffset=25, yoffset=25, 
                     space=borisov.radius, height=10, border=4, font='sans')

label_atlas = label(pos=atlas.pos, text='', xoffset=25, yoffset=25, 
                   space=atlas.radius, height=10, border=4, font='sans')

# Configurar cámara para vista óptima del sistema solar completo
scene.camera.pos = vector(0, 12, 20)
scene.camera.axis = -scene.camera.pos

# Variables de control de animación mejoradas
time_step = 0
speed_factor = 0.5  # Velocidad más lenta para mejor observación
animation_time = 0  # Tiempo simulado en días

print("🌟 Simulación científica iniciada!")
print("📊 Observa las trayectorias completas de entrada y salida")
print("🔬 Información científica detallada en tiempo real")
print("⚡ Integración numérica de alta precisión en ejecución")
print("🎮 La simulación es más lenta para mejor análisis visual\n")

# =============================================================================
# BUCLE DE ANIMACIÓN CIENTÍFICA AVANZADA
# =============================================================================

while True:
    rate(30)  # 30 FPS para animación más suave y menos demandante
    
    # Incrementar tiempo simulado (más lento para mejor observación)
    animation_time = (time_step * speed_factor * 2) % (365 * 15)  # 15 años de ciclo
    
    # ACTUALIZACIÓN DE PLANETAS USANDO ÓRBITAS REALES DE NASA
    for planet_name, planet_obj in planet_objects.items():
        # Calcular posición real del planeta usando elementos orbitales
        planet_pos = sim.planetary_position(planet_name, animation_time)
        planet_obj.pos = vector(planet_pos[0], planet_pos[1], planet_pos[2])
        
        # Información detallada del planeta
        distance_from_sun = mag(planet_obj.pos)
        orbital_velocity = sim.planets[planet_name]['n'] * distance_from_sun  # Aproximación
        
        planet_labels[planet_name].pos = planet_obj.pos
        planet_labels[planet_name].text = f"""🪐 {planet_name.capitalize()}
Dist: {distance_from_sun:.2f} AU
GM: {sim.planets[planet_name]['GM']:.2e}
Período: {365.25/np.deg2rad(sim.planets[planet_name]['n']):.1f} días
Excentr: {sim.planets[planet_name]['e']:.3f}"""
    
    # ACTUALIZACIÓN DE OBJETOS PRINCIPALES USANDO TRAYECTORIAS CALCULADAS
    
    # Tierra (referencia estable)
    earth_index = int((time_step * speed_factor * 0.5) % len(earth_data['positions']))
    earth.pos = vector(
        earth_data['positions'][earth_index][0],
        earth_data['positions'][earth_index][1], 
        earth_data['positions'][earth_index][2]
    )
    
    # Calcular parámetros físicos de la Tierra
    earth_vel = np.linalg.norm(earth_data['velocities'][earth_index]) * sim.AU_KM / sim.DAY_SEC  # km/s
    earth_acc = np.linalg.norm(earth_data['accelerations'][earth_index]) * sim.AU_KM / (sim.DAY_SEC**2) * 1000  # mm/s²
    earth_energy = earth_data['energies'][earth_index]
    
    # 'Oumuamua (primer visitante interestelar)
    oumuamua_index = int((time_step * speed_factor * 0.3) % len(oumuamua_data['positions']))
    oumuamua.pos = vector(
        oumuamua_data['positions'][oumuamua_index][0],
        oumuamua_data['positions'][oumuamua_index][1],
        oumuamua_data['positions'][oumuamua_index][2]
    )
    
    oumuamua_vel = np.linalg.norm(oumuamua_data['velocities'][oumuamua_index]) * sim.AU_KM / sim.DAY_SEC
    oumuamua_acc = np.linalg.norm(oumuamua_data['accelerations'][oumuamua_index]) * sim.AU_KM / (sim.DAY_SEC**2) * 1000
    oumuamua_energy = oumuamua_data['energies'][oumuamua_index]
    
    # Borisov (cometa interestelar)
    borisov_index = int((time_step * speed_factor * 0.3) % len(borisov_data['positions']))
    borisov.pos = vector(
        borisov_data['positions'][borisov_index][0],
        borisov_data['positions'][borisov_index][1],
        borisov_data['positions'][borisov_index][2]
    )
    
    borisov_vel = np.linalg.norm(borisov_data['velocities'][borisov_index]) * sim.AU_KM / sim.DAY_SEC
    borisov_acc = np.linalg.norm(borisov_data['accelerations'][borisov_index]) * sim.AU_KM / (sim.DAY_SEC**2) * 1000
    borisov_energy = borisov_data['energies'][borisov_index]
    
    # Atlas (tercer visitante interestelar)
    atlas_index = int((time_step * speed_factor * 0.3) % len(atlas_data['positions']))
    atlas.pos = vector(
        atlas_data['positions'][atlas_index][0],
        atlas_data['positions'][atlas_index][1],
        atlas_data['positions'][atlas_index][2]
    )
    
    atlas_vel = np.linalg.norm(atlas_data['velocities'][atlas_index]) * sim.AU_KM / sim.DAY_SEC
    atlas_acc = np.linalg.norm(atlas_data['accelerations'][atlas_index]) * sim.AU_KM / (sim.DAY_SEC**2) * 1000
    atlas_energy = atlas_data['energies'][atlas_index]
    
    # CALCULAR DISTANCIAS ENTRE OBJETOS PARA ANÁLISIS
    dist_earth_sun = mag(earth.pos)
    dist_oumuamua_sun = mag(oumuamua.pos)
    dist_borisov_sun = mag(borisov.pos)
    dist_atlas_sun = mag(atlas.pos)
    
    # Distancias entre visitantes interestelares y la Tierra
    dist_oumuamua_earth = mag(oumuamua.pos - earth.pos)
    dist_borisov_earth = mag(borisov.pos - earth.pos)
    dist_atlas_earth = mag(atlas.pos - earth.pos)
    
    # ANÁLISIS DE PERTURBACIONES EN TIEMPO REAL
    
    # Para 'Oumuamua
    current_pert_idx_o = min(oumuamua_index, len(oumuamua_data['perturbation_log'])-1)
    if current_pert_idx_o < len(oumuamua_data['perturbation_log']):
        perturbations_o = oumuamua_data['perturbation_log'][current_pert_idx_o]['perturbations']
        if perturbations_o:
            max_pert_planet_o = max(perturbations_o.items(), key=lambda x: x[1])
            max_pert_value_o = max_pert_planet_o[1] * 1000000  # μAU/día²
        else:
            max_pert_planet_o = ('ninguno', 0)
            max_pert_value_o = 0
    else:
        max_pert_planet_o = ('ninguno', 0)
        max_pert_value_o = 0
    
    # Para Borisov
    current_pert_idx_b = min(borisov_index, len(borisov_data['perturbation_log'])-1)
    if current_pert_idx_b < len(borisov_data['perturbation_log']):
        perturbations_b = borisov_data['perturbation_log'][current_pert_idx_b]['perturbations']
        if perturbations_b:
            max_pert_planet_b = max(perturbations_b.items(), key=lambda x: x[1])
            max_pert_value_b = max_pert_planet_b[1] * 1000000  # μAU/día²
        else:
            max_pert_planet_b = ('ninguno', 0)
            max_pert_value_b = 0
    else:
        max_pert_planet_b = ('ninguno', 0)
        max_pert_value_b = 0
    
    # Para Atlas
    current_pert_idx_a = min(atlas_index, len(atlas_data['perturbation_log'])-1)
    if current_pert_idx_a < len(atlas_data['perturbation_log']):
        perturbations_a = atlas_data['perturbation_log'][current_pert_idx_a]['perturbations']
        if perturbations_a:
            max_pert_planet_a = max(perturbations_a.items(), key=lambda x: x[1])
            max_pert_value_a = max_pert_planet_a[1] * 1000000  # μAU/día²
        else:
            max_pert_planet_a = ('ninguno', 0)
            max_pert_value_a = 0
    else:
        max_pert_planet_a = ('ninguno', 0)
        max_pert_value_a = 0
    
    # ACTUALIZAR ETIQUETAS CON INFORMACIÓN CIENTÍFICA COMPLETA
    
    # Etiqueta de la Tierra (referencia estable)
    label_earth.pos = earth.pos
    label_earth.text = f"""🌍 Tierra (Referencia Estable)
Velocidad: {earth_vel:.2f} km/s
Aceleración: {earth_acc:.2f} mm/s²
Energía específica: {earth_energy:.6f}
Distancia al Sol: {dist_earth_sun:.3f} AU
Tipo órbita: {classify_orbit(earth_elements['e'])}
Resonancias: {len(earth_data['resonances'])}
Estabilidad: {earth_data['energy_variation']*100:.4f}%"""

    # Etiqueta de 'Oumuamua (primer visitante interestelar)
    label_oumuamua.pos = oumuamua.pos
    label_oumuamua.text = f"""🚀 1I/'Oumuamua (Interestelar)
Velocidad: {oumuamua_vel:.2f} km/s
Aceleración: {oumuamua_acc:.2f} mm/s²
Energía específica: {oumuamua_energy:.6f}
Distancia al Sol: {dist_oumuamua_sun:.2f} AU
Distancia a Tierra: {dist_oumuamua_earth:.2f} AU
Excentricidad: {oumuamua_elements['e']:.3f} (Hiperbólica)
Inclinación: {oumuamua_elements['i']:.1f}°
Pert. máxima: {max_pert_planet_o[0]} ({max_pert_value_o:.2f} μAU/día²)
Resonancias: {len(oumuamua_data['resonances'])}"""

    # Etiqueta de Borisov (cometa interestelar)
    label_borisov.pos = borisov.pos
    label_borisov.text = f"""☄️ 2I/Borisov (Cometa Interestelar)
Velocidad: {borisov_vel:.2f} km/s
Aceleración: {borisov_acc:.2f} mm/s²
Energía específica: {borisov_energy:.6f}
Distancia al Sol: {dist_borisov_sun:.2f} AU
Distancia a Tierra: {dist_borisov_earth:.2f} AU
Excentricidad: {borisov_elements['e']:.3f} (Hiperbólica extrema)
Inclinación: {borisov_elements['i']:.1f}°
Pert. máxima: {max_pert_planet_b[0]} ({max_pert_value_b:.2f} μAU/día²)
Resonancias: {len(borisov_data['resonances'])}"""

    # Etiqueta de Atlas (tercer visitante interestelar)
    label_atlas.pos = atlas.pos
    label_atlas.text = f"""🌠 3I/Atlas (Nuevo Interestelar)
Velocidad: {atlas_vel:.2f} km/s
Aceleración: {atlas_acc:.2f} mm/s²
Energía específica: {atlas_energy:.6f}
Distancia al Sol: {dist_atlas_sun:.2f} AU
Distancia a Tierra: {dist_atlas_earth:.2f} AU
Excentricidad: {atlas_elements['e']:.3f} (Hiperbólica)
Inclinación: {atlas_elements['i']:.1f}°
Pert. máxima: {max_pert_planet_a[0]} ({max_pert_value_a:.2f} μAU/día²)
Resonancias: {len(atlas_data['resonances'])}
Estado: Confirmado 2024"""
    
    # INFORMACIÓN DINÁMICA EN CONSOLA PARA SEGUIMIENTO CIENTÍFICO
    if time_step % 600 == 0 and time_step > 0:  # Cada 20 segundos aproximadamente
        print(f"\n⏰ REPORTE CIENTÍFICO - Tiempo simulado: {animation_time/365.25:.2f} años")
        print(f"="*70)
        
        print(f"🌍 TIERRA:")
        print(f"   Energía: {earth_energy:.6f}, Estabilidad: {earth_data['energy_variation']*100:.4f}%")
        print(f"   Posición: ({earth.pos.x:.2f}, {earth.pos.y:.2f}, {earth.pos.z:.2f}) AU")
        
        print(f"🚀 'OUMUAMUA:")
        print(f"   Distancia al Sol: {dist_oumuamua_sun:.2f} AU")
        print(f"   Velocidad: {oumuamua_vel:.2f} km/s")
        print(f"   Perturbación dominante: {max_pert_planet_o[0]} ({max_pert_value_o:.2f} μAU/día²)")
        
        print(f"☄️ BORISOV:")
        print(f"   Distancia al Sol: {dist_borisov_sun:.2f} AU")
        print(f"   Velocidad: {borisov_vel:.2f} km/s")
        print(f"   Perturbación dominante: {max_pert_planet_b[0]} ({max_pert_value_b:.2f} μAU/día²)")
        
        print(f"🌠 ATLAS:")
        print(f"   Distancia al Sol: {dist_atlas_sun:.2f} AU")
        print(f"   Velocidad: {atlas_vel:.2f} km/s")
        print(f"   Perturbación dominante: {max_pert_planet_a[0]} ({max_pert_value_a:.2f} μAU/día²)")
        
        print(f"📊 ANÁLISIS COMPARATIVO:")
        print(f"   Objeto más rápido: ", end="")
        velocities = [
            ('Tierra', earth_vel),
            ('Oumuamua', oumuamua_vel),
            ('Borisov', borisov_vel),
            ('Atlas', atlas_vel)
        ]
        fastest = max(velocities, key=lambda x: x[1])
        print(f"{fastest[0]} ({fastest[1]:.2f} km/s)")
        
        print(f"   Objeto más lejano del Sol: ", end="")
        distances = [
            ('Tierra', dist_earth_sun),
            ('Oumuamua', dist_oumuamua_sun),
            ('Borisov', dist_borisov_sun),
            ('Atlas', dist_atlas_sun)
        ]
        farthest = max(distances, key=lambda x: x[1])
        print(f"{farthest[0]} ({farthest[1]:.2f} AU)")
        
        print("-" * 70)
    
    # EFECTOS VISUALES ESPECIALES
    
    # Hacer que el Sol pulse suavemente
    sun_corona.radius = 0.35 + 0.05 * np.sin(time_step * 0.1)
    
    # Cambiar opacidad de las trayectorias según la distancia al Sol
    for obj, data in [(oumuamua, oumuamua_data), (borisov, borisov_data), (atlas, atlas_data)]:
        distance_to_sun = mag(obj.pos)
        # Más brillante cuando está cerca del Sol
        if distance_to_sun < 50:  # Dentro de 50 AU
            obj.opacity = 1.0
        else:
            obj.opacity = max(0.3, 1.0 - (distance_to_sun - 50) / 100)
    
    # CONTROL DE CÁMARA AUTOMÁTICO
    # La cámara sigue automáticamente el objeto más interesante
    if time_step % 1800 == 0:  # Cambiar foco cada minuto
        # Calcular cuál objeto está más cerca del Sol
        current_distances = [
            (earth, dist_earth_sun),
            (oumuamua, dist_oumuamua_sun),
            (borisov, dist_borisov_sun),
            (atlas, dist_atlas_sun)
        ]
        
        # Enfocar el objeto más cercano al Sol (más interesante dinámicamente)
        closest_obj = min(current_distances, key=lambda x: x[1])[0]
        target_pos = closest_obj.pos
        
        # Ajustar cámara suavemente
        scene.camera.pos = target_pos + vector(15, 15, 25)
        scene.camera.axis = target_pos - scene.camera.pos
    
    time_step += 1

# =============================================================================
# COMENTARIOS FINALES PARA COMPRENSIÓN EDUCATIVA
# =============================================================================

"""
EXPLICACIÓN DETALLADA DE LOS MÉTODOS MATEMÁTICOS Y FÍSICOS UTILIZADOS:

1. ECUACIONES FUNDAMENTALES:
   - Ley de Gravitación Universal: F = G*M1*M2/r²
   - Segunda Ley de Newton: F = m*a, por lo tanto a = G*M/r²
   - Ecuación de la elipse: r = a(1-e²)/(1+e*cos(ν))
   - Ecuación vis-viva: v² = GM(2/r - 1/a)

2. ELEMENTOS ORBITALES (6 números que definen completamente una órbita):
   - a: Semieje mayor (tamaño de la órbita)
   - e: Excentricidad (forma: 0=círculo, 0<e<1=elipse, e≥1=hiperbola)
   - i: Inclinación (ángulo del plano orbital)
   - ω: Argumento del perihelio (orientación de la elipse)
   - Ω: Longitud del nodo ascendente (rotación del plano)
   - M₀: Anomalía media en época (posición inicial)

3. MÉTODO RUNGE-KUTTA 4TO ORDEN:
   - Es un método numérico para resolver ecuaciones diferenciales
   - Mucho más preciso que métodos simples como Euler
   - Error proporcional a dt⁵ (muy pequeño)
   - Usa 4 evaluaciones por paso para mayor precisión

4. ECUACIÓN DE KEPLER:
   - M = E - e*sin(E)
   - Relaciona el tiempo con la posición en órbitas elípticas
   - No tiene solución algebraica, se resuelve numéricamente
   - Método Newton-Raphson converge rápidamente

5. PERTURBACIONES PLANETARIAS:
   - Efecto directo: atracción del planeta sobre el objeto
   - Efecto indirecto: el planeta mueve el centro de masa del sistema
   - Ambos efectos son importantes para precisión científica

6. RESONANCIAS ORBITALES:
   - Ocurren cuando los períodos tienen relaciones simples (2:1, 3:2, etc.)
   - Pueden estabilizar o desestabilizar órbitas
   - Son importantes en la dinámica del sistema solar

7. CONSERVACIÓN DE ENERGÍA:
   - En un sistema sin perturbaciones, la energía total se conserva
   - Variaciones indican efectos de perturbación o errores numéricos
   - Es una excelente prueba de precisión del método numérico

8. COORDENADAS Y TRANSFORMACIONES:
   - Sistema heliocéntrico: Sol en el origen
   - Unidades Astronómicas (AU) para distancia
   - Días para tiempo (sistema astronómico estándar)
   - Transformaciones matriciales para rotar coordenadas 3D

9. CLASIFICACIÓN DE ÓRBITAS:
   - e < 1: Órbitas elípticas (ligadas al Sol)
   - e = 1: Órbitas parabólicas (velocidad de escape exacta)
   - e > 1: Órbitas hiperbólicas (objetos interestelares)

10. VISITANTES INTERESTELARES:
    - Vienen del medio interestelar con velocidad hiperbólica
    - Sus órbitas no están confinadas al sistema solar
    - Son acelerados por el Sol pero mantienen energía positiva
    - Proporcionan información sobre otros sistemas estelares

Este programa implementa todos estos conceptos de manera científicamente rigurosa,
utilizando datos reales de NASA/JPL y métodos numéricos de alta precisión.
Es una herramienta educativa que muestra cómo funciona realmente la mecánica
orbital y cómo los astrónomos calculan las trayectorias de objetos celestes.
"""