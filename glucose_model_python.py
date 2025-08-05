import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import pandas as pd
from matplotlib.widgets import Slider, Button
from typing import Dict, List, Tuple, Optional

class GlucoseMinimalModel:
    """
    Modelo mínimo para la regulación de la glucosa utilizando solo mediciones de glucosa.
    
    El modelo se basa en un sistema monocompartimental con absorción de primer orden:
    
    dG/dt = -Sg * G + D(t)
    D(t) = D0 * k * exp(-k*t)
    
    Parámetros:
    -----------
    G0 : float
        Concentración basal de glucosa (mg/dL)
    Sg : float
        Efectividad de la glucosa (min^-1)
    D0 : float
        Magnitud de la carga de glucosa (mg/dL)
    k : float
        Constante de tasa de absorción (min^-1)
    """
    
    def __init__(self, G0=95, Sg=0.005, D0=100, k=0.03):
        """Inicializa el modelo con parámetros predeterminados o especificados."""
        self.G0 = G0  # Glucosa basal (mg/dL)
        self.Sg = Sg  # Efectividad de la glucosa (min^-1)
        self.D0 = D0  # Magnitud de la carga de glucosa (mg/dL)
        self.k = k    # Constante de tasa de absorción (min^-1)
        
        # Diccionario para almacenar parámetros
        self.params = {
            'G0': self.G0,
            'Sg': self.Sg,
            'D0': self.D0,
            'k': self.k
        }
    
    def update_params(self, params_dict):
        """Actualiza los parámetros del modelo desde un diccionario."""
        for key, value in params_dict.items():
            if key in self.params:
                self.params[key] = value
                setattr(self, key, value)
    
    def simulate(self, times):
        """
        Simula la curva de glucosa para puntos de tiempo dados.
        
        Parámetros:
        -----------
        times : numpy.ndarray
            Arreglo de puntos de tiempo (minutos)
            
        Retorna:
        --------
        numpy.ndarray
            Concentraciones de glucosa predichas
        """
        G0, Sg, D0, k = self.G0, self.Sg, self.D0, self.k
        
        # Calcula las concentraciones de glucosa
        glucose = np.zeros_like(times, dtype=float)
        
        # Maneja el caso especial cuando Sg ≈ k
        if abs(Sg - k) < 1e-6:
            for i, t in enumerate(times):
                glucose[i] = G0 * np.exp(-Sg * t) + D0 * k * t * np.exp(-Sg * t)
        else:
            for i, t in enumerate(times):
                glucose[i] = G0 * np.exp(-Sg * t) + (D0 * k / (Sg - k)) * (np.exp(-k * t) - np.exp(-Sg * t))
        
        return glucose
    
    def get_components(self, times):
        """
        Obtiene los componentes basal y de absorción de la curva de glucosa.
        
        Parámetros:
        -----------
        times : numpy.ndarray
            Arreglo de puntos de tiempo (minutos)
            
        Retorna:
        --------
        Tuple[numpy.ndarray, numpy.ndarray]
            Arreglos de componentes basal y de absorción
        """
        G0, Sg, D0, k = self.G0, self.Sg, self.D0, self.k
        
        # Calcula los componentes
        basal_component = G0 * np.exp(-Sg * times)
        
        absorption_component = np.zeros_like(times, dtype=float)
        if abs(Sg - k) < 1e-6:
            absorption_component = D0 * k * times * np.exp(-Sg * times)
        else:
            absorption_component = (D0 * k / (Sg - k)) * (np.exp(-k * times) - np.exp(-Sg * times))
        
        return basal_component, absorption_component
    
    def calculate_metrics(self):
        """
        Calcula métricas fisiológicas basadas en los parámetros del modelo.
        
        Retorna:
        --------
        Dict[str, float]
            Diccionario con métricas fisiológicas
        """
        # Semividas
        elimination_half_life = np.log(2) / self.Sg
        absorption_half_life = np.log(2) / self.k
        
        return {
            'elimination_half_life': elimination_half_life,
            'absorption_half_life': absorption_half_life
        }
    
    def calculate_D0(self, glucose_given_g: float, rat_weight_g: float) -> float:
        """
        Calcula D0 basado en la glucosa administrada y el peso del ratón.

        Parámetros:
        -----------
        glucose_given_g : float
            Cantidad de glucosa administrada (en gramos).
        rat_weight_g : float
            Peso del ratón (en gramos).

        Retorna:
        --------
        float
            D0 calculado (en mg/dL).
        """
        # Convertir glucosa administrada a miligramos
        glucose_given_mg = glucose_given_g * 1000

        # Estimar el volumen sanguíneo como el 6% del peso del ratón
        blood_volume_dl = (rat_weight_g * 0.06) / 100  # Convertir a decilitros

        # Calcular D0
        D0 = glucose_given_mg / blood_volume_dl
        return D0

    def fit(self, observed_times, observed_glucose, bounds, glucose_given_g=None, rat_weight_g=None):
        """
        Ajusta el modelo a los datos observados, calculando D0 a partir de datos experimentales.

        Parámetros:
        -----------
        observed_times : numpy.ndarray
            Puntos de tiempo de los datos observados (minutos).
        observed_glucose : numpy.ndarray
            Concentraciones de glucosa observadas (mg/dL).
        bounds : Optional[Dict]
            Límites para los parámetros durante la optimización.
        glucose_given_g : Optional[float]
            Cantidad de glucosa administrada (en gramos).
        rat_weight_g : Optional[float]
            Peso del ratón (en gramos).

        Retorna:
        --------
        Dict
            Diccionario con los resultados de la optimización.
        """
        # Calcular D0 si se proporcionan datos experimentales
        if glucose_given_g is not None and rat_weight_g is not None:
            self.D0 = self.calculate_D0(glucose_given_g, rat_weight_g)

        # Límites predeterminados si no se proporcionan
        if bounds is None:
            bounds = {
                'G0': (observed_glucose[0] * 0.95, observed_glucose[0] * 1.05),  # Permitir pequeña variación
                'Sg': (0.00001, 1.0),  # Rango amplio para Sg
                'k': (0.001, 1.0)      # Rango amplio para k
            }

        # Parámetros iniciales (usar G0 observado)
        initial_params = [0.01, 0.02]  # [Sg, k]
        param_bounds = [bounds['Sg'], bounds['k']]

        # Define la función objetivo a minimizar (MSE)
        def objective(params):
            temp_Sg, temp_k = params
            self.update_params({'G0': observed_glucose[0], 'Sg': temp_Sg, 'D0': self.D0, 'k': temp_k})
            predicted = self.simulate(observed_times)
            return np.mean((observed_glucose - predicted) ** 2)

        # Ejecuta la optimización
        result = minimize(
            objective,
            initial_params,
            bounds=param_bounds,
            method='L-BFGS-B'
        )

        # Actualiza el modelo con los parámetros optimizados
        optimized_Sg, optimized_k = result.x
        self.update_params({
            'G0': observed_glucose[0],
            'Sg': optimized_Sg,
            'D0': self.D0,
            'k': optimized_k
        })

        # Calcula el MSE final
        predicted = self.simulate(observed_times)
        mse = np.mean((observed_glucose - predicted) ** 2)

        return {
            'success': result.success,
            'mse': mse,
            'optimized_params': {
                'G0': observed_glucose[0],
                'Sg': optimized_Sg,
                'D0': self.D0,
                'k': optimized_k
            },
            'metrics': self.calculate_metrics()
        }

    def calculate_mse(self, observed_times: np.ndarray, observed_glucose: np.ndarray) -> float:
        """
        Calcula el Error Cuadrático Medio entre los datos observados y las predicciones actuales del modelo.
        
        Parámetros:
        -----------
        observed_times : numpy.ndarray
            Puntos de tiempo de los datos observados (minutos)
        observed_glucose : numpy.ndarray
            Concentraciones de glucosa observadas (mg/dL)
            
        Retorna:
        --------
        float
            Error Cuadrático Medio
        """
        predicted = self.simulate(observed_times)
        return np.mean((observed_glucose - predicted) ** 2)

    def calculate_r2(self, observed_times: np.ndarray, observed_glucose: np.ndarray) -> float:
        """
        Calcula R^2 (coeficiente de determinación) entre la glucosa observada y predicha.
        """
        predicted = self.simulate(observed_times)
        ss_res = np.sum((observed_glucose - predicted) ** 2)
        ss_tot = np.sum((observed_glucose - np.mean(observed_glucose)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def plot_model_fit(model: GlucoseMinimalModel, 
                  observed_times: np.ndarray, 
                  observed_glucose: np.ndarray,
                  title: str = "Ajuste del Modelo Mínimo de Glucosa") -> None:
    """
    Grafica el ajuste del modelo contra los datos observados.
    
    Parámetros:
    -----------
    model : GlucoseMinimalModel
        Modelo ajustado
    observed_times : numpy.ndarray
        Puntos de tiempo de los datos observados (minutos)
    observed_glucose : numpy.ndarray
        Concentraciones de glucosa observadas (mg/dL)
    title : str
        Título de la gráfica
    """
    # Genera una serie de tiempo completa para una curva suave
    full_times = np.linspace(0, max(observed_times), 181)
    predicted_glucose = model.simulate(full_times)
    basal_component, absorption_component = model.get_components(full_times)
    
    # Calcula el MSE
    mse = model.calculate_mse(observed_times, observed_glucose)
    r2 = model.calculate_r2(observed_times, observed_glucose)
    metrics = model.calculate_metrics()
    
    # Crea la gráfica
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(left=0.1, bottom=0.25)
    
    # Grafica componentes y total
    ax.plot(full_times, predicted_glucose, 'b-', label='Predicción del modelo')
    ax.plot(full_times, basal_component, 'g--', label='Componente basal')
    ax.plot(full_times, absorption_component, 'y--', label='Componente de absorción')
    ax.scatter(observed_times, observed_glucose, color='red', s=50, label='Datos observados')
    
    # Agrega anotaciones
    param_text = (
        f"Parámetros del Modelo:\n"
        f"G0 = {model.G0:.1f} mg/dL\n"
        f"Sg = {model.Sg:.4f} min⁻¹\n"
        f"D0 = {model.D0:.1f} mg/dL\n"
        f"k = {model.k:.4f} min⁻¹\n\n"
        f"MSE = {mse:.2f}\n"
        f"R² = {r2:.3f}\n"
        f"t½ de eliminación = {metrics['elimination_half_life']:.1f} min\n"
        f"t½ de absorción = {metrics['absorption_half_life']:.1f} min"
    )
    
    # Agrega un cuadro de texto con los parámetros
    plt.figtext(0.15, 0.05, param_text, fontsize=10, 
                bbox=dict(facecolor='white', alpha=0.8))
    
    # Establece etiquetas y título
    ax.set_xlabel('Tiempo (minutos)', fontsize=5)
    ax.set_ylabel('Glucosa (mg/dL)', fontsize=5)
    ax.set_title(title, fontsize=5)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='upper right')
    
    plt.show()


def create_interactive_model(observed_times, observed_glucose):
    """
    Crea una gráfica interactiva con deslizadores para ajustar los parámetros del modelo.
    
    Parámetros:
    -----------
    observed_times : numpy.ndarray
        Puntos de tiempo de los datos observados (minutos)
    observed_glucose : numpy.ndarray
        Concentraciones de glucosa observadas (mg/dL)
    """
    # Inicializa el modelo con parámetros predeterminados
    model = GlucoseMinimalModel(G0=observed_glucose[0])
    
    # Genera una serie de tiempo completa para una curva suave
    full_times = np.linspace(0, max(observed_times), 181)
    
    # Crea la figura y el eje
    fig, ax = plt.subplots(figsize=(12, 10))
    plt.subplots_adjust(left=0.1, bottom=0.4)
    
    # Gráfica inicial
    predicted_glucose = model.simulate(full_times)
    basal_component, absorption_component = model.get_components(full_times)
    
    # Grafica componentes y total
    total_line, = ax.plot(full_times, predicted_glucose, 'b-', label='Predicción del modelo')
    basal_line, = ax.plot(full_times, basal_component, 'g--', label='Componente basal')
    absorption_line, = ax.plot(full_times, absorption_component, 'y--', label='Componente de absorción')
    observed_points = ax.scatter(observed_times, observed_glucose, color='red', s=50, label='Datos observados')
    
    # Calcula métricas iniciales
    mse = model.calculate_mse(observed_times, observed_glucose)
    metrics = model.calculate_metrics()
    
    # Texto de anotación para métricas
    metrics_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, 
                          verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))
    
    # Función de actualización para deslizadores
    def update(val):
        # Obtiene valores de los deslizadores
        model.G0 = G0_slider.val
        model.Sg = Sg_slider.val
        model.D0 = D0_slider.val
        model.k = k_slider.val
        
        # Actualiza los parámetros del modelo
        model.update_params({
            'G0': model.G0,
            'Sg': model.Sg,
            'D0': model.D0,
            'k': model.k
        })
        
        # Recalcula las predicciones del modelo
        predicted = model.simulate(full_times)
        basal, absorption = model.get_components(full_times)
        
        # Actualiza las gráficas
        total_line.set_ydata(predicted)
        basal_line.set_ydata(basal)
        absorption_line.set_ydata(absorption)
        
        # Recalcula métricas
        mse = model.calculate_mse(observed_times, observed_glucose)
        metrics = model.calculate_metrics()
        
        # Actualiza el texto de métricas
        metrics_text.set_text(
            f"MSE = {mse:.2f}\n"
            f"t½ de eliminación = {metrics['elimination_half_life']:.1f} min\n"
            f"t½ de absorción = {metrics['absorption_half_life']:.1f} min"
        )
        
        # Redibuja
        fig.canvas.draw_idle()
    
    # Agrega botón de ajuste
    fit_ax = plt.axes([0.7, 0.05, 0.2, 0.05])
    fit_button = Button(fit_ax, 'Ajustar Modelo', color='lightgoldenrodyellow', hovercolor='0.975')
    
    def fit_model(event):
        result = model.fit(observed_times, observed_glucose, None)
        
        # Actualiza los deslizadores a los valores ajustados
        G0_slider.set_val(model.G0)
        Sg_slider.set_val(model.Sg)
        D0_slider.set_val(model.D0)
        k_slider.set_val(model.k)
        
        # Fuerza actualización
        update(None)
        
        print(f"Ajuste completo. MSE: {result['mse']:.2f}")
        print(f"Parámetros optimizados: G0={model.G0:.1f}, Sg={model.Sg:.4f}, D0={model.D0:.1f}, k={model.k:.4f}")
    
    fit_button.on_clicked(fit_model)
    
    # Crea deslizadores
    ax_G0 = plt.axes([0.1, 0.30, 0.8, 0.03])
    ax_Sg = plt.axes([0.1, 0.25, 0.8, 0.03])
    ax_D0 = plt.axes([0.1, 0.20, 0.8, 0.03])
    ax_k = plt.axes([0.1, 0.15, 0.8, 0.03])
    
    G0_slider = Slider(ax_G0, 'G0 (mg/dL)', 70, 140, valinit=model.G0)
    Sg_slider = Slider(ax_Sg, 'Sg (min⁻¹)', 0.001, 0.02, valinit=model.Sg)
    D0_slider = Slider(ax_D0, 'D0 (mg/dL)', 50, 200, valinit=model.D0)
    k_slider = Slider(ax_k, 'k (min⁻¹)', 0.01, 0.05, valinit=model.k)
    
    # Conecta la función de actualización a los deslizadores
    G0_slider.on_changed(update)
    Sg_slider.on_changed(update)
    D0_slider.on_changed(update)
    k_slider.on_changed(update)
    
    # Establece etiquetas y título
    ax.set_xlabel('Tiempo (minutos)')
    ax.set_ylabel('Glucosa (mg/dL)')
    ax.set_title('Modelo Mínimo de Glucosa Interactivo')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='upper right')
    
    # Actualización inicial para mostrar métricas
    update(None)
    
    plt.show()


def example_usage():
    """Ejemplo que muestra cómo usar el modelo con datos de muestra."""
    print("Modelo Mínimo de Glucosa - Uso de Ejemplo")
    print("=====================================")
    
    # Datos de ejemplo de OGTT
    observed_times = np.array([0, 20, 40, 60, 80, 100, 120, 180])
    observed_glucose = np.array([83, 130, 99, 117, 120, 112, 111, 84])
    
    # Datos experimentales
    glucose_given_g = 0.896  # Glucosa administrada en gramos
    rat_weight_g = 250       # Peso del ratón en gramos
    
    print(f"Datos observados:")
    for t, g in zip(observed_times, observed_glucose):
        print(f"  Tiempo: {t} min, Glucosa: {g} mg/dL")
    
    # Crear y ajustar modelo
    model = GlucoseMinimalModel(G0=observed_glucose[0])
    
    print("\nAjustando el modelo...")
    fit_result = model.fit(observed_times, observed_glucose, None, glucose_given_g=glucose_given_g, rat_weight_g=rat_weight_g)
    
    print("\nParámetros optimizados:")
    for param, value in fit_result['optimized_params'].items():
        print(f"  {param}: {value:.4f}")
    
    print("\nMétricas del modelo:")
    print(f"  Error Cuadrático Medio: {fit_result['mse']:.2f}")
    print(f"  Semivida de eliminación: {fit_result['metrics']['elimination_half_life']:.1f} minutos")
    print(f"  Semivida de absorción: {fit_result['metrics']['absorption_half_life']:.1f} minutos")
    print(f"  R²: {model.calculate_r2(observed_times, observed_glucose):.3f}")
    
    # Graficar resultados
    plot_model_fit(model, observed_times, observed_glucose)
    
    #print("\nCreando modelo interactivo...")
    #create_interactive_model(observed_times, observed_glucose)


def load_data_from_csv(filepath, time_col='Time', glucose_col='Glucose'):
    """
    Cargar datos de OGTT desde un archivo CSV.
    
    Parámetros:
    -----------
    filepath : str
        Ruta al archivo CSV
    time_col : str
        Nombre de la columna con los valores de tiempo
    glucose_col : str
        Nombre de la columna con los valores de glucosa
        
    Retorna:
    --------
    Tuple[numpy.ndarray, numpy.ndarray]
        Arreglos de tiempo y glucosa
    """
    data = pd.read_csv(filepath)
    return np.array(data[time_col]), np.array(data[glucose_col])


if __name__ == "__main__":
    # Puedes ejecutar el ejemplo o usar tus propios datos
    example_usage()
    
    # Descomentar para usar tus propios datos desde un archivo CSV
    # times, glucose = load_data_from_csv('tu_archivo_de_datos.csv')
    # model = GlucoseMinimalModel(G0=glucose[0])
    # fit_result = model.fit(times, glucose)
    # plot_model_fit(model, times, glucose, "Ajuste del Modelo a Tus Datos")
    # create_interactive_model(times, glucose)
