import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from glucose_model_python import GlucoseMinimalModel, plot_model_fit

class GlucoseModelApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Glucose Model Fitting App")

        # Input frame
        self.input_frame = ttk.LabelFrame(root, text="Input Data")
        self.input_frame.grid(row=0, column=0, padx=10, pady=10, sticky="ew")

        ttk.Label(self.input_frame, text="Time (comma-separated):").grid(row=0, column=0, sticky="w")
        self.time_entry = ttk.Entry(self.input_frame, width=50)
        self.time_entry.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(self.input_frame, text="Glucose (comma-separated):").grid(row=1, column=0, sticky="w")
        self.glucose_entry = ttk.Entry(self.input_frame, width=50)
        self.glucose_entry.grid(row=1, column=1, padx=5, pady=5)

        ttk.Label(self.input_frame, text="Glucose Given (g):").grid(row=2, column=0, sticky="w")
        self.glucose_given_entry = ttk.Entry(self.input_frame, width=20)
        self.glucose_given_entry.grid(row=2, column=1, sticky="w")

        ttk.Label(self.input_frame, text="Rat Weight (g):").grid(row=3, column=0, sticky="w")
        self.rat_weight_entry = ttk.Entry(self.input_frame, width=20)
        self.rat_weight_entry.grid(row=3, column=1, sticky="w")

        # Buttons
        self.run_button = ttk.Button(self.input_frame, text="Run Model", command=self.run_model)
        self.run_button.grid(row=4, column=0, columnspan=2, pady=10)

        # Output frame
        self.output_frame = ttk.LabelFrame(root, text="Output")
        self.output_frame.grid(row=1, column=0, padx=10, pady=10, sticky="ew")

        self.output_text = tk.Text(self.output_frame, height=15, width=80, state="disabled")
        self.output_text.grid(row=0, column=0, padx=5, pady=5)

        # Correct the grid weights for 1/3 and 2/3 distribution
        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, weight=2)

    def run_model(self):
        try:
            # Parse input data
            times = np.array([float(t) for t in self.time_entry.get().split(",")])
            glucose = np.array([float(g) for g in self.glucose_entry.get().split(",")])
            glucose_given = float(self.glucose_given_entry.get())
            rat_weight = float(self.rat_weight_entry.get())

            # Create and fit model
            model = GlucoseMinimalModel(G0=glucose[0])
            fit_result = model.fit(times, glucose, None, glucose_given_g=glucose_given, rat_weight_g=rat_weight)
            r2 = model.calculate_r2(times, glucose)

            # Display results
            self.output_text.configure(state="normal")
            self.output_text.delete("1.0", tk.END)
            self.output_text.insert(tk.END, "Model Fitting Results:\n")
            self.output_text.insert(tk.END, f"Times: {','.join(map(str, times))}\n")
            self.output_text.insert(tk.END, f"Glucose: {','.join(map(str, glucose))}\n")
            self.output_text.insert(tk.END, f"Administered Glucose (g): {glucose_given}\n")
            self.output_text.insert(tk.END, f"Rat Weight (g): {rat_weight}\n")
            self.output_text.insert(tk.END, f"MSE: {fit_result['mse']:.2f}\n")
            self.output_text.insert(tk.END, f"R²: {r2:.3f}\n")
            self.output_text.insert(tk.END, "Optimized Parameters:\n")
            for param, value in fit_result['optimized_params'].items():
                self.output_text.insert(tk.END, f"  {param}: {value:.4f}\n")
            self.output_text.insert(tk.END, "\nMetrics:\n")
            for metric, value in fit_result['metrics'].items():
                self.output_text.insert(tk.END, f"  {metric}: {value:.2f}\n")
            self.output_text.configure(state="disabled")

            # Plot results in a separate window
            full_times = np.linspace(0, max(times), 181)
            predicted_glucose = model.simulate(full_times)
            basal_component, absorption_component = model.get_components(full_times)

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(full_times, predicted_glucose, 'b-', label='Predicción del modelo')
            ax.plot(full_times, basal_component, 'g--', label='Componente basal')
            ax.plot(full_times, absorption_component, 'y--', label='Componente de absorción')
            ax.scatter(times, glucose, color='red', s=25, label='Datos observados')
            ax.set_xlabel('Tiempo (minutos)', fontsize=10)
            ax.set_ylabel('Glucosa (mg/dL)', fontsize=10)
            ax.set_title('Ajuste del Modelo Mínimo de Glucosa', fontsize=12)
            ax.legend(loc='upper right', fontsize=10)
            ax.grid(True, linestyle='--', alpha=0.7)

            plt.show()

        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = GlucoseModelApp(root)
    root.mainloop()
