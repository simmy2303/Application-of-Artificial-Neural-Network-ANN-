import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import ConfusionMatrixDisplay, mean_squared_error, accuracy_score, precision_score, recall_score, f1_score
from matplotlib.ticker import MaxNLocator

# Function to plot metrics bar chart
def plot_metrics_bar(metrics):
    fig, ax = plt.subplots(figsize=(6, 4))
    metrics_names = list(metrics.keys())
    metrics_values = list(metrics.values())
    colors = ['green' if metric != 'RMSE' else 'red' for metric in metrics_names]

    ax.barh(metrics_names, metrics_values, color=colors, edgecolor='black')
    ax.set_xlabel("Values", fontsize=12)
    ax.set_title("Model Evaluation Metrics", fontsize=14)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for i, v in enumerate(metrics_values):
        ax.text(v, i, f"{v:.4f}", va='center', fontsize=10)
    plt.tight_layout()
    return fig

# Function to create an accuracy bar
def create_accuracy_bar(canvas, accuracy):
    canvas.delete("all")  # Clear the canvas
    canvas.update_idletasks()  # Ensure all layout updates are done
    canvas_width = canvas.winfo_width() or 100  # Default width if not rendered yet
    bar_length = accuracy * canvas_width / 100  # Calculate length based on accuracy
    color = "green" if accuracy >= 50 else "red"
    canvas.create_rectangle(0, 5, bar_length, 25, fill=color, outline="")
    canvas.create_text(canvas_width / 2, 15, text=f"Accuracy: {accuracy:.2f}%", font=("Arial", 12, "bold"), fill="white")


# Load and preprocess data
def load_and_preprocess_data(file_path):
    try:
        data = pd.read_csv(file_path)
    except Exception as e:
        raise FileNotFoundError(f"Error loading data: {e}")

    label_encoder = LabelEncoder()
    data['weather_encoded'] = label_encoder.fit_transform(data['weather'])
    X = data[['precipitation', 'temp_max', 'temp_min', 'wind']]
    y = data['weather_encoded']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder

# Train MLP model
def train_model(X_train, y_train):
    mlp = MLPClassifier(hidden_layer_sizes=(20,10), max_iter=2000, learning_rate='adaptive', random_state=42)
    mlp.fit(X_train, y_train)
    return mlp


def plot_confusion_matrix(y_test, predictions, label_encoder):
    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=label_encoder.classes_, cmap=plt.cm.Blues, ax=ax)
    ax.set_title("Confusion Matrix", fontsize=12)
    return fig

# Calculate evaluation metrics
def calculate_metrics(y_test, predictions):
    metrics = {
        'RMSE': np.sqrt(mean_squared_error(y_test, predictions)),
        'Accuracy': accuracy_score(y_test, predictions),
        'Precision': precision_score(y_test, predictions, average='weighted', zero_division=0),
        'Recall': recall_score(y_test, predictions, average='weighted', zero_division=0),
        'F1 Score': f1_score(y_test, predictions, average='weighted', zero_division=0),
    }
    return metrics

# Create GUI
def create_gui():
    try:
        # Load and preprocess data
        X_train, X_test, y_train, y_test, scaler, label_encoder = load_and_preprocess_data('weather_data2.csv')
        mlp = train_model(X_train, y_train)
    except Exception as e:
        print(f"Error initializing application: {e}")
        return
    # Main window
    root = tk.Tk()
    root.title("Weather Prediction System")
    root.geometry("1200x800")
    root.configure(bg="#f8f9fa")  # Light background

    style = ttk.Style()
    style.configure("TLabel", font=("Arial", 12))
    style.configure("TButton", font=("Arial", 12), padding=5)

    # Input Frame
    input_frame = ttk.LabelFrame(root, text="Input Weather Data", padding=10)
    input_frame.pack(fill="x", padx=10, pady=10)

    inputs = {}
    labels_with_units = {
        'Precipitation': 'Precipitation (mm)',
        'Max Temp': 'Max Temp (°C)',
        'Min Temp': 'Min Temp (°C)',
        'Wind': 'Wind (m/s)',
    }

    for i, (key, label) in enumerate(labels_with_units.items()):
        ttk.Label(input_frame, text=f"{label}:", font=("Arial", 12)).grid(row=i, column=0, padx=5, pady=5, sticky="w")
        inputs[key] = ttk.Entry(input_frame, width=20)
        inputs[key].grid(row=i, column=1, padx=5, pady=5)

    # Output Frame
    output_frame = ttk.LabelFrame(root, text="Model Output", padding=10)
    output_frame.pack(fill="both", expand=True, padx=10, pady=10)
    

    def submit_data():
        try:
            # Get user input
            user_data = np.array([[float(inputs['Precipitation'].get()),
                                   float(inputs['Max Temp'].get()),
                                   float(inputs['Min Temp'].get()),
                                   float(inputs['Wind'].get())]])
            user_data_scaled = scaler.transform(user_data)
            prediction = mlp.predict(user_data_scaled)
            decoded_prediction = label_encoder.inverse_transform(prediction)[0]
    
            # Clear output frame
            for widget in output_frame.winfo_children():
                widget.destroy()
    
            # Display Prediction
            tk.Label(output_frame, text=f"Predicted Weather: {decoded_prediction}",
                     font=("Arial", 14, "bold"), bg="#f8f9fa").pack(pady=10)
            descriptions = {
                    'rainy': "Rain is on the horizon. Elevated precipitation levels and cooler temperatures suggest a wet day ahead—don't forget your umbrella.",
                    'sunny': "Sunshine ahead! With calm winds and no significant precipitation, it's the perfect weather to enjoy the outdoors.",
                }
            description = descriptions.get(decoded_prediction, "No additional details available.")
            tk.Label(output_frame, text=f"Description: {description}",
             font=("Arial", 12), fg="#28a745", bg="#f8f9fa").pack(pady=5)
            # Display Metrics
            predictions = mlp.predict(X_test)
            metrics = calculate_metrics(y_test, predictions)
    
            tk.Label(output_frame, text="Evaluation Metrics:", font=("Arial", 14, "bold"), bg="#f8f9fa").pack(pady=5)
            for metric, value in metrics.items():
                tk.Label(output_frame, text=f"{metric}: {value:.4f}",
                         font=("Arial", 12), bg="#f8f9fa").pack(anchor="w", pady=2)
    
            # Accuracy Bar
            accuracy = metrics['Accuracy'] * 100  # Convert to percentage
            accuracy_bar_canvas = tk.Canvas(output_frame, height=30, bg="#f8f9fa", bd=0, highlightthickness=0)
            accuracy_bar_canvas.pack(fill=tk.X, pady=10)
            create_accuracy_bar(accuracy_bar_canvas, accuracy)
            tk.Button(output_frame, text="Show Confusion Matrix",
                  command=lambda: plot_confusion_matrix(y_test, predictions, label_encoder),
                  font=("Arial", 12), bg="#007bff", fg="white").pack(pady=5)
            tk.Button(output_frame, text="Show Neural Network",
                  command=lambda: visualise(mlp),
                  font=("Arial", 12), bg="#007bff", fg="white").pack(pady=5)

      
    
        except ValueError as e:
            tk.Label(output_frame, text=f"Input Error: Please enter valid numerical values.\nDetails: {e}",
                     font=("Arial", 12), fg="red", bg="#f8f9fa").pack(pady=10)
        except Exception as e:
            tk.Label(output_frame, text=f"Error: {e}", font=("Arial", 12), fg="red", bg="#f8f9fa").pack(pady=10)
    
    
        # Submit Button
    submit_button = tk.Button(input_frame, text="Predict Weather", command=submit_data,
                               font=("Arial", 12), bg="#007bff", fg="white", activebackground="#0056b3")
    submit_button.grid(row=4, column=0, columnspan=2, pady=10)
    
    root.mainloop()
import matplotlib.pyplot as plt

def visualise(mlp):
  # get number of neurons in each layer
  n_neurons = [len(layer) for layer in mlp.coefs_]
  n_neurons.append(mlp.n_outputs_)

  # calculate the coordinates of each neuron on the graph
  y_range = [0, max(n_neurons)]
  x_range = [0, len(n_neurons)]
  loc_neurons = [[[l, (n+1)*(y_range[1]/(layer+1))] for n in range(layer)] for l,layer in enumerate(n_neurons)]
  x_neurons = [x for layer in loc_neurons for x,y in layer]
  y_neurons = [y for layer in loc_neurons for x,y in layer]

  # identify the range of weights
  weight_range = [min([layer.min() for layer in mlp.coefs_]), max([layer.max() for layer in mlp.coefs_])]

  # prepare the figure
  fig = plt.figure()
  ax = fig.add_subplot(1,1,1)
  # draw the neurons
  ax.scatter(x_neurons, y_neurons, s=100, zorder=5)
  # draw the connections with line width corresponds to the weight of the connection
  for l,layer in enumerate(mlp.coefs_):
    for i,neuron in enumerate(layer):
      for j,w in enumerate(neuron):
        ax.plot([loc_neurons[l][i][0], loc_neurons[l+1][j][0]], [loc_neurons[l][i][1], loc_neurons[l+1][j][1]], 'white', 
                linewidth=((w-weight_range[0])/(weight_range[1]-weight_range[0])*5+0.2)*1.2)
        ax.plot([loc_neurons[l][i][0], loc_neurons[l+1][j][0]], [loc_neurons[l][i][1], loc_neurons[l+1][j][1]], 'grey',
                linewidth=(w-weight_range[0])/(weight_range[1]-weight_range[0])*5+0.2)
# Run the application
if __name__ == "__main__":
    create_gui()
    
