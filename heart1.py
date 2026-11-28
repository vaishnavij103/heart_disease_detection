import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import animation
import seaborn as sns
from tqdm import tqdm  # For progress bar
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, SimpleRNN, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
import plotly.express as px  # For interactive plots

# Dataset load
df = pd.read_csv('C:/Users/kk/Desktop/Heart_Disease_Prediction/Heart_Disease_Prediction/heart2_data.csv')

# Data exploration
print("Dataset Info:")
df.info()
print("\nDataset Description:")
print(df.describe())

# Visualizations
sns.countplot(x='target', data=df, palette='RdBu_r')
plt.title('Target Distribution')
plt.show()

# Heatmap of correlations
plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='RdYlGn')
plt.title('Correlation Heatmap')
plt.show()

# Preprocessing
columns_to_scale = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
scaler = StandardScaler()
df[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])

# Convert categorical columns to dummy variables
dataset = pd.get_dummies(df, columns=['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal'])

# Features and target
X = dataset.drop(['target'], axis=1)
y = dataset['target']

# Reshape data for LSTM (RNN-LSTM needs 3D input: samples, timesteps, features)
X_lstm = X.values.astype('float32').reshape(X.shape[0], 1, X.shape[1])

# Reshape data for CNN (CNN expects 3D input: samples, timesteps, features)
X_cnn = X.values.astype('float32').reshape(X.shape[0], X.shape[1], 1)

# Split data for optimization (validation set)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Define Combined RNN-LSTM model with enhancements
models = {
    "KNN": KNeighborsClassifier(n_neighbors=12),
    "SVM": SVC(probability=True, kernel='rbf', random_state=42),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "CNN": Sequential([
        Conv1D(32, 3, activation='relu', input_shape=(X_cnn.shape[1], 1)),  # Reduced number of filters
        MaxPooling1D(pool_size=2),
        Conv1D(64, 3, activation='relu'),  # Reduced number of filters
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(32, activation='relu'),  # Reduced number of neurons
        Dropout(0.5),  # Increased dropout rate to reduce overfitting
        Dense(1, activation='sigmoid')
    ]),
    "Hybrid RNN-LSTM": Sequential([
        # First RNN layer (with more units)
        SimpleRNN(128, input_shape=(X_lstm.shape[1], X_lstm.shape[2]), activation='tanh', return_sequences=True),
        
        # Adding a Bidirectional layer to capture sequences in both directions
        LSTM(128, activation='tanh', return_sequences=True),
        
        # Adding a second LSTM layer with more units
        LSTM(64, activation='tanh', return_sequences=False),
        
        # Adding Dropout layers to reduce overfitting
        Dropout(0.4),
        
        # Final dense layer for binary classification
        Dense(1, activation='sigmoid')
    ])
}

# Define a function to compute common metrics
def evaluate_model(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred) * 100
    recall = recall_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred) * 100
    auc = roc_auc_score(y_true, y_pred) * 100
    return accuracy, precision, recall, f1, auc

# Train and evaluate models
results = []

for model_name, model in models.items():
    if model_name in ["CNN", "Hybrid RNN-LSTM"]:
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        for _ in tqdm(range(50), desc=f"Training {model_name}", ncols=100):
            # Ensure CNN or Hybrid RNN-LSTM model gets the reshaped data
            model.fit(X_cnn if model_name == "CNN" else X_lstm, y, epochs=1, batch_size=32, verbose=0)
        
        # Ensure CNN or Hybrid RNN-LSTM model gets the reshaped data for predictions
        predictions = (model.predict(X_cnn if model_name == "CNN" else X_lstm) > 0.5).astype(int).flatten()
    else:
        model.fit(X, y)
        predictions = model.predict(X)
    
    # Evaluate model metrics
    metrics = evaluate_model(y, predictions)
    results.append((model_name, metrics))

# Create a summary table with all models' metrics
summary = pd.DataFrame(results, columns=['Model', 'Metrics'])
summary[['Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1-Score (%)', 'ROC-AUC (%)']] = pd.DataFrame(summary['Metrics'].to_list(), index=summary.index)

# Display the Model Comparison Summary
print("\n--- Model Comparison Summary ---")
print(summary)

# Interactive Plot with Plotly (Vertical Bar Plot)
fig = px.bar(summary, x='Model', y='Accuracy (%)', title="Model Accuracy Comparison for Heart Disease Prediction", 
             color='Accuracy (%)', color_continuous_scale='Viridis', labels={'Accuracy (%)': 'Accuracy (%)', 'Model': 'Model'}, orientation='v')
fig.show()

# --- Animated Neural Network Visualization ---

# Define the network architecture
layers = [3, 5, 4, 1]  # Example: Input layer, two hidden layers, output layer

# Generate coordinates for the network
def generate_coordinates(layers):
    x = []
    y = []
    for i, layer_size in enumerate(layers):
        x.extend([i] * layer_size)
        y.extend(range(-layer_size // 2, layer_size // 2))
    return np.array(x), np.array(y)

x_coords, y_coords = generate_coordinates(layers)

# Generate edges (connections between layers)
def generate_edges(layers):
    edges = []
    for i in range(len(layers) - 1):
        for j in range(layers[i]):
            for k in range(layers[i + 1]):
                edges.append(((i, j), (i + 1, k)))
    return edges

edges = generate_edges(layers)

# Set up the plot
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_xlim(-1, len(layers))
ax.set_ylim(-max(layers) // 2 - 1, max(layers) // 2 + 1)
ax.axis('off')

# Initialize nodes and edges
nodes, = ax.plot([], [], 'bo', markersize=10, label="Neurons")  # Nodes
lines = []
for edge in edges:
    lines.append(ax.plot([], [], 'k-', lw=1, alpha=0.5)[0])

# Update function for animation
def update(frame):
    total_nodes = 0
    for i, layer_size in enumerate(layers):
        if frame >= i:
            total_nodes += layer_size

    # Update nodes
    nodes.set_data(x_coords[:total_nodes], y_coords[:total_nodes])

    # Update edges
    edge_start = 0
    for i, layer_size in enumerate(layers[:-1]):
        if frame > i:
            next_layer_size = layers[i + 1]
            for j in range(layer_size):
                for k in range(next_layer_size):
                    edge_idx = edge_start + j * next_layer_size + k
                    x_start = x_coords[sum(layers[:i]) + j]
                    y_start = y_coords[sum(layers[:i]) + j]
                    x_end = x_coords[sum(layers[:i + 1]) + k]
                    y_end = y_coords[sum(layers[:i + 1]) + k]
                    lines[edge_idx].set_data([x_start, x_end], [y_start, y_end])
            edge_start += layer_size * next_layer_size

    return nodes, *lines

# Create the animation
anim = FuncAnimation(fig, update, frames=len(layers) + 1, blit=True, repeat=False)

# Display the animation
plt.legend()
plt.title("Building a Neural Network")
plt.show()
