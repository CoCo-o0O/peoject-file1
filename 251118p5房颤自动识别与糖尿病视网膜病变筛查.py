import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization, Dropout, Dense, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

# Set style for professional plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# 1. Generate synthetic ECG data (simulating MIT-BIH Arrhythmia Database)
def generate_ecg_data(n_samples=10000, sequence_length=180):
    """
    Generate synthetic ECG data for AFib detection
    In real scenario, you would load data from MIT-BIH database
    """
    np.random.seed(42)
    
    # Normal sinus rhythm template
    t = np.linspace(0, 2*np.pi, sequence_length)
    normal_template = np.sin(t) + 0.5 * np.sin(2*t) + 0.2 * np.sin(3*t)
    
    # AFib characteristics: irregular rhythm, no clear P waves
    X = np.zeros((n_samples, sequence_length, 1))
    y = np.zeros(n_samples)
    
    for i in range(n_samples):
        if np.random.random() > 0.3:  # 70% normal rhythm
            # Normal rhythm with some noise
            signal = normal_template.copy()
            # Add some physiological variations
            heart_rate_variation = np.random.normal(1, 0.05)
            signal = np.interp(t, t * heart_rate_variation, signal)
            # Add noise
            signal += np.random.normal(0, 0.1, sequence_length)
            y[i] = 0
        else:  # 30% AFib
            # AFib: irregular baseline with fibrillatory waves
            signal = np.random.normal(0, 0.3, sequence_length)
            # Add some quasi-periodic components
            for freq in [2, 4, 6]:
                signal += 0.3 * np.sin(freq * t + np.random.random())
            y[i] = 1
        
        # Normalize signal
        signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        X[i, :, 0] = signal
    
    return X, y

print("Generating synthetic ECG data...")
X, y = generate_ecg_data(10000, 180)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                    stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2,
                                                  stratify=y_train, random_state=42)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"AFib prevalence: {np.mean(y):.3f}")

# 2. Build 1D CNN model
def create_cnn_model(input_shape):
    model = Sequential([
        Conv1D(64, kernel_size=15, activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        
        Conv1D(128, kernel_size=11, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        
        Conv1D(256, kernel_size=7, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        
        Conv1D(512, kernel_size=5, activation='relu'),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dropout(0.4),
        
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),
        
        Dense(128, activation='relu'),
        Dropout(0.3),
        
        Dense(1, activation='sigmoid')
    ])
    
    return model

# Create and compile model
model = create_cnn_model((180, 1))
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy', 'precision', 'recall'])

print(model.summary())

# 3. Train model
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, 
                              min_lr=1e-7, verbose=1)

print("Training CNN model...")
history = model.fit(X_train, y_train,
                    batch_size=32,
                    epochs=50,
                    validation_data=(X_val, y_val),
                    callbacks=[reduce_lr],
                    verbose=1)

# 4. Evaluate model
print("Evaluating model...")
test_loss, test_acc, test_precision, test_recall = model.evaluate(X_test, y_test, verbose=0)

# Predictions
y_pred_proba = model.predict(X_test).flatten()
y_pred = (y_pred_proba > 0.5).astype(int)

# 5. Create professional visualizations
fig = plt.figure(figsize=(20, 16))

# 5.1 Training History
plt.subplot(3, 3, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy During Training', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12)
plt.xlabel('Epoch', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(3, 3, 2)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss During Training', fontsize=14, fontweight='bold')
plt.ylabel('Loss', fontsize=12)
plt.xlabel('Epoch', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# 5.2 Confusion Matrix
plt.subplot(3, 3, 3)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Normal', 'AFib'], 
            yticklabels=['Normal', 'AFib'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)

# 5.3 ROC Curve
plt.subplot(3, 3, 4)
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('Receiver Operating Characteristic', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)

# 5.4 Sample ECG Signals
plt.subplot(3, 3, 5)
# Plot normal rhythm
normal_sample = X_test[y_test == 0][0].flatten()
plt.plot(normal_sample, color='green', linewidth=2, label='Normal Rhythm')
plt.title('Sample: Normal Sinus Rhythm', fontsize=14, fontweight='bold')
plt.xlabel('Time points', fontsize=12)
plt.ylabel('Amplitude', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()

plt.subplot(3, 3, 6)
# Plot AFib rhythm
afib_sample = X_test[y_test == 1][0].flatten()
plt.plot(afib_sample, color='red', linewidth=2, label='AFib Rhythm')
plt.title('Sample: Atrial Fibrillation', fontsize=14, fontweight='bold')
plt.xlabel('Time points', fontsize=12)
plt.ylabel('Amplitude', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()

# 5.5 Prediction Distribution
plt.subplot(3, 3, 7)
plt.hist([y_pred_proba[y_test == 0], y_pred_proba[y_test == 1]], 
         bins=20, alpha=0.7, color=['green', 'red'], 
         label=['Normal', 'AFib'], stacked=True)
plt.xlabel('Prediction Probability', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Prediction Distribution', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# 5.6 Performance Metrics
plt.subplot(3, 3, 8)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
f1 = 2 * (test_precision * test_recall) / (test_precision + test_recall)
values = [test_acc, test_precision, test_recall, f1]
colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold']

bars = plt.bar(metrics, values, color=colors, alpha=0.8)
plt.ylim(0, 1)
plt.title('Model Performance Metrics', fontsize=14, fontweight='bold')
plt.ylabel('Score', fontsize=12)

# Add value labels on bars
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# 5.7 Learning Rate
plt.subplot(3, 3, 9)
plt.semilogy(history.history['lr'], linewidth=2, color='purple')
plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
plt.ylabel('Learning Rate', fontsize=12)
plt.xlabel('Epoch', fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout(pad=3.0)

# Add overall title
plt.suptitle('AFib Detection: 1D CNN Model Performance Analysis', 
             fontsize=16, fontweight='bold', y=0.98)

plt.savefig('ecg_afib_detection_analysis.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()

# Print comprehensive results
print("\n" + "="*60)
print("AFIB DETECTION MODEL - FINAL RESULTS")
print("="*60)
print(f"Test Accuracy:    {test_acc:.4f}")
print(f"Test Precision:   {test_precision:.4f}")
print(f"Test Recall:      {test_recall:.4f}")
print(f"Test F1-Score:    {f1:.4f}")
print(f"ROC AUC:          {roc_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'AFib']))

# Print model architecture info
print(f"\nModel Architecture:")
print(f"- Input shape: {X_train.shape[1:]}")
print(f"- Total parameters: {model.count_params():,}")
print(f"- Convolutional layers: 4")
print(f"- Fully connected layers: 3")