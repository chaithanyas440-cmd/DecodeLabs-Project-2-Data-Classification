
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------- Load Dataset ----------------
# Loading the built-in Iris flower dataset from scikit-learn
iris_dataset = load_iris()

# The actual measurements of the flowers (input data)
flower_features = iris_dataset.data

# The correct species for each flower (output data / labels)
flower_labels = iris_dataset.target

# Names of the 4 measurements used as features
feature_names = iris_dataset.feature_names

# Names of the 3 flower species (setosa, versicolor, virginica)
species_names = [str(name) for name in iris_dataset.target_names]

print("=" * 60)
print("      IRIS FLOWER CLASSIFICATION PROJECT (KNN)")
print("=" * 60)

# ---------------- Explore Dataset ----------------
# Printing basic information so we understand the dataset first
print("\n--- Dataset Information ---")
print("Feature Names:", feature_names)
print("Target (Species) Names:", species_names)
print("Shape of Feature Data (rows, columns):", flower_features.shape)
print("Shape of Label Data:", flower_labels.shape)

# Showing the first 10 samples from the dataset
print("\n--- First 10 Samples in the Dataset ---")
print("(Sepal Length, Sepal Width, Petal Length, Petal Width) -> Species")
for sample_index in range(10):
    sample_data = flower_features[sample_index]
    sample_species = species_names[flower_labels[sample_index]]
    print(sample_data, "->", sample_species)

# ---------------- Prepare Data ----------------
# Splitting the dataset into training data (80%) and testing data (20%)
# random_state=42 makes sure we get the same split every time we run the code
x_train, x_test, y_train, y_test = train_test_split(
    flower_features, flower_labels, test_size=0.2, random_state=42
)

print("\n--- Train / Test Split ---")
print("Total Samples:", flower_features.shape[0])
print("Training Samples:", x_train.shape[0])
print("Testing Samples:", x_test.shape[0])

# ---------------- Train Model ----------------
# K value decides how many nearest neighbors the model looks at.
# You can change this single variable to experiment with different results.
k_value = 5

# Creating the KNN classifier with the chosen k value
knn_classifier = KNeighborsClassifier(n_neighbors=k_value)

# Training the model using the training data
knn_classifier.fit(x_train, y_train)

print("\n--- Model Training ---")
print("KNN model trained successfully with k =", k_value)

# ---------------- Predict Results ----------------
# Using the trained model to predict species for the test data
predicted_species = knn_classifier.predict(x_test)

# ---------------- Evaluate Model ----------------
# Checking how many predictions were correct
model_accuracy = accuracy_score(y_test, predicted_species)

# Confusion matrix shows correct vs incorrect predictions for each species
matrix_result = confusion_matrix(y_test, predicted_species)

# Classification report shows precision, recall, and f1-score for each species
report_result = classification_report(y_test, predicted_species, target_names=species_names)

print("\n" + "=" * 60)
print("                  MODEL EVALUATION")
print("=" * 60)
print("Model Accuracy: {:.2f}%".format(model_accuracy * 100))

print("\nConfusion Matrix:")
print(matrix_result)

print("\nClassification Report:")
print(report_result)

# ---------------- Actual vs Predicted Comparison ----------------
# Comparing actual species with predicted species for a few test samples
print("=" * 60)
print("         ACTUAL vs PREDICTED (First 10 Test Samples)")
print("=" * 60)
comparison_count = 10
for sample_index in range(comparison_count):
    actual_name = species_names[y_test[sample_index]]
    predicted_name = species_names[predicted_species[sample_index]]
    match_status = "Correct" if actual_name == predicted_name else "Wrong"
    print(f"Sample {sample_index + 1}: Actual = {actual_name}, "
          f"Predicted = {predicted_name}  [{match_status}]")

# ---------------- Predict a Custom Flower Sample ----------------
# Here we manually enter measurements for one new flower and ask
# the trained model to guess which species it belongs to.
# Format: [sepal length, sepal width, petal length, petal width]
custom_flower_sample = np.array([[5.8, 2.7, 4.1, 1.0]])

custom_prediction = knn_classifier.predict(custom_flower_sample)
predicted_flower_name = species_names[custom_prediction[0]]

print("\n" + "=" * 60)
print("            CUSTOM FLOWER PREDICTION")
print("=" * 60)
print("Custom Sample Measurements:", custom_flower_sample[0])
print("Predicted Species:", predicted_flower_name)

# ---------------- Project Summary ----------------
print("\n" + "=" * 60)
print("                  PROJECT SUMMARY")
print("=" * 60)
print("Dataset Used        : Iris Flower Dataset (scikit-learn)")
print("Total Samples        :", flower_features.shape[0])
print("Number of Features   :", flower_features.shape[1])
print("Flower Species       :", species_names)
print("Training Samples     :", x_train.shape[0])
print("Testing Samples      :", x_test.shape[0])
print("Algorithm Used       : K-Nearest Neighbors (KNN)")
print("K Value Used         :", k_value)
print("Model Accuracy       : {:.2f}%".format(model_accuracy * 100))
print("Custom Sample Result :", predicted_flower_name)
print("=" * 60)
print("Program Completed Successfully.")
print("=" * 60)