import pandas as pd 
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# --- 1. Configuration & Hyperparameters ---
BATCH_SIZE = 64          # Number of images to process at once
LEARNING_RATE = 0.001    # Step size for the optimizer
EPOCHS = 5               # Number of passes over the entire dataset

# Device configuration: Use CPU for your setup
device = torch.device('cpu')
print(f"Using device: {device}")

# --- 2. Load and Prepare the MNIST Dataset ---
# Transform: Convert images to tensors and normalize pixel values to range [-1, 1]
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Download the training and test datasets
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# Create data loaders to feed data into the model in batches
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 3. Define the CNN Model Architecture ---
class CustomCNN(nn.Module):
    def __init__(self):
        super(CustomCNN, self).__init__()
        # Convolutional Block 1: Input 1x28x28 -> Output 32x14x14
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        # Convolutional Block 2: Input 32x14x14 -> Output 64x7x7
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        # Max-pooling layer (used after each conv block)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully Connected (Dense) Layers for classification
        # After pooling, the feature map size is 64 * 7 * 7 = 3136
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)  # 10 output classes for digits 0-9

        # Dropout layer to prevent overfitting
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        # Pass through first conv layer -> activation -> pooling
        x = self.pool(F.relu(self.conv1(x)))
        # Pass through second conv layer -> activation -> pooling
        x = self.pool(F.relu(self.conv2(x)))

        # Flatten the 2D feature maps for the fully connected layers
        x = x.view(-1, 64 * 7 * 7)

        # Pass through first FC layer -> activation -> dropout
        x = self.dropout(F.relu(self.fc1(x)))
        # Pass through final FC layer (output layer)
        x = self.fc2(x)
        return x

# Initialize the model and move it to the CPU
model = CustomCNN().to(device)

# --- 4. Define Loss Function and Optimizer ---
criterion = nn.CrossEntropyLoss()  # Standard loss for multi-class classification
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 5. Training Loop ---
print("Starting training...")
for epoch in range(EPOCHS):
    model.train()  # Set model to training mode
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass: compute predictions
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backward pass: compute gradients
        loss.backward()

        # Optimizer step: update weights
        optimizer.step()

        running_loss += loss.item()

    # Print statistics for the epoch
    avg_loss = running_loss / len(train_loader)
    print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}')

print("Training finished!")

# --- 6. Evaluation on Test Set ---
model.eval()  # Set model to evaluation mode
correct = 0
total = 0

with torch.no_grad():  # Disable gradient calculation for evaluation
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f'Accuracy of the network on the 10,000 test images: {accuracy:.2f} %')


# Now create the submission file 
# Load the data from competition 
test_df = pd.read_csv('test.csv')

# Convert test data to PyTorch tensor and reshape to (N, 1, 28, 28)

test_images = test_df.values.astype('float32')
test_images = test_images.reshape(-1, 1, 28, 28)   # 1 channel, 28x28
test_images = (test_images / 255.0 - 0.5) / 0.5    # Normalize same as training (mean 0.5, std 0.5)
test_tensor = torch.tensor(test_images).to(device)


# Run predictions
model.eval()
predictions = []
with torch.no_grad():
    # Process in batches to avoid memory issues
    batch_size = 64
    for i in range(0, len(test_tensor), batch_size):
        batch = test_tensor[i:i+batch_size]
        outputs = model(batch)
        _, preds = torch.max(outputs, 1)
        predictions.extend(preds.cpu().numpy())

# Create submission file
submission = pd.DataFrame({
    'ImageId': range(1, len(predictions) + 1),
    'Label': predictions
})
submission.to_csv('submission.csv', index=False)
print("✅ submission.csv created – upload this to Kaggle!")