from collections import Counter
import nltk, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torchmetrics import Accuracy, Precision, Recall

nltk.download('punkt')

# Import data and labels
with open("words.json", 'r') as f1:
    words = json.load(f1)
with open("text.json", 'r') as f2:
    text = json.load(f2)
labels = np.load('labels.npy')

# Dictionaries to store the word to index mappings and vice versa
word2idx = {o:i for i,o in enumerate(words)}
idx2word = {i:o for i,o in enumerate(words)}

# Looking up the mapping dictionary and assigning the index to the respective words
for i, sentence in enumerate(text):
    text[i] = [word2idx[word] if word in word2idx else 0 for word in sentence]
    
# Defining a function that either shortens sentences or pads sentences with 0 to a fixed length
def pad_input(sentences, seq_len):
    features = np.zeros((len(sentences), seq_len),dtype=int)
    for ii, review in enumerate(sentences):
        if len(review) != 0:
            features[ii, -len(review):] = np.array(review)[:seq_len]
    return features

text = pad_input(text, 50)

# Splitting dataset
train_text, test_text, train_label, test_label = train_test_split(text, labels, test_size=0.2, random_state=42)

train_data = TensorDataset(torch.from_numpy(train_text), torch.from_numpy(train_label).long())
test_data = TensorDataset(torch.from_numpy(test_text), torch.from_numpy(test_label).long())


class CNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_filters, kernel_size, num_classes):
        super(CNNClassifier, self).__init__()
        
        # Layer 1: Embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Layer 2: 1D Convolution
        # in_channels = embed_dim, out_channels = num_filters
        self.conv1d = nn.Conv1d(in_channels=embed_dim, 
                                out_channels=num_filters, 
                                kernel_size=kernel_size,
                               padding=1,
                               stride=1)
        
        # Layer 3: Fully Connected / Linear
        self.fc = nn.Linear(num_filters, num_classes)

    def forward(self, x):
        # x shape: (batch_size, sequence_length)
        
        # 1. Embedding output: (batch_size, sequence_length, embed_dim)
        x = self.embedding(x)
        
        # 2. Reshape for Conv1d: (batch_size, embed_dim, sequence_length)
        x = x.permute(0, 2, 1)
        
        # 3. Convolution and Activation
        x = F.relu(self.conv1d(x))
        
        # 4. Global Max Pooling: (batch_size, num_filters)
        # We take the maximum value over the temporal dimension
        x = F.max_pool1d(x, kernel_size=x.shape[2]).squeeze(2)
        
        # 5. Classification
        logits = self.fc(x)
        
        return logits
    
train_loader = DataLoader(train_data,batch_size=128,shuffle=True)
test_loader = DataLoader(test_data,batch_size=128,shuffle=False)

vocab_size = len(word2idx) + 1
embed_dim = 64
num_filters = 100
kernal_size  = 3 
num_classes = len(np.unique(labels))


# Configuration based on provided parameters
epochs = 3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize the model and move to device
model = CNNClassifier(vocab_size, embed_dim, num_filters, kernal_size, num_classes).to(device)

# Optimization Setup
optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
criterion = nn.CrossEntropyLoss()

model.train()  # Set model to training mode

for epoch in range(epochs):
    running_loss = 0.0
    
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        # Move data to the same device as the model
        inputs, labels = inputs.to(device), labels.to(device)
        
        # 1. Zero the parameter gradients
        optimizer.zero_grad()
        
        # 2. Forward pass
        outputs = model(inputs)
        
        # 3. Calculate loss
        loss = criterion(outputs, labels)
        
        # 4. Backward pass (Backpropagation)
        loss.backward()
        
        # 5. Optimize (Update weights)
        optimizer.step()
        
        running_loss += loss.item()
        
        if (batch_idx + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

    epoch_loss = running_loss / len(train_loader)
    print(f'--- Epoch {epoch+1} Average Loss: {epoch_loss:.4f} ---')

print("Training Complete.")



# Initialize metrics from torchmetrics
# Assuming num_classes = 5 and task is multiclass
accuracy_metric = Accuracy(task="multiclass", num_classes=5).to(device)
precision_metric = Precision(task="multiclass", num_classes=5, average=None).to(device)
recall_metric = Recall(task="multiclass", num_classes=5, average=None).to(device)

model.eval()  # Set model to evaluation mode
predictions = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Forward pass
        logits = model(inputs)
        
        # Get the index of the max logit (predicted class)
        cat = torch.argmax(logits, dim=-1)
        
        # Store for metric calculation
        predictions.extend(cat.tolist())
        accuracy_metric(cat, labels)
        precision_metric(cat, labels)
        recall_metric(cat, labels)

# Calculate Accuracy (Scalar)
accuracy = accuracy_metric.compute().item()

# Calculate Precision and Recall per class and convert to lists
precision = precision_metric.compute().tolist()
recall = recall_metric.compute().tolist()
print(f"Test Accuracy: {accuracy:.4f}")
for i in range(num_classes):
    print(f"Class {i} -> Precision: {precision[i]:.4f}, Recall: {recall[i]:.4f}")
    
"""
output
Epoch [1/3], Step [10/32], Loss: 1.6885
Epoch [1/3], Step [20/32], Loss: 1.0054
Epoch [1/3], Step [30/32], Loss: 0.8726
--- Epoch 1 Average Loss: 1.5497 ---
Epoch [2/3], Step [10/32], Loss: 0.4960
Epoch [2/3], Step [20/32], Loss: 0.5970
Epoch [2/3], Step [30/32], Loss: 0.4828
--- Epoch 2 Average Loss: 0.4921 ---
Epoch [3/3], Step [10/32], Loss: 0.2260
Epoch [3/3], Step [20/32], Loss: 0.1328
Epoch [3/3], Step [30/32], Loss: 0.2284
--- Epoch 3 Average Loss: 0.1588 ---
Training Complete.
Test Accuracy: 0.7520
Class 0 -> Precision: 0.5919, Recall: 0.8385
Class 1 -> Precision: 0.8293, Recall: 0.5368
Class 2 -> Precision: 0.8265, Recall: 0.7500
Class 3 -> Precision: 0.8742, Recall: 0.6875
Class 4 -> Precision: 0.7558, Recall: 0.9286
"""