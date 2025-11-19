import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import json
from model import PureLSTMClassifier
from tqdm import tqdm
import os

class MusicGenreDataset(Dataset):
    """Custom Dataset for Music Genre Classification"""
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # Reshape features to (1, num_features) for LSTM input
        # LSTM expects (seq_length, features), here seq_length=1
        feature = self.features[idx].unsqueeze(0)  # Shape: (1, 58)
        label = self.labels[idx]
        return feature, label


def load_and_preprocess_data(csv_path):
    """Load and preprocess the GTZAN dataset"""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Drop filename and length columns
    df = df.drop(['filename', 'length'], axis=1)
    
    # Separate features and labels
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Genres: {list(label_encoder.classes_)}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler


def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    """Train the LSTM model"""
    best_val_acc = 0.0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for features, labels in train_bar:
            features, labels = features.to(device), labels.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_bar.set_postfix({'loss': loss.item(), 'acc': 100 * correct / total})
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100 * correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'outputs/best_model.pth')
            print(f'✓ Saved best model (Val Acc: {val_acc:.2f}%)')
        print('-' * 60)
    
    return train_losses, val_losses, train_accs, val_accs


def main():
    # Hyperparameters
    INPUT_SIZE = 57  # Number of features (updated from actual data)
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    NUM_CLASSES = 10  # 10 music genres
    DROPOUT = 0.3
    BATCH_SIZE = 32
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.001
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load and preprocess data
    csv_path = 'Data/features_30_sec.csv'
    X_train, X_test, y_train, y_test, label_encoder, scaler = load_and_preprocess_data(csv_path)
    
    # Create datasets and dataloaders
    train_dataset = MusicGenreDataset(X_train, y_train)
    test_dataset = MusicGenreDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model
    model = PureLSTMClassifier(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT
    ).to(device)
    
    print(f'\nModel Architecture:')
    print(model)
    print(f'\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Train the model
    print('\nStarting training...')
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, test_loader, criterion, optimizer, NUM_EPOCHS, device
    )
    
    # Load best model for final evaluation
    model.load_state_dict(torch.load('outputs/best_model.pth'))
    model.eval()
    
    # Final test evaluation
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    final_acc = 100 * correct / total
    print(f'\n{"="*60}')
    print(f'Final Test Accuracy: {final_acc:.2f}%')
    print(f'{"="*60}')
    
    # Save preprocessing objects and metadata
    with open('outputs/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    with open('outputs/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Save model metadata
    metadata = {
        'input_size': INPUT_SIZE,
        'hidden_size': HIDDEN_SIZE,
        'num_layers': NUM_LAYERS,
        'num_classes': NUM_CLASSES,
        'dropout': DROPOUT,
        'genres': label_encoder.classes_.tolist(),
        'final_test_accuracy': final_acc
    }
    
    with open('outputs/model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print('\n✓ Training complete!')
    print('✓ Best model saved as: outputs/best_model.pth')
    print('✓ Label encoder saved as: outputs/label_encoder.pkl')
    print('✓ Scaler saved as: outputs/scaler.pkl')
    print('✓ Metadata saved as: outputs/model_metadata.json')


if __name__ == "__main__":
    main()
