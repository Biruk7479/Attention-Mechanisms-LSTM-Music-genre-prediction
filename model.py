import torch
import torch.nn as nn

class PureLSTMClassifier(nn.Module):

    def __init__(self, input_size=57, hidden_size=128, num_layers=2, num_classes=10, dropout=0.3):
        super(PureLSTMClassifier, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Pure LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False  
        )
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, seq_length, input_size)
        # For static features, seq_length = 1
        
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        lstm_out, (hn, cn) = self.lstm(x, (h0, c0))
        
        # Get the last hidden state
        out = lstm_out[:, -1, :]
        
        # Apply dropout
        out = self.dropout(out)
        
        # Pass through fully connected layers
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out
    
    def predict(self, x):
        """Make predictions with softmax probabilities"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = torch.softmax(logits, dim=1)
        return probabilities


if __name__ == "__main__":
    # Test the model
    model = PureLSTMClassifier(input_size=57, hidden_size=128, num_layers=2, num_classes=10)
    
    # Create dummy input (batch_size=4, seq_length=1, features=57)
    dummy_input = torch.randn(4, 1, 57)
    
    # Forward pass
    output = model(dummy_input)
    print(f"Model output shape: {output.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Test prediction
    probs = model.predict(dummy_input)
    print(f"Prediction probabilities shape: {probs.shape}")
