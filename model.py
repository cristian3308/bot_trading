import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from typing import List, Tuple, Dict, Any

class TradingMLP(nn.Module):
    """
    Feed-forward Multi-Layer Perceptron (MLP) for predicting trading signals.
    Outputs raw logits for 3 classes: [Hold, Buy, Sell].
    """
    def __init__(self, input_dim: int, hidden_dims: List[int] = [64, 32, 16], dropout_rate: float = 0.2):
        super(TradingMLP, self).__init__()
        
        layers = []
        current_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim) if h_dim > 16 else nn.Identity()) # LN for stability
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout_rate))
            current_dim = h_dim
            
        layers.append(nn.Linear(current_dim, 3)) # Logits for Hold, Buy, Sell
        self.net = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handles both 1D (single item) and 2D tensors
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)
    
    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Returns action probabilities after softmax."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=-1)
        return probs

class ReplayBuffer:
    """
    Experience Replay Buffer to prevent catastrophic forgetting during online updates.
    """
    def __init__(self, capacity: int = 2000):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, features: np.ndarray, label: int):
        """Saves a (features, label) transition."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (features, label)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples a random batch of transitions."""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        features_list, labels_list = zip(*batch)
        
        features_tensor = torch.tensor(np.array(features_list), dtype=torch.float32)
        labels_tensor = torch.tensor(labels_list, dtype=torch.long)
        return features_tensor, labels_tensor

    def __len__(self) -> int:
        return len(self.buffer)

def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """
    Computes balanced class weights based on label frequencies.
    Prevents bias towards 'Hold' when learning.
    """
    _, counts = np.unique(labels, return_counts=True)
    if len(counts) < 3: # Handle case when not all categories are represented
        return torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    
    total = sum(counts)
    # Inverse frequency formula: weight = total / (classes * count)
    weights = total / (3.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)

def train_offline(model: nn.Module, 
                  X_train: np.ndarray, 
                  y_train: np.ndarray, 
                  X_val: np.ndarray, 
                  y_val: np.ndarray, 
                  epochs: int = 50, 
                  batch_size: int = 128, 
                  lr: float = 1e-3, 
                  weight_decay: float = 1e-4) -> Dict[str, Any]:
    """
    Trains the MLP model using standard offline pre-training on historical data.
    Includes early stopping and learning rate reduction in plateaus.
    """
    # Calculate weighted loss
    class_weights = compute_class_weights(y_train)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    
    dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    best_val_loss = float('inf')
    best_weights = None
    patience = 8
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
            _, preds = torch.max(logits, 1)
            correct_train += (preds == batch_y).sum().item()
            total_train += batch_X.size(0)
            
        train_loss /= total_train
        train_acc = correct_train / total_train
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = criterion(val_logits, y_val_tensor).item()
            _, val_preds = torch.max(val_logits, 1)
            val_acc = (val_preds == y_val_tensor).sum().item() / X_val_tensor.size(0)
            
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1:02d}/{epochs}: Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%}")
        
        # Early Stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break
                
    if best_weights is not None:
        model.load_state_dict(best_weights)
        
    return history

def online_step(model: nn.Module, 
                features: np.ndarray, 
                label: int, 
                optimizer: optim.Optimizer, 
                criterion: nn.Module, 
                replay_buffer: ReplayBuffer, 
                replay_batch_size: int = 32, 
                replay_times: int = 1) -> float:
    """
    Performs a single online learning update step on a new bar and optionally uses 
    the experience replay buffer to consolidate weights and prevent catastrophic forgetting.
    """
    model.train()
    
    # 1. Update with the newly observed bar
    feat_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0) # (1, num_features)
    lbl_tensor = torch.tensor([label], dtype=torch.long)
    
    optimizer.zero_grad()
    logits = model(feat_tensor)
    loss = criterion(logits, lbl_tensor)
    loss.backward()
    optimizer.step()
    
    total_loss = loss.item()
    
    # 2. Add to replay buffer
    replay_buffer.push(features, label)
    
    # 3. Sample from replay buffer and update again to consolidate knowledge
    if len(replay_buffer) >= replay_batch_size and replay_times > 0:
        for _ in range(replay_times):
            rep_feat, rep_lbl = replay_buffer.sample(replay_batch_size)
            optimizer.zero_grad()
            logits_rep = model(rep_feat)
            loss_rep = criterion(logits_rep, rep_lbl)
            loss_rep.backward()
            optimizer.step()
            total_loss += loss_rep.item()
            
        total_loss /= (1 + replay_times)
            
    return total_loss

if __name__ == "__main__":
    # Smoke testing neural network code
    print("Testing TradingMLP initialized...")
    net = TradingMLP(input_dim=10)
    print("Network layers:")
    print(net)
    
    # Dummy input
    dummy_x = torch.randn(5, 10)
    dummy_out = net(dummy_x)
    print("Logits shape:", dummy_out.shape)
    
    probs = net.predict_probs(dummy_x)
    print("Softmax probs:", probs)
    
    buffer = ReplayBuffer(capacity=100)
    for i in range(50):
        buffer.push(np.random.randn(10), random.choice([0, 1, 2]))
    print(f"Replay buffer size check: {len(buffer)}")
    
    f_batch, l_batch = buffer.sample(10)
    print("Replay sample features shape:", f_batch.shape)
    print("Replay sample labels shape:", l_batch.shape)
    print("Model.py module passes smoke test!")
