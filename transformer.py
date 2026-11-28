
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score



# ===== 1. Dataset Class =====
class EmotionCauseDataset(Dataset):
    def __init__(self, data_list):
        """
        Args:
            data_list: List of dictionaries containing dialogue features and targets
        """
        self.data = data_list
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Each dialogue features shapes:
        # text_feat: [num_utterances, 768]
        # audio_feat: [num_utterances, 512]
        # video_feat: [num_utterances, 1024]
        
        return {
            'dialogue_id': item['dialogue_id'],
            'text_feat': item['text_feat'],
            'audio_feat': item['audio_feat'],
            'video_feat': item['video_feat'],
            'emotion_target': item['emotion_target'],  # [num_utterances]
            'cause_target': item['cause_target'],      # [num_utterances]
            'num_utterances': len(item['utterances'])
        }

# ===== 2. Model Architecture =====
class MultiModalTransformer(nn.Module):
    def __init__(self, text_dim=768, audio_dim=512, video_dim=1024, 
                 hidden_dim=512, num_heads=8, num_layers=4, dropout=0.1):
        super().__init__()
        
        # Feature dimension for each modality
        self.text_dim = text_dim
        self.audio_dim = audio_dim
        self.video_dim = video_dim
        self.combined_dim = text_dim + audio_dim + video_dim
        
        # Projection layers to map each modality to a common space
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.video_proj = nn.Linear(video_dim, hidden_dim)
        
        # Feature fusion layer
        self.fusion_layer = nn.Linear(3 * hidden_dim, hidden_dim)
        
        # Cross-modal transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layers
        self.emotion_classifier = nn.Linear(hidden_dim, 1)
        self.cause_classifier = nn.Linear(hidden_dim, 1)
    
    def forward(self, text_feat, audio_feat, video_feat):
        """
        Args:
            text_feat: [batch_size, seq_len, text_dim]
            audio_feat: [batch_size, seq_len, audio_dim]
            video_feat: [batch_size, seq_len, video_dim]
        
        Returns:
            emotion_logits: [batch_size, seq_len]
            cause_logits: [batch_size, seq_len]
        """
        batch_size, seq_len = text_feat.shape[0], text_feat.shape[1]
        
        # Project each modality
        text_hidden = self.text_proj(text_feat)    # [B, seq_len, hidden_dim]
        audio_hidden = self.audio_proj(audio_feat) # [B, seq_len, hidden_dim]
        video_hidden = self.video_proj(video_feat) # [B, seq_len, hidden_dim]
        
        # Concat features from different modalities for each utterance
        concat_features = torch.cat([text_hidden, audio_hidden, video_hidden], dim=2)  # [B, seq_len, 3*hidden_dim]
        
        # Fuse modalities
        fused_features = self.fusion_layer(concat_features)  # [B, seq_len, hidden_dim]
        fused_features = F.relu(fused_features)
        
        # Apply transformer encoder for contextualization
        context_features = self.transformer(fused_features)  # [B, seq_len, hidden_dim]
        
        # Get predictions for each utterance
        emotion_logits = self.emotion_classifier(context_features).squeeze(-1)  # [B, seq_len]
        cause_logits = self.cause_classifier(context_features).squeeze(-1)      # [B, seq_len]
        
        return emotion_logits, cause_logits

# ===== 3. Training Functions =====
def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    # Loss functions - handle class imbalance with pos_weight
    emotion_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0], device=device))
    cause_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0], device=device))
    
    for batch in dataloader:
        # Move batch to device
        text_feat = batch['text_feat'].to(device)          # [B, seq_len, text_dim]
        audio_feat = batch['audio_feat'].to(device)        # [B, seq_len, audio_dim]
        video_feat = batch['video_feat'].to(device)        # [B, seq_len, video_dim]
        emotion_target = batch['emotion_target'].to(device).float()  # [B, seq_len]
        cause_target = batch['cause_target'].to(device).float()      # [B, seq_len]
        
        # Forward pass
        emotion_logits, cause_logits = model(text_feat, audio_feat, video_feat)
        
        # Calculate loss
        emotion_loss = emotion_criterion(emotion_logits, emotion_target)
        cause_loss = cause_criterion(cause_logits, cause_target)
        
        # Combined loss
        loss = emotion_loss + cause_loss
        
        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    model.eval()
    all_emotion_preds = []
    all_emotion_targets = []
    all_cause_preds = []
    all_cause_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Move batch to device
            text_feat = batch['text_feat'].to(device)
            audio_feat = batch['audio_feat'].to(device)
            video_feat = batch['video_feat'].to(device)
            emotion_target = batch['emotion_target'].to(device)
            cause_target = batch['cause_target'].to(device)
            
            # Forward pass
            emotion_logits, cause_logits = model(text_feat, audio_feat, video_feat)
            
            # Convert logits to predictions (binary)
            emotion_preds = (torch.sigmoid(emotion_logits) > 0.5).float()
            cause_preds = (torch.sigmoid(cause_logits) > 0.5).float()
            
            # Collect predictions and targets
            all_emotion_preds.append(emotion_preds.cpu())
            all_emotion_targets.append(emotion_target.cpu())
            all_cause_preds.append(cause_preds.cpu())
            all_cause_targets.append(cause_target.cpu())
    
    # Concatenate all batches
    all_emotion_preds = torch.cat(all_emotion_preds, dim=0).numpy().flatten()
    all_emotion_targets = torch.cat(all_emotion_targets, dim=0).numpy().flatten()
    all_cause_preds = torch.cat(all_cause_preds, dim=0).numpy().flatten()
    all_cause_targets = torch.cat(all_cause_targets, dim=0).numpy().flatten()
    
    # Calculate metrics
    emotion_f1 = f1_score(all_emotion_targets, all_emotion_preds)
    emotion_precision = precision_score(all_emotion_targets, all_emotion_preds, zero_division=0)
    emotion_recall = recall_score(all_emotion_targets, all_emotion_preds, zero_division=0)
    
    cause_f1 = f1_score(all_cause_targets, all_cause_preds)
    cause_precision = precision_score(all_cause_targets, all_cause_preds, zero_division=0)
    cause_recall = recall_score(all_cause_targets, all_cause_preds, zero_division=0)
    
    # Calculate pair metrics (emotion-cause pair extraction)
    # A pair is correct if both emotion and cause are correctly predicted
    pair_correct = ((all_emotion_preds == all_emotion_targets) & 
                   (all_cause_preds == all_cause_targets)).sum()
    pair_total = len(all_emotion_targets)
    pair_accuracy = pair_correct / pair_total
    
    metrics = {
        "emotion_f1": emotion_f1,
        "emotion_precision": emotion_precision,
        "emotion_recall": emotion_recall,
        "cause_f1": cause_f1,
        "cause_precision": cause_precision,
        "cause_recall": cause_recall,
        "pair_accuracy": pair_accuracy
    }
    
    return metrics



# ===== 4. Main Training Loop =====
def train_model(train_data, val_data, model_params, training_params):

    # Create datasets and dataloaders
    train_dataset = EmotionCauseDataset(train_data)
    val_dataset = EmotionCauseDataset(val_data)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=training_params['batch_size'],
        shuffle=True,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=training_params['batch_size'],
        shuffle=False,
        collate_fn=collate_fn
    )
    
    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiModalTransformer(**model_params).to(device)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_params['learning_rate'],
        weight_decay=training_params['weight_decay']
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=2, 
        verbose=True
    )
    
    # Training loop
    best_val_f1 = 0
    for epoch in range(training_params['num_epochs']):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device)
        
        # Evaluate
        val_metrics = evaluate(model, val_loader, device)
        
        # Update learning rate based on validation loss
        val_f1 = (val_metrics['emotion_f1'] + val_metrics['cause_f1']) / 2
        scheduler.step(1 - val_f1)  # Scheduler expects loss (1-F1)
        
        # Print progress
        print(f"Epoch {epoch+1}/{training_params['num_epochs']}:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Emotion - F1: {val_metrics['emotion_f1']:.4f}, P: {val_metrics['emotion_precision']:.4f}, R: {val_metrics['emotion_recall']:.4f}")
        print(f"  Cause  - F1: {val_metrics['cause_f1']:.4f}, P: {val_metrics['cause_precision']:.4f}, R: {val_metrics['cause_recall']:.4f}")
        print(f"  Pair Accuracy: {val_metrics['pair_accuracy']:.4f}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), f"best_model_epoch{epoch+1}.pt")
            print(f"  Saved new best model with F1: {val_f1:.4f}")
    
    return model

# ===== 5. Custom Collate Function =====
def collate_fn(batch):
    """
    Custom collate function to handle variable sequence lengths
    """
    # Get max sequence length in this batch
    max_len = max([item['text_feat'].shape[0] for item in batch])
    
    # Initialize batch tensors
    batch_size = len(batch)
    text_dim = batch[0]['text_feat'].shape[1]
    audio_dim = batch[0]['audio_feat'].shape[1]
    video_dim = batch[0]['video_feat'].shape[1]
    
    batch_text = torch.zeros(batch_size, max_len, text_dim)
    batch_audio = torch.zeros(batch_size, max_len, audio_dim)
    batch_video = torch.zeros(batch_size, max_len, video_dim)
    batch_emotion = torch.zeros(batch_size, max_len)
    batch_cause = torch.zeros(batch_size, max_len)
    
    # Fill in batch tensors
    for i, item in enumerate(batch):
        seq_len = item['text_feat'].shape[0]
        batch_text[i, :seq_len] = item['text_feat']
        batch_audio[i, :seq_len] = item['audio_feat']
        batch_video[i, :seq_len] = item['video_feat']
        batch_emotion[i, :seq_len] = item['emotion_target']
        batch_cause[i, :seq_len] = item['cause_target']
    
    return {
        'dialogue_id': [item['dialogue_id'] for item in batch],
        'text_feat': batch_text,
        'audio_feat': batch_audio,
        'video_feat': batch_video,
        'emotion_target': batch_emotion,
        'cause_target': batch_cause
    }

# ===== 6. Usage Example =====
if __name__ == "__main__":
    # Example of how to use the code
    
    # Create dummy data for demonstration
    # In practice, load your real data here
    dummy_train_data = []
    dummy_val_data = []
    
    for i in range(100):  # Create 100 training examples
        num_utterances = 10
        dummy_train_data.append({
            'dialogue_id': i,
            'utterances': ["utterance"] * num_utterances,
            'text_feat': torch.randn(num_utterances, 768),
            'audio_feat': torch.randn(num_utterances, 512),
            'video_feat': torch.randn(num_utterances, 1024),
            'emotion_target': torch.randint(0, 2, (num_utterances,)),  # Binary labels
            'cause_target': torch.randint(0, 2, (num_utterances,))     # Binary labels
        })
    
    for i in range(20):  # Create 20 validation examples
        num_utterances = 10
        dummy_val_data.append({
            'dialogue_id': i + 100,
            'utterances': ["utterance"] * num_utterances,
            'text_feat': torch.randn(num_utterances, 768),
            'audio_feat': torch.randn(num_utterances, 512),
            'video_feat': torch.randn(num_utterances, 1024),
            'emotion_target': torch.randint(0, 2, (num_utterances,)),
            'cause_target': torch.randint(0, 2, (num_utterances,))
        })
    
    # Define model and training parameters
    model_params = {
        'text_dim': 768,
        'audio_dim': 512,
        'video_dim': 1024,
        'hidden_dim': 256,
        'num_heads': 4,
        'num_layers': 3,
        'dropout': 0.2
    }
    
    training_params = {
        'batch_size': 8,
        'learning_rate': 2e-5,
        'weight_decay': 1e-4,
        'num_epochs': 10
    }
    
    # Train the model
    model = train_model(dummy_train_data, dummy_val_data, model_params, training_params)
    
    # Save the final model
    torch.save(model.state_dict(), "final_model.pt")
    
    print("Training completed!")

# ===== 7. Inference Function =====
def predict(model, dialogue_data, device):

    model.eval()
    
    # Prepare input
    text_feat = dialogue_data['text_feat'].unsqueeze(0).to(device)  # Add batch dimension
    audio_feat = dialogue_data['audio_feat'].unsqueeze(0).to(device)
    video_feat = dialogue_data['video_feat'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Forward pass
        emotion_logits, cause_logits = model(text_feat, audio_feat, video_feat)
        
        # Get probabilities and predictions
        emotion_prob = torch.sigmoid(emotion_logits).squeeze(0).cpu()
        cause_prob = torch.sigmoid(cause_logits).squeeze(0).cpu()
        
        emotion_pred = (emotion_prob > 0.5).int()
        cause_pred = (cause_prob > 0.5).int()
    
    return emotion_pred, cause_pred, emotion_prob,cause_prob
