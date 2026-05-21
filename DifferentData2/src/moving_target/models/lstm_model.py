"""LSTM-based position estimation using temporal RSSI sequences.

Implements a PyTorch LSTM architecture for position estimation from BLE RSSI
sequences. Supports pre-training on static calibration data (hst/) by creating
synthetic repeated sequences, and fine-tuning on trajectory sliding window
sequences (trk/) with early stopping.

The model takes input of shape (batch, seq_len, 12) — sequences of RSSI
readings from 12 sensors — and outputs (batch, 2) predicted (x, y) positions.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from ..feature_engineer import SequenceFeature, StaticFeatureVector

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class LSTMConfig:
    """Configuration for the LSTM position estimation model.

    Attributes:
        input_size: Number of input features per timestep (12 sensors).
        hidden_size: Number of hidden units in each LSTM layer.
        num_layers: Number of stacked LSTM layers.
        output_size: Number of output values (2 for x, y coordinates).
        dropout: Dropout probability between LSTM layers (applied only
            when num_layers > 1).
        sequence_length: Number of timesteps per input sequence.
        batch_size: Mini-batch size for training.
        epochs: Maximum number of training epochs.
        learning_rate: Learning rate for Adam optimizer.
        early_stopping_patience: Number of consecutive epochs with increasing
            validation loss before stopping. Used during fine-tuning.
    """

    input_size: int = 12
    hidden_size: int = 64
    num_layers: int = 2
    output_size: int = 2
    dropout: float = 0.2
    sequence_length: int = 10
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.001
    early_stopping_patience: int = 10


# ---------------------------------------------------------------------------
# Model architecture (Task 7.1)
# ---------------------------------------------------------------------------


class PositionLSTM(nn.Module):
    """LSTM network for position estimation from RSSI sequences.

    Architecture:
        - Multi-layer LSTM with configurable hidden size and dropout
        - Fully connected output head: hidden_size → 32 → ReLU → 2

    The model takes the hidden state from the last timestep of the LSTM
    output and passes it through the FC head to produce (x, y) predictions.
    """

    def __init__(self, config: LSTMConfig):
        """Initialize the PositionLSTM model.

        Args:
            config: LSTMConfig with architecture hyperparameters.
        """
        super().__init__()
        self.config = config

        self.lstm = nn.LSTM(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )

        self.fc = nn.Sequential(
            nn.Linear(config.hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, config.output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the LSTM and FC head.

        Args:
            x: Input tensor of shape (batch, seq_len, 12).

        Returns:
            Output tensor of shape (batch, 2) with predicted (x, y) positions.
        """
        # LSTM output: (batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x)

        # Take the hidden state from the last timestep
        last_hidden = lstm_out[:, -1, :]  # shape: (batch, hidden_size)

        # Pass through fully connected output head
        return self.fc(last_hidden)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class LSTMResult:
    """Result from LSTM model training.

    Attributes:
        model: The trained PositionLSTM model.
        training_duration: Total training time in seconds.
        train_loss_history: List of mean training loss per epoch.
        val_loss_history: List of mean validation loss per epoch.
    """

    model: PositionLSTM
    training_duration: float
    train_loss_history: List[float] = field(default_factory=list)
    val_loss_history: List[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pre-training on static data (Task 7.2)
# ---------------------------------------------------------------------------


def pretrain_lstm(
    train_features: List[StaticFeatureVector],
    val_features: List[StaticFeatureVector],
    config: LSTMConfig = None,
    model: Optional[PositionLSTM] = None,
) -> LSTMResult:
    """Pre-train LSTM on static calibration data.

    Creates synthetic sequences by repeating each static feature vector
    `sequence_length` times to fill the sequence dimension. This teaches
    the LSTM the basic RSSI→position mapping before fine-tuning on
    temporal trajectory data.

    Args:
        train_features: List of StaticFeatureVector from hst/set_1.
        val_features: List of StaticFeatureVector from hst/set_2.
        config: LSTM hyperparameters. Uses defaults if None.
        model: Optional pre-existing model to continue training. If None,
            a new PositionLSTM is created.

    Returns:
        LSTMResult containing the pre-trained model and loss histories.

    Raises:
        ValueError: If training data has fewer than 2 samples.
    """
    if config is None:
        config = LSTMConfig()

    if len(train_features) < 2:
        raise ValueError(
            f"At least 2 training samples required, got {len(train_features)}"
        )

    # Create model if not provided
    if model is None:
        model = PositionLSTM(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Build synthetic sequences: repeat each feature vector seq_len times
    # Shape: (n_samples, seq_len, 12)
    train_sequences = np.array(
        [
            np.tile(sf.features, (config.sequence_length, 1))
            for sf in train_features
        ]
    )
    train_targets = np.array([[sf.x, sf.y] for sf in train_features])

    val_sequences = np.array(
        [
            np.tile(sf.features, (config.sequence_length, 1))
            for sf in val_features
        ]
    )
    val_targets = np.array([[sf.x, sf.y] for sf in val_features])

    # Convert to tensors
    train_X = torch.tensor(train_sequences, dtype=torch.float32).to(device)
    train_Y = torch.tensor(train_targets, dtype=torch.float32).to(device)
    val_X = torch.tensor(val_sequences, dtype=torch.float32).to(device)
    val_Y = torch.tensor(val_targets, dtype=torch.float32).to(device)

    # Create data loader
    train_dataset = TensorDataset(train_X, train_Y)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True
    )

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    train_loss_history: List[float] = []
    val_loss_history: List[float] = []

    start_time = time.time()

    for epoch in range(config.epochs):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        n_batches = 0

        for batch_X, batch_Y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_Y)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_train_loss / max(n_batches, 1)
        train_loss_history.append(avg_train_loss)

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_predictions = model(val_X)
            val_loss = criterion(val_predictions, val_Y).item()
        val_loss_history.append(val_loss)

        if (epoch + 1) % 20 == 0:
            logger.info(
                "Pre-train epoch %d/%d: train_loss=%.6f, val_loss=%.6f",
                epoch + 1,
                config.epochs,
                avg_train_loss,
                val_loss,
            )

    training_duration = time.time() - start_time

    logger.info(
        "LSTM pre-training complete: duration=%.2fs, final_val_loss=%.6f",
        training_duration,
        val_loss_history[-1] if val_loss_history else float("nan"),
    )

    return LSTMResult(
        model=model,
        training_duration=training_duration,
        train_loss_history=train_loss_history,
        val_loss_history=val_loss_history,
    )


# ---------------------------------------------------------------------------
# Fine-tuning on trajectory data (Task 7.3)
# ---------------------------------------------------------------------------


def finetune_lstm(
    train_sequences: List[SequenceFeature],
    val_sequences: List[SequenceFeature],
    config: LSTMConfig = None,
    model: Optional[PositionLSTM] = None,
) -> LSTMResult:
    """Fine-tune LSTM on trajectory sliding window sequences.

    Trains the model on real temporal sequences from trajectory data with
    early stopping. Validation loss is monitored, and training stops if it
    increases for `early_stopping_patience` consecutive epochs. The best
    model weights are restored on early stop.

    Args:
        train_sequences: List of SequenceFeature from training trajectories.
        val_sequences: List of SequenceFeature from validation trajectories.
        config: LSTM hyperparameters. Uses defaults if None.
        model: Optional pre-trained model to fine-tune. If None, a new
            PositionLSTM is created.

    Returns:
        LSTMResult containing the fine-tuned model and loss histories.

    Raises:
        ValueError: If training data has fewer than 2 samples.
    """
    if config is None:
        config = LSTMConfig()

    if len(train_sequences) < 2:
        raise ValueError(
            f"At least 2 training samples required, got {len(train_sequences)}"
        )

    # Create model if not provided
    if model is None:
        model = PositionLSTM(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Build arrays from SequenceFeature objects
    # Shape: (n_samples, seq_len, 12)
    train_X_np = np.array([sf.rssi_sequence for sf in train_sequences])
    train_Y_np = np.array([[sf.x_true, sf.y_true] for sf in train_sequences])

    val_X_np = np.array([sf.rssi_sequence for sf in val_sequences])
    val_Y_np = np.array([[sf.x_true, sf.y_true] for sf in val_sequences])

    # Convert to tensors
    train_X = torch.tensor(train_X_np, dtype=torch.float32).to(device)
    train_Y = torch.tensor(train_Y_np, dtype=torch.float32).to(device)
    val_X = torch.tensor(val_X_np, dtype=torch.float32).to(device)
    val_Y = torch.tensor(val_Y_np, dtype=torch.float32).to(device)

    # Create data loader
    train_dataset = TensorDataset(train_X, train_Y)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True
    )

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    train_loss_history: List[float] = []
    val_loss_history: List[float] = []

    # Early stopping state
    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    start_time = time.time()

    for epoch in range(config.epochs):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        n_batches = 0

        for batch_X, batch_Y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_Y)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_train_loss / max(n_batches, 1)
        train_loss_history.append(avg_train_loss)

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_predictions = model(val_X)
            val_loss = criterion(val_predictions, val_Y).item()
        val_loss_history.append(val_loss)

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 20 == 0:
            logger.info(
                "Fine-tune epoch %d/%d: train_loss=%.6f, val_loss=%.6f, "
                "patience=%d/%d",
                epoch + 1,
                config.epochs,
                avg_train_loss,
                val_loss,
                patience_counter,
                config.early_stopping_patience,
            )

        # Stop if patience exhausted
        if patience_counter >= config.early_stopping_patience:
            logger.info(
                "Early stopping at epoch %d: val_loss did not improve for "
                "%d consecutive epochs. Best val_loss=%.6f",
                epoch + 1,
                config.early_stopping_patience,
                best_val_loss,
            )
            break

    # Restore best model weights
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    training_duration = time.time() - start_time

    logger.info(
        "LSTM fine-tuning complete: duration=%.2fs, best_val_loss=%.6f, "
        "epochs_run=%d",
        training_duration,
        best_val_loss,
        len(train_loss_history),
    )

    return LSTMResult(
        model=model,
        training_duration=training_duration,
        train_loss_history=train_loss_history,
        val_loss_history=val_loss_history,
    )


# ---------------------------------------------------------------------------
# Prediction (Task 7.4)
# ---------------------------------------------------------------------------


def predict_lstm(
    sequences: List[SequenceFeature],
    model: PositionLSTM,
) -> np.ndarray:
    """Predict (x, y) positions from RSSI sequences using the trained LSTM.

    Performs batch inference on the provided sequence features. The model
    is set to evaluation mode and gradients are disabled for efficiency.

    Args:
        sequences: List of SequenceFeature objects, each with rssi_sequence
            of shape (seq_len, 12).
        model: Trained PositionLSTM model.

    Returns:
        Array of shape (n, 2) with predicted (x, y) positions.
    """
    if len(sequences) == 0:
        return np.empty((0, 2))

    device = next(model.parameters()).device

    # Stack sequences into array of shape (n, seq_len, 12)
    X_np = np.array([sf.rssi_sequence for sf in sequences])
    X = torch.tensor(X_np, dtype=torch.float32).to(device)

    model.eval()
    with torch.no_grad():
        predictions = model(X)

    return predictions.cpu().numpy()


# ---------------------------------------------------------------------------
# Persistence (Task 7.4)
# ---------------------------------------------------------------------------


def save_lstm(result: LSTMResult, model_dir: Path) -> None:
    """Save trained LSTM model state dict to disk.

    Saves the model state dictionary as `lstm_model.pt` in the specified
    model directory.

    Args:
        result: LSTMResult containing the trained model.
        model_dir: Directory where the model file will be saved.
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "lstm_model.pt"
    torch.save(result.model.state_dict(), model_path)

    logger.info("LSTM model saved to %s", model_path)


def load_lstm(model_dir: Path, config: LSTMConfig = None) -> LSTMResult:
    """Load trained LSTM model state dict from disk.

    Loads `lstm_model.pt` from the specified model directory and creates
    a PositionLSTM model with the given config, then loads the saved weights.

    Args:
        model_dir: Directory containing the saved model file.
        config: LSTMConfig to reconstruct the model architecture. Uses
            defaults if None.

    Returns:
        LSTMResult with the loaded model. Training duration and loss
        histories are empty since they are not persisted.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if config is None:
        config = LSTMConfig()

    model_dir = Path(model_dir)
    model_path = model_dir / "lstm_model.pt"

    if not model_path.exists():
        raise FileNotFoundError(f"LSTM model file not found: {model_path}")

    model = PositionLSTM(config)
    model.load_state_dict(
        torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
    )
    model.eval()

    logger.info("LSTM model loaded from %s", model_path)

    return LSTMResult(
        model=model,
        training_duration=0.0,
        train_loss_history=[],
        val_loss_history=[],
    )
