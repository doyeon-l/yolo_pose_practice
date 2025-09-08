import os
import glob
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import platform

# 폰트 설정
plt.rcParams['axes.unicode_minus'] = False
if platform.system() == 'Windows':
    plt.rcParams['font.family'] = 'Malgun Gothic'

# -----------------------------
# CSV → Sliding Window Dataset
# -----------------------------
class PoseSequenceDataset(Dataset):
    def __init__(self, csv_path, sequence_length=30, step=1, label=0):
        self.df = pd.read_csv(csv_path)
        self.seq_len = sequence_length
        self.step = step
        self.samples = []
        arr = self.df.drop(columns=['frame']).to_numpy(dtype=np.float32)
        n_frames = arr.shape[0]
        if n_frames >= self.seq_len:
            for start in range(0, n_frames - self.seq_len + 1, self.step):
                seq = arr[start:start+self.seq_len]
                seq = self._handle_nans(seq)
                self.samples.append((seq, label))

    def _handle_nans(self, seq):
        for col in range(seq.shape[1]):
            colvals = seq[:, col]
            if np.isnan(colvals).all():
                seq[:, col] = 0.5
            elif np.isnan(colvals).any():
                indices = np.arange(len(colvals))
                not_nan = ~np.isnan(colvals)
                seq[:, col] = np.interp(indices, indices[not_nan], colvals[not_nan])
        return seq

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, lbl = self.samples[idx]
        return torch.from_numpy(seq), torch.tensor(lbl, dtype=torch.long)

# -----------------------------
# LSTM 모델
# -----------------------------
class LSTMPoseClassifier(nn.Module):
    def __init__(self, input_size=51, hidden_size=128, num_layers=2, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,num_classes)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:,-1,:])

# -----------------------------
# 학습/검증 함수
# -----------------------------
def train_model(model, train_loader, val_loader, device, epochs=30, lr=1e-3):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()*x_batch.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        val_loss, correct = 0.0, 0
        y_true, y_pred = [], []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                logits = model(x_batch)
                val_loss += criterion(logits, y_batch).item()*x_batch.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                y_true.extend(y_batch.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

    # 혼동행렬 출력
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["walking","running"])
    disp.plot()
    plt.show()

    return history

# -----------------------------
# CSV 병합
# -----------------------------
def merge_csv(csv_dir, label):
    csv_files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
    all_samples = []
    for csv_file in csv_files:
        dataset = PoseSequenceDataset(csv_file, sequence_length=30, step=1, label=label)
        all_samples.extend(dataset.samples)
    return all_samples

# -----------------------------
# 검증/테스트
# -----------------------------
def evaluate_model(model, dataset, device):
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            logits = model(x_batch)
            preds = logits.argmax(dim=1)
            y_true.extend(y_batch.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    acc = np.mean(np.array(y_true) == np.array(y_pred))
    print(f"검증 정확도: {acc:.4f}")
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["walking","running"])
    disp.plot()
    plt.show()
    return acc

# -----------------------------
# main
# -----------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch 연산을 {device}에서 수행합니다.")

    # CSV 폴더 경로
    walking_csv_dir = "csv/walking"
    running_csv_dir = "csv/running"

    # CSV 병합
    walking_samples = merge_csv(walking_csv_dir, label=0)
    running_samples = merge_csv(running_csv_dir, label=1)

    # ConcatDataset으로 합치기
    dataset = walking_samples + running_samples
    if len(dataset) == 0:
        print("CSV 시퀀스 데이터 없음")
        return

    # train/val split
    idx = np.arange(len(dataset))
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=42)
    train_subset = [dataset[i] for i in train_idx]
    val_subset = [dataset[i] for i in val_idx]

    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

    # 모델
    model = LSTMPoseClassifier(input_size=51, num_classes=2)

    # 학습
    history = train_model(model, train_loader, val_loader, device=device, epochs=30)

    # 모델 저장
    torch.save(model.state_dict(), "walking_pose_lstm.pt")
    print("모델 저장 완료: walking_pose_lstm.pt")

    # 학습 후 평가
    evaluate_model(model, val_subset, device=device)

if __name__ == "__main__":
    main()
