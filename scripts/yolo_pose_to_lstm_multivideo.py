"""
여러 걷기 영상 자동 처리 + LSTM 학습
"""
import os
import argparse
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import platform

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("ultralytics 패키지가 필요합니다. `pip install ultralytics`")

plt.rcParams['axes.unicode_minus'] = False
if platform.system() == 'Windows':
    plt.rcParams['font.family'] = 'Malgun Gothic'

# -----------------------------
# 1) 비디오 → 포즈 CSV 저장
# -----------------------------
def extract_pose_to_csv(video_path, weights='yolov8n-pose.pt', out_csv=None, out_txt=None,
                        conf_threshold=0.25, device=None):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"비디오 파일을 찾을 수 없습니다: {video_path}")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"비디오 정보: {video_path} 총 프레임={total_frames}, 크기=({width},{height}), fps={fps})")

    device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLO(weights)
    print(f"YOLO 모델을 {device}에서 실행합니다.")

    columns = [f"kp{i}_{axis}" for i in range(17) for axis in ("x","y","conf")]
    rows = []

    if out_txt:
        txt_file = open(out_txt, 'w', encoding='utf-8')

    pbar = tqdm(total=total_frames, desc=f"포즈 추출 중: {os.path.basename(video_path)}")
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = model(rgb, conf=conf_threshold, verbose=False)
        res = results[0]
        frame_row = [np.nan]*(17*3)

        keypoints_np = getattr(res, 'keypoints', None)
        if keypoints_np is not None and keypoints_np.data.numel() > 0:
            kp_person = keypoints_np.data[0].cpu().numpy()
            xs = np.clip(kp_person[:,0]/width, 0, 1)
            ys = np.clip(kp_person[:,1]/height, 0, 1)
            confs = np.clip(kp_person[:,2], 0, 1)
            for i in range(17):
                frame_row[3*i] = float(xs[i])
                frame_row[3*i+1] = float(ys[i])
                frame_row[3*i+2] = float(confs[i])
            if out_txt:
                txt_file.write(f"Frame {frame_idx}\n")
                for i in range(17):
                    txt_file.write(f"키포인트 {i+1}: x={xs[i]:.4f}, y={ys[i]:.4f}, conf={confs[i]:.4f}\n")
                txt_file.write("\n")

        rows.append([frame_idx]+frame_row)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    if out_txt:
        txt_file.close()
        print(f"TXT 저장 완료: {out_txt}")

    df = pd.DataFrame(rows, columns=['frame']+columns)
    if not out_csv:
        out_csv = os.path.splitext(os.path.basename(video_path))[0]+".csv"
    df.to_csv(out_csv, index=False)
    print(f"CSV 저장 완료: {out_csv}, 행 수={len(df)}")
    return out_csv

# -----------------------------
# 2) Sliding Window Dataset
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
# 3) LSTM 모델 정의
# -----------------------------
class LSTMPoseClassifier(nn.Module):
    def __init__(self, input_size=51, hidden_size=128, num_layers=2, num_classes=1):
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
# 4) 학습 및 시각화
# -----------------------------
def train_model(model, train_loader, val_loader, device, epochs=30, lr=1e-3):
    model.to(device)
    criterion = nn.MSELoss()  # 다중 클래스 아닌 1클래스 학습용 예시
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()*x_batch.size(0)
        train_loss = running_loss/len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.float().unsqueeze(1).to(device)
                val_loss += criterion(model(x_batch), y_batch).item()*x_batch.size(0)
        val_loss /= len(val_loader.dataset)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

    plt.figure(figsize=(6,4))
    plt.plot(history['train_loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.legend()
    plt.show()

    return history

# -----------------------------
# 5) main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--walking_videos', type=str, nargs='+', required=True,
                        help="걷기 영상 여러 개 지정")
    parser.add_argument('--weights', type=str, default='yolov8n-pose.pt')
    parser.add_argument('--seq_len', type=int, default=30)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch 연산을 {device}에서 수행합니다.")

    # 여러 영상 처리 → CSV 생성 → 이어붙이기
    csv_files = []
    for idx, vid in enumerate(args.walking_videos):
        csv_name = f"walking_{idx}.csv"
        txt_name = f"walking_{idx}.txt"
        csv_path = extract_pose_to_csv(vid, weights=args.weights, out_csv=csv_name, out_txt=txt_name, device=device)
        csv_files.append(csv_path)

    # 모든 CSV 이어붙이기
    df_list = [pd.read_csv(f) for f in csv_files]
    combined_csv = "walking_combined.csv"
    pd.concat(df_list, ignore_index=True).to_csv(combined_csv, index=False)
    print(f"모든 CSV 이어붙이기 완료: {combined_csv}")

    # Dataset 준비
    dataset = PoseSequenceDataset(combined_csv, sequence_length=args.seq_len, step=args.step, label=0)
    if len(dataset) == 0:
        print("시퀀스 생성 실패: 프레임이 부족합니다.")
        return

    train_idx, val_idx = train_test_split(range(len(dataset)), test_size=0.2, random_state=42)
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_idx), batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_idx), batch_size=args.batch, shuffle=False)

    model = LSTMPoseClassifier(input_size=51, num_classes=1)
    history = train_model(model, train_loader, val_loader, device=device, epochs=args.epochs)

    torch.save(model.state_dict(), 'walking_pose_lstm.pt')
    print("모델 저장 완료: walking_pose_lstm.pt")

if __name__ == '__main__':
    main()
