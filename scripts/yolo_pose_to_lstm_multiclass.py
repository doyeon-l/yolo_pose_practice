"""
전체 파이프라인 코드 (자동 다중 클래스 지원)
1) mp4 비디오 → YOLOv8n-pose 실행 → COCO 17개 관절 좌표 추출
2) 좌표 정규화 후 CSV 저장 (class별 폴더)
3) CSV → Sliding Window 시퀀스 데이터셋 생성
4) PyTorch LSTM 모델 학습 + 손실/정확도 시각화 + 혼동행렬
5) 학습된 모델 저장
"""

import os
import argparse
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import platform

# YOLO 불러오기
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
def extract_pose_to_csv(video_path, weights='yolov8n-pose.pt',
                        conf_threshold=0.25, device=None, prefix="walking"):
    """
    비디오 → CSV + TXT 저장 (자동 폴더)
    prefix: 파일명 앞에 붙는 접두사 (ex: walking, running)
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"비디오 파일을 찾을 수 없습니다: {video_path}")

    # 폴더 생성
    os.makedirs("csv", exist_ok=True)
    os.makedirs("txt", exist_ok=True)

    # 저장 경로
    out_csv = os.path.join("csv", f"{prefix}.csv")
    out_txt = os.path.join("txt", f"{prefix}.txt")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLO(weights)
    print(f"YOLO 모델을 {device}에서 실행합니다.")

    columns = [f"kp{i}_{axis}" for i in range(17) for axis in ("x","y","conf")]
    rows = []

    txt_file = open(out_txt, 'w', encoding='utf-8')

    pbar = tqdm(total=total_frames, desc=f"{prefix} 포즈 추출 중")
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

            txt_file.write(f"Frame {frame_idx}\n")
            for i in range(17):
                txt_file.write(f"키포인트 {i+1}: x={xs[i]:.4f}, y={ys[i]:.4f}, conf={confs[i]:.4f}\n")
            txt_file.write("\n")

        rows.append([frame_idx]+frame_row)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    txt_file.close()

    df = pd.DataFrame(rows, columns=['frame']+columns)
    df.to_csv(out_csv, index=False)

    print(f"CSV 저장 완료: {out_csv}")
    print(f"TXT 저장 완료: {out_txt}")
    return out_csv
# def extract_pose_to_csv(video_path, weights='yolov8n-pose.pt', out_csv='poses.csv', out_txt=None,
#                         conf_threshold=0.25, device=None):
#     if not os.path.exists(video_path):
#         raise FileNotFoundError(f"비디오 파일을 찾을 수 없습니다: {video_path}")

#     cap = cv2.VideoCapture(video_path)
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     print(f"비디오 정보: 총 프레임={total_frames}, 크기=({width},{height}), fps={fps})")

#     device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
#     model = YOLO(weights)
#     print(f"YOLO 모델을 {device}에서 실행합니다.")

#     columns = [f"kp{i}_{axis}" for i in range(17) for axis in ("x","y","conf")]
#     rows = []

#     if out_txt:
#         txt_file = open(out_txt, 'w', encoding='utf-8')

#     pbar = tqdm(total=total_frames, desc="포즈 추출 중")
#     frame_idx = 0
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = model(rgb, conf=conf_threshold, verbose=False)
#         res = results[0]
#         frame_row = [np.nan]*(17*3)

#         keypoints_np = getattr(res, 'keypoints', None)
#         if keypoints_np is not None and keypoints_np.data.numel() > 0:
#             kp_person = keypoints_np.data[0].cpu().numpy()  # 첫 번째 사람
#             xs = np.clip(kp_person[:,0]/width, 0, 1)
#             ys = np.clip(kp_person[:,1]/height, 0, 1)
#             confs = np.clip(kp_person[:,2], 0, 1)

#             for i in range(17):
#                 frame_row[3*i] = float(xs[i])
#                 frame_row[3*i+1] = float(ys[i])
#                 frame_row[3*i+2] = float(confs[i])

#             if out_txt:
#                 txt_file.write(f"Frame {frame_idx}\n")
#                 for i in range(17):
#                     txt_file.write(f"키포인트 {i+1}: x={xs[i]:.4f}, y={ys[i]:.4f}, conf={confs[i]:.4f}\n")
#                 txt_file.write("\n")

#         rows.append([frame_idx]+frame_row)
#         frame_idx += 1
#         pbar.update(1)

#     pbar.close()
#     cap.release()
#     if out_txt:
#         txt_file.close()
#         print(f"TXT 저장 완료: {out_txt}")

#     df = pd.DataFrame(rows, columns=['frame']+columns)
#     df.to_csv(out_csv, index=False)
#     print(f"CSV 저장 완료: {out_csv}, 행 수={len(df)}")
#     return out_csv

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
# 4) 학습 및 시각화
# -----------------------------
def train_model(model, train_loader, val_loader, device, classes, epochs=30, lr=1e-3):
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
        train_loss = running_loss/len(train_loader.dataset)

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
        val_acc = correct/len(val_loader.dataset)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

    # 혼동행렬 시각화
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot()
    plt.show()

    return history

def plot_history(history):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history['train_loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history['val_acc'], label='val_acc')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.show()

# -----------------------------
# 5) main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--classes', nargs='+', required=True,
                        help="클래스 이름과 영상/CSV 경로를 순서대로: walking walking.mp4 running running.mp4 ...")
    parser.add_argument('--weights', type=str, default='yolov8n-pose.pt')
    parser.add_argument('--seq_len', type=int, default=30)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch 연산을 {device}에서 수행합니다.")

    # 클래스별 데이터 처리
    if len(args.classes) % 2 != 0:
        raise ValueError("클래스와 경로는 쌍으로 입력해야 합니다. ex) walking walking.mp4 running running.mp4")

    datasets = []
    class_names = []
    os.makedirs("csv", exist_ok=True)
    os.makedirs("txt", exist_ok=True)

    for idx in range(0, len(args.classes), 2):
        cls_name = args.classes[idx]
        path = args.classes[idx+1]
        class_names.append(cls_name)

        csv_path = f"csv/{cls_name}.csv"
        txt_path = f"txt/{cls_name}.txt"

        if not os.path.exists(csv_path):
            csv_path = extract_pose_to_csv(path, weights=args.weights, out_csv=csv_path, out_txt=txt_path, device=device)

        dataset = PoseSequenceDataset(csv_path, sequence_length=args.seq_len, step=args.step, label=idx//2)
        datasets.append(dataset)

    dataset = ConcatDataset(datasets)

    if len(dataset) == 0:
        print("시퀀스 생성 실패: 프레임이 부족합니다.")
        return

    train_idx, val_idx = train_test_split(range(len(dataset)), test_size=0.2, random_state=42)
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_idx), batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_idx), batch_size=args.batch, shuffle=False)

    model = LSTMPoseClassifier(input_size=51, num_classes=len(class_names))
    history = train_model(model, train_loader, val_loader, device=device, classes=class_names, epochs=args.epochs)
    plot_history(history)

    torch.save(model.state_dict(), 'pose_lstm.pt')
    print("모델 저장 완료: pose_lstm.pt")

if __name__ == '__main__':
    main()
