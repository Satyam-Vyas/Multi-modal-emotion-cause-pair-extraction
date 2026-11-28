import pandas as pd
import torch
import numpy as np
import os

def load_dialogue_features(csv_path, text_dir, audio_dir, video_dir):
    df = pd.read_csv(csv_path)

    dialogues = []
    for dialogue_id, group in df.groupby("Dialogue_ID"):
        utterances = group["Utterance"].tolist()

        text_feats, audio_feats, video_feats = [], [], []
        emotion_targets, cause_targets = [], []
 
        for _, row in group.iterrows():
            utt_id = f"D{row['Dialogue_ID']}_U{row['Utterance_ID']}"
            text_path = os.path.join(text_dir, f"text_feature_{utt_id}.npy")
            audio_path = os.path.join(audio_dir, f"audio_feature_{utt_id}.npy")
            video_path = os.path.join(video_dir, f"video_feature_{utt_id}.npy")

            if os.path.exists(text_path):
                text_feats.append(torch.tensor(np.load(text_path)))
            if os.path.exists(audio_path):
                audio_feats.append(torch.tensor(np.load(audio_path)))
            if os.path.exists(video_path):
                video_feats.append(torch.tensor(np.load(video_path)))

            emotion_targets.append(1 if "anger" in row["Label"].lower() else 0)
            cause_targets.append(1 if "cause" in row["Label"].lower() else 0)

        dialogues.append({
            "dialogue_id": dialogue_id,
            "utterances": utterances,
            "text_feat": torch.stack(text_feats),
            "audio_feat": torch.stack(audio_feats),
            "video_feat": torch.stack(video_feats),
            "emotion_target": torch.tensor(emotion_targets),
            "cause_target": torch.tensor(cause_targets),
        })
    return dialogues