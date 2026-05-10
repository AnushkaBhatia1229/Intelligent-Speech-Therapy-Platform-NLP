import os
import torch
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from scipy.io import wavfile

# Load wav2vec2 model
print("Loading Wav2Vec2 model... This may take 20–30 seconds.")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")

input_dir = "../data/reference_audio/"
output_dir = "../data/reference_embeddings/"
os.makedirs(output_dir, exist_ok=True)

embedding_db = {}

print("Extracting embeddings...")

for file in os.listdir(input_dir):
    if file.endswith(".wav"):
        phoneme = file.replace(".wav", "")

        wav_path = os.path.join(input_dir, file)
        sr, audio = wavfile.read(wav_path)

        # Convert to float32 for model
        audio = audio.astype("float32") / 32768.0

        # Tokenize
        inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
        
        # Extract hidden states
        with torch.no_grad():
            outputs = model(**inputs)
            embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

        # Save .npy per phoneme
        npy_path = os.path.join(output_dir, f"{phoneme}.npy")
        np.save(npy_path, embedding)

        # Add to database
        embedding_db[phoneme] = npy_path

        print(f"Saved embedding → {phoneme}.npy")

# Save master JSON database
import json
db_path = "../data/reference_phoneme_database.json"
with open(db_path, "w") as f:
    json.dump(embedding_db, f, indent=4)

print("\nAll embeddings generated successfully!")
print(f"Database saved → {db_path}")
