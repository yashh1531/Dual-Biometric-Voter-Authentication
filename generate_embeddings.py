import os
import face_recognition
import numpy as np
import sqlite3
import pickle

DATASET_PATH = "dataset"

conn = sqlite3.connect("database/voters.db")
cursor = conn.cursor()

for voter_id in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, voter_id)

    if not os.path.isdir(person_path):
        continue

    embeddings = []

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)
        image = face_recognition.load_image_file(image_path)

        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            embeddings.append(encodings[0])

    if len(embeddings) > 0:
        avg_embedding = np.mean(embeddings, axis=0)

        cursor.execute("""
        UPDATE voters
        SET face_embedding = ?
        WHERE voter_id = ?
        """, (pickle.dumps(avg_embedding), int(voter_id)))

        print(f"Updated embedding for voter {voter_id}")

conn.commit()
conn.close()
print("All embeddings updated successfully.")