import cv2
import os
import sqlite3

# -------- STEP 1: Take User Input --------
print("Enter Voter Details")

voter_id = input("Voter ID (numeric): ")
name = input("Name: ")
demo_id = input("Fake Aadhaar / Demo ID: ")

# -------- STEP 2: Create Dataset Folder --------
save_path = f"dataset/{voter_id}"
os.makedirs(save_path, exist_ok=True)

# -------- STEP 3: Store Details in Database --------
os.makedirs("database", exist_ok=True)

conn = sqlite3.connect("database/voters.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS voters (
    voter_id INTEGER PRIMARY KEY,
    name TEXT,
    demo_id TEXT,
    face_embedding BLOB,
    has_voted INTEGER DEFAULT 0
)
""")

cursor.execute("""
INSERT OR REPLACE INTO voters (voter_id, name, demo_id, has_voted)
VALUES (?, ?, ?, 0)
""", (int(voter_id), name, demo_id))

conn.commit()
conn.close()

print("Voter details saved successfully.")

# -------- STEP 4: Face Capture --------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)
count = 0

print("Press 's' to save image, 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Face Capture", frame)
    key = cv2.waitKey(1)

    if key == ord('s') and len(faces) > 0:
        for (x, y, w, h) in faces:
            count += 1
            face = frame[y:y+h, x:x+w]

            # Resize for consistency
            face = cv2.resize(face, (160, 160))

            filename = f"{save_path}/img{count}.jpg"
            cv2.imwrite(filename, face)
            print(f"Saved {filename}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()