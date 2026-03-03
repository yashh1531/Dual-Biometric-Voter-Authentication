import face_recognition
import sqlite3
import pickle
import numpy as np
import cv2

conn = sqlite3.connect("database/voters.db")
cursor = conn.cursor()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)

    if len(encodings) > 0:
        live_embedding = encodings[0]

        cursor.execute("SELECT voter_id, face_embedding FROM voters")
        rows = cursor.fetchall()

        for voter_id, stored_embedding in rows:
            stored_embedding = pickle.loads(stored_embedding)

            distance = np.linalg.norm(stored_embedding - live_embedding)

            if distance < 0.6:
                cv2.putText(frame, f"Match: {voter_id}",
                            (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2)

    cv2.imshow("Recognition Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()