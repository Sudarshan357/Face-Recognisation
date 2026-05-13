import face_recognition
import cv2
import pickle

data = pickle.load(open("encodings.pickle", "rb"))

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, boxes)

    for (box, face_enc) in zip(boxes, encodings):
        matches = face_recognition.compare_faces(data["encodings"], face_enc)
        name = "Unknown"

        if True in matches:
            matchedIdxs = [i for (i, b) in enumerate(matches) if b]
            name = max(set([data["names"][i] for i in matchedIdxs]), key = [data["names"][i] for i in matchedIdxs].count)

        (top, right, bottom, left) = box
        cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
