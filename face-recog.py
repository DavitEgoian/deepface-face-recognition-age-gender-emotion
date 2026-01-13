import os
import cv2
import numpy as np
import threading
import time
from deepface import DeepFace

dir='Dataset'
os.makedirs(dir, exist_ok=True)

def create_dataset(name):
    person=os.path.join(dir, name)
    os.makedirs(person, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can not access camera")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces= (cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                .detectMultiScale(gray, 1.3, 5))

        for (x, y, w, h) in faces:
            count+=1
            face_img=frame[y:y+h, x:x+w]
            face_path=os.path.join(person, f"{name}_{count}.jpg")
            cv2.imwrite(face_path, face_img)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow('Capture Face In Camera', frame)

        if cv2.waitKey(1) & 0xFF == ord('q') or count>=200:
            break

    cap.release()
    cv2.destroyAllWindows()





def train_dataset():
    embeddings={}
    persons = os.listdir(dir)
    print(f"Found {len(persons)} people in dataset: {persons}")

    for i in persons:
        person=os.path.join(dir, i)

        if os.path.isdir(person):
            print(f"Processing {i}...")
            embeddings[i]=[]
            images = os.listdir(person)
            total_images = len(images)
            for idx, img_name in enumerate(images):
                print(f"  [{idx+1}/{total_images}] Processing {img_name}...", end='\r')
                img_path=os.path.join(person, img_name)
                try:
                    img_embedding=DeepFace.represent(img_path, model_name='Facenet', enforce_detection=False)[0]['embedding']
                    embeddings[i].append(img_embedding)
                except Exception as e:
                    print(f"\nFailed to train image: {img_path} - {e}")
            print()
    print("Training complete.")
    return embeddings



def recognize_faces(embedding):
    cap = cv2.VideoCapture(0)

    # Threading variables
    global shared_frame, shared_results, thread_running
    shared_frame = None
    shared_results = [] # List of {'rect': (x,y,w,h), 'label': str}
    thread_running = True
    lock = threading.Lock()

    def recognition_worker():
        global shared_frame, shared_results, thread_running
        while thread_running:
            if shared_frame is not None:
                with lock:
                    frame_to_process = shared_frame.copy()

                # Process logic
                try:
                    gray = cv2.cvtColor(frame_to_process, cv2.COLOR_BGR2GRAY)
                    faces = (cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                           .detectMultiScale(gray, 1.3, 5))

                    new_results = []
                    for (x, y, w, h) in faces:
                        face_img = frame_to_process[y:y+h, x:x+w]
                        try:
                            # Analyze attributes
                            analyze = DeepFace.analyze(face_img, actions=['age', 'gender', 'emotion'], enforce_detection=False)
                            if isinstance(analyze, list): analyze = analyze[0]

                            age = analyze['age']
                            gender = analyze['gender']
                            gender = gender if isinstance(gender, str) else max(gender, key=gender.get)
                            emotion = max(analyze['emotion'], key=analyze['emotion'].get)

                            # Identify person
                            face_embedding = DeepFace.represent(face_img, model_name='Facenet', enforce_detection=False)[0]['embedding']
                            match = None
                            max_similarity = -1

                            for i, person_embedding in embedding.items():
                                for embed in person_embedding:
                                    similarity = np.dot(face_embedding, embed) / (np.linalg.norm(face_embedding) * np.linalg.norm(embed))
                                    if similarity > max_similarity:
                                        max_similarity = similarity
                                        match = i

                            if max_similarity > 0.7:
                                label = f"{match}({max_similarity:.2f})"
                            else:
                                label = "Unknown"

                            display_text = f"{label}, Age:{int(age)}, {gender}, {emotion}"

                            # Store result with center point for matching
                            cx, cy = x + w // 2, y + h // 2
                            new_results.append({'center': (cx, cy), 'text': display_text})

                        except Exception as e:
                            # print(f"Analysis error: {e}")
                            pass

                    with lock:
                        shared_results = new_results

                except Exception as e:
                    print(f"Worker error: {e}")

            time.sleep(0.05) # Yield

    # Start Worker
    worker_thread = threading.Thread(target=recognition_worker)
    worker_thread.daemon = True
    worker_thread.start()

    while True:
        ret, frame = cap.read()
        if not ret:
            print('Failed to access image')
            break

        # Update shared frame for the worker
        if thread_running:
             with lock:
                 shared_frame = frame.copy()

        # Run fast detection for UI responsiveness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = (cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                 .detectMultiScale(gray, 1.3, 5))

        # Get latest results
        current_results = []
        with lock:
            current_results = list(shared_results)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Find matching result based on proximity
            cx, cy = x + w // 2, y + h // 2

            best_match_text = "Analyzing..."
            min_dist = float('inf')

            for res in current_results:
                rcx, rcy = res['center']
                dist = ((cx - rcx)**2 + (cy - rcy)**2)**0.5
                # Verify if this result is close enough to be considered the same face
                # Threshold pixels depends on resolution, assuming 640x480, 100px is generous
                if dist < 100 and dist < min_dist:
                    min_dist = dist
                    best_match_text = res['text']

            cv2.putText(frame, best_match_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.imshow('Face Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            thread_running = False
            break

    thread_running = False
    worker_thread.join()
    cap.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    print("1.Create Face Dataset\n 2.Train Face Dataset\n 3.Recognize Faces")
    choice = input("Enter your choice: ")

    if choice=="1":
        name=input("Enter name of the person: ")
        create_dataset(name)
    elif choice=="2":
        embedding=train_dataset()
        np.save('embeddings.npy', embedding)
    elif choice=="3":
        if os.path.exists('embeddings.npy'):
            embedding=np.load('embeddings.npy', allow_pickle=True).item()
            recognize_faces(embedding)
        else:
            print("No trained dataset found. Please train the dataset first.")
    else:
        print("Invalid choice. Please try again.")
