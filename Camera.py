import cv2 as cv
from ultralytics import YOLO

yolo = YOLO("yolov8n.pt")



def find_camera():
    for index in range(5):  # Check indexes 0 through 4
        cap = cv.VideoCapture(index)
        if cap.isOpened():
            print(f"Camera found at index: {index}")
            cap.release()
            return index
        cap.release()
    print("No camera found.")
    return None

working_index = find_camera()


cap = cv.VideoCapture(0)

# Check if the camera opened successfully
if not cap.isOpened():
    print("Error: Could not open video stream or file")
    exit()
frame_count = 0

while True:
    # Read a new frame from the camera
    # ret: a boolean indicating if the frame was successfully read
    # frame: the image frame itself
    ret, frame = cap.read()

    if not ret:
        print("Error: Failed to grab frame")
        break
    results = yolo.track(frame, stream=True)
    for result in results:
        class_names = result.names 
        for box in result.boxes:
            if box.conf[0] > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cls = int(box.cls[0])
                class_name = class_names[cls]

                conf = float(box.conf[0])

                cv.rectangle(frame, (x1 , y1), (x2, y2), 2)

                cv.putText(frame, f"{class_name} {conf:.2f}",
                            (x1, max(y1 - 10, 20)), cv.FONT_HERSHEY_SIMPLEX,
                            0.6, 2)

                
    # Display the captured frame in a window named "Live Camera Feed"
    cv.imshow('Live Camera Feed', frame)

    # Break the loop when the 'q' key is pressed
    # cv2.waitKey(1) waits for 1ms for a key event
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
    
    # if frame_count > 20:
    #     break
    # frame_count += 1


# Release the video capture object and close all OpenCV windows
cap.release()
cv.destroyAllWindows()

