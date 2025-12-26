import cv2
import pyautogui
from vision.hand_tracker import HandTracker
from vision.gesture_mapper import GestureMapper
from utils.cooldown import Cooldown

GESTURE_KEY_MAP={'UP':'up','LEFT':'left','RIGHT':'right','DOWN':'down'}
COOLDOWN_SECONDS=0.6

def main():
    cap=cv2.VideoCapture(0)
    tracker=HandTracker()
    mapper=GestureMapper()
    cd=Cooldown(COOLDOWN_SECONDS)
    print("Press q to quit")
    while True:
        ret,frame=cap.read()
        if not ret: break
        lms,annot=tracker.process(frame)
        gesture=None
        if lms:
            fingers=mapper.fingers_up(lms[0])
            gesture=mapper.map_gesture(fingers)
        if gesture and cd.ready(gesture):
            pyautogui.press(GESTURE_KEY_MAP[gesture])
        cv2.imshow("Hand",annot)
        if cv2.waitKey(1)&0xFF==ord('q'): break
    cap.release(); cv2.destroyAllWindows(); tracker.close()

if __name__=='__main__':
    main()
