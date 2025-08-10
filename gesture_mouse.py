import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import math
from enum import Enum

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Gesture states
class Gesture(Enum):
    NONE = 0
    POINTER = 1
    CLICK = 2
    RIGHT_CLICK = 3
    SCROLL = 4
    DRAG = 5
    SCREENSHOT = 6
    PLAY_PAUSE = 7
    SWITCH_APPS = 8
    CUT = 9
    COPY = 10
    PASTE = 11

class HandGestureController:
    def __init__(self):
        self.hands = mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.5
        )
        self.screen_width, self.screen_height = pyautogui.size()
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Control parameters
        self.click_threshold = 0.05
        self.scroll_threshold = 0.03
        self.drag_threshold = 0.7
        self.smoothing_factor = 0.5

        # State variables
        self.prev_x, self.prev_y = 0, 0
        self.current_gesture = Gesture.NONE
        self.last_gesture = Gesture.NONE
        self.last_action_time = 0
        self.action_cooldown = 0.3
        self.drag_active = False
        self.scroll_active = False
        self.prev_scroll_y = 0

        # Visual feedback
        self.feedback_text = ""
        self.feedback_timer = 0
        self.feedback_duration = 1.0

    def get_finger_state(self, landmarks):
        tip_ids = [4, 8, 12, 16, 20]
        dip_ids = [3, 7, 11, 15, 19]
        states = []
        for tip, dip in zip(tip_ids, dip_ids):
            states.append(landmarks.landmark[tip].y < landmarks.landmark[dip].y)
        return states

    def recognize_gesture(self, landmarks):
        finger_states = self.get_finger_state(landmarks)
        thumb_tip = landmarks.landmark[4]
        index_tip = landmarks.landmark[8]
        middle_tip = landmarks.landmark[12]
        ring_tip = landmarks.landmark[16]
        pinky_tip = landmarks.landmark[20]
        wrist = landmarks.landmark[0]

        thumb_index_dist = math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
        thumb_middle_dist = math.hypot(thumb_tip.x - middle_tip.x, thumb_tip.y - middle_tip.y)

        if not any(finger_states[1:]):
            return Gesture.NONE
        if finger_states[1] and not any(finger_states[2:]):
            return Gesture.POINTER
        if thumb_index_dist < self.click_threshold:
            return Gesture.CLICK
        if thumb_middle_dist < self.click_threshold:
            return Gesture.RIGHT_CLICK
        if finger_states[3] and finger_states[4]:
            return Gesture.SCROLL
        if finger_states[1] and finger_states[2] and thumb_index_dist > self.click_threshold:
            return Gesture.DRAG
        if finger_states[1] and not any(finger_states[2:]):
            return Gesture.SCREENSHOT
        if finger_states[0] and finger_states[4] and not any(finger_states[1:4]):
            return Gesture.PLAY_PAUSE
        if (finger_states[0] and finger_states[1] and
            thumb_tip.y < wrist.y and index_tip.y < wrist.y):
            return Gesture.SWITCH_APPS
        if finger_states[1] and finger_states[2]:
            angle = math.atan2(middle_tip.y - index_tip.y, middle_tip.x - index_tip.x)
            if abs(angle) > math.pi / 4:
                return Gesture.CUT
        if (finger_states[0] and finger_states[1] and 
            thumb_index_dist > self.click_threshold and 
            not any(finger_states[2:])):
            return Gesture.COPY
        if (finger_states[0] and finger_states[1] and 
            thumb_tip.y > index_tip.y and 
            not any(finger_states[2:])):
            return Gesture.PASTE
        return Gesture.NONE

    def execute_action(self, gesture, landmarks):
        current_time = time.time()
        if current_time - self.last_action_time < self.action_cooldown:
            return

        index_tip = landmarks.landmark[8]
        ring_tip = landmarks.landmark[16]

        if gesture == Gesture.CLICK:
            pyautogui.click()
            self.feedback_text = "LEFT CLICK"
            self.last_action_time = current_time

        elif gesture == Gesture.RIGHT_CLICK:
            pyautogui.rightClick()
            self.feedback_text = "RIGHT CLICK"
            self.last_action_time = current_time

        elif gesture == Gesture.SCROLL:
            if not self.scroll_active:
                self.prev_scroll_y = ring_tip.y
                self.scroll_active = True
            else:
                scroll_diff = ring_tip.y - self.prev_scroll_y
                if abs(scroll_diff) > self.scroll_threshold:
                    scroll_amount = int(-50 * scroll_diff / self.scroll_threshold)
                    pyautogui.scroll(scroll_amount)
                    self.feedback_text = "SCROLL " + ("UP" if scroll_diff < 0 else "DOWN")
                    self.prev_scroll_y = ring_tip.y

        elif gesture == Gesture.DRAG:
            if not self.drag_active:
                pyautogui.mouseDown()
                self.drag_active = True
                self.feedback_text = "DRAG START"

        elif gesture == Gesture.SCREENSHOT:
            pyautogui.hotkey('win', 'prtscr')
            self.feedback_text = "SCREENSHOT"
            self.last_action_time = current_time

        elif gesture == Gesture.PLAY_PAUSE:
            pyautogui.press('playpause')
            self.feedback_text = "PLAY/PAUSE"
            self.last_action_time = current_time

        elif gesture == Gesture.SWITCH_APPS:
            pyautogui.hotkey('alt', 'tab')
            self.feedback_text = "SWITCH APPS"
            self.last_action_time = current_time

        elif gesture == Gesture.CUT:
            pyautogui.hotkey('ctrl', 'x')
            self.feedback_text = "CUT"
            self.last_action_time = current_time

        elif gesture == Gesture.COPY:
            pyautogui.hotkey('ctrl', 'c')
            self.feedback_text = "COPY"
            self.last_action_time = current_time

        elif gesture == Gesture.PASTE:
            pyautogui.hotkey('ctrl', 'v')
            self.feedback_text = "PASTE"
            self.last_action_time = current_time

        elif gesture == Gesture.NONE:
            if self.drag_active:
                pyautogui.mouseUp()
                self.drag_active = False
                self.feedback_text = "DRAG END"
            self.scroll_active = False

    def map_to_screen(self, x, y):
        screen_x = np.interp(x, (0.1, 0.9), (0, self.screen_width))
        screen_y = np.interp(y, (0.1, 0.9), (0, self.screen_height))
        if self.prev_x == 0 and self.prev_y == 0:
            self.prev_x, self.prev_y = screen_x, screen_y
        else:
            screen_x = self.prev_x * (1 - self.smoothing_factor) + screen_x * self.smoothing_factor
            screen_y = self.prev_y * (1 - self.smoothing_factor) + screen_y * self.smoothing_factor
            self.prev_x, self.prev_y = screen_x, screen_y
        return screen_x, screen_y

    def draw_feedback(self, frame):
        cv2.putText(frame, f"Gesture: {self.current_gesture.name}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if self.feedback_text and (time.time() - self.last_action_time) < self.feedback_duration:
            cv2.putText(frame, self.feedback_text,
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        else:
            self.feedback_text = ""
        cv2.rectangle(frame,
                      (int(0.1 * frame.shape[1]), int(0.1 * frame.shape[0])),
                      (int(0.9 * frame.shape[1]), int(0.9 * frame.shape[0])), (0, 255, 0), 2)
        return frame

    def run(self):
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                continue
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                        mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2)
                    )
                    self.current_gesture = self.recognize_gesture(hand_landmarks)
                    self.execute_action(self.current_gesture, hand_landmarks)
                    if self.current_gesture in [Gesture.POINTER, Gesture.DRAG]:
                        index_tip = hand_landmarks.landmark[8]
                        screen_x, screen_y = self.map_to_screen(index_tip.x, index_tip.y)
                        pyautogui.moveTo(screen_x, screen_y)
            frame = self.draw_feedback(frame)
            cv2.imshow('Gesture Mouse Control', frame)
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    controller = HandGestureController()
    controller.run()