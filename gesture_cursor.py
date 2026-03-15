import cv2
import mediapipe as mp
import pyautogui
import math


# ==============================
# Initialize MediaPipe
# ==============================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

mp_draw = mp.solutions.drawing_utils


# ==============================
# Screen Size
# ==============================

screen_width, screen_height = pyautogui.size()


# ==============================
# Webcam
# ==============================

cap = cv2.VideoCapture(0)


# ==============================
# Smoothing Variables
# ==============================

prev_x, prev_y = 0, 0
smoothing = 5


# ==============================
# Click Threshold
# ==============================

click_threshold = 30

# ==============================
# Scrolling state
# ==============================

scrolling = False

# ==============================
# Click State
# ==============================

fingers_were_close = False


# ==============================
# Main Loop
# ==============================

while True:

    success, img = cap.read()

    if not success:
        break


    img = cv2.flip(img, 1)

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_img)


    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)


            lm_list = []

            h, w, _ = img.shape


            for id, lm in enumerate(hand_landmarks.landmark):

                cx, cy = int(lm.x * w), int(lm.y * h)

                lm_list.append((id, cx, cy))


            # ==============================
            # Index fingertip
            # ==============================

            x1, y1 = lm_list[8][1], lm_list[8][2]


            # ==============================
            # Middle fingertip
            # ==============================

            x2, y2 = lm_list[12][1], lm_list[12][2]

            # ==============================
            # Thumb fingertip

            x_thumb, y_thumb = lm_list[4][1], lm_list[4][2]
            
            # ===============================
            # Distance thumb-index
            # ===============================

            thumb_index_dist = math.hypot(x_thumb - x1, y_thumb - y1)

            # Drag gesture
            if thumb_index_dist < 40:
                pyautogui.mouseDown()
            else:
                pyautogui.mouseUp()


            # Scroll gesture
            distance = math.hypot(x2 - x1, y2 - y1)

            if distance > 60:
                scrolling = True
            else:
                scrolling = False

            if scrolling:
                scroll_amount = int((prev_y - y1) / 5)
                pyautogui.scroll(scroll_amount)
            

            # ==============================
            # Convert to Screen Coordinates
            # ==============================

            screen_x = screen_width * x1 / w

            screen_y = screen_height * y1 / h


            # ==============================
            # Apply Smoothing
            # ==============================

            curr_x = prev_x + (screen_x - prev_x) / smoothing

            curr_y = prev_y + (screen_y - prev_y) / smoothing


            pyautogui.moveTo(curr_x, curr_y)


            prev_x, prev_y = curr_x, curr_y


            # ==============================
            # Draw fingertip
            # ==============================

            cv2.circle(img, (x1, y1), 8, (255, 0, 255), cv2.FILLED)


            # ==============================
            # Draw line between fingers
            # ==============================

            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 2)


            # ==============================
            # Distance Calculation
            # ==============================

            distance = math.hypot(x2 - x1, y2 - y1)


            # ==============================
            # Show Distance
            # ==============================

            cv2.putText(
                img,
                f"Dist: {int(distance)}",
                (x1, y1 - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )


            # ==============================
            # Click Logic
            # ==============================

            if distance < click_threshold and not fingers_were_close:

                pyautogui.click()

                fingers_were_close = True


                # Visual feedback
                cv2.circle(img, (x1, y1), 15, (0, 255, 0), cv2.FILLED)

                cv2.circle(img, (x2, y2), 15, (0, 255, 0), cv2.FILLED)


            elif distance >= click_threshold:

                fingers_were_close = False


    cv2.imshow("Virtual Mouse", img)


    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break


cap.release()

cv2.destroyAllWindows()