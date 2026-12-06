import time
import cv2
import mediapipe as mp
from picamera2 import Picamera2


# ---------------------------------------------------------
# 1. Konfiguracja kamery
# ---------------------------------------------------------

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (640, 480),
        "format": "RGB888"
    }
)

picam2.configure(config)
picam2.start()

time.sleep(1)


# ---------------------------------------------------------
# 2. Konfiguracja MediaPipe
# ---------------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# ---------------------------------------------------------
# Callback wywoływany po rozpoznaniu gestuq
# ---------------------------------------------------------

def print_result(result, output_image, timestamp_ms):

    if result.gestures:

        # Możliwe jest wykrywanie dwóch dłoni
        for hand_id, gestures in enumerate(result.gestures):

            if gestures:

                gesture = gestures[0]

                print(
                    f"Reka {hand_id + 1}: "
                    f"Gest: {gesture.category_name}, "
                    f"pewnosc: {gesture.score:.2f}"
                )


# ---------------------------------------------------------
# Opcje Gesture Recognizer
# ---------------------------------------------------------

options = GestureRecognizerOptions(

    base_options=BaseOptions(
        model_asset_path="gesture_recognizer.task"
    ),

    running_mode=VisionRunningMode.LIVE_STREAM,

    num_hands=2,

    result_callback=print_result,
)


# ---------------------------------------------------------
# 3. Uruchomienie Gesture Recognizer
# ---------------------------------------------------------

with GestureRecognizer.create_from_options(options) as recognizer:

    print("Rozpoznawanie gestow uruchomione.")
    print("Nacisnij 'q' w oknie kamery lub Ctrl+C aby zakonczyc.")

    try:

        while True:

            # -------------------------------------------------
            # Pobranie klatki z kamery
            # -------------------------------------------------

            rgb_frame = picam2.capture_array()


            # -------------------------------------------------
            # Wyświetlenie obrazu z kamery
            # -------------------------------------------------

            # OpenCV używa BGR, a kamera zwraca RGB
            bgr_frame = cv2.cvtColor(
                rgb_frame,
                cv2.COLOR_RGB2BGR
            )

            cv2.imshow(
                "Raspberry Pi - Gesture Recognition",
                bgr_frame
            )


            # -------------------------------------------------
            # Konwersja obrazu do MediaPipe Image
            # -------------------------------------------------

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )


            # -------------------------------------------------
            # Timestamp wymagany przez LIVE_STREAM
            # -------------------------------------------------

            timestamp_ms = int(
                time.monotonic() * 1000
            )


            # -------------------------------------------------
            # Asynchroniczne rozpoznanie gestu
            # -------------------------------------------------

            recognizer.recognize_async(
                mp_image,
                timestamp_ms
            )


            # -------------------------------------------------
            # Obsługa klawiatury
            # -------------------------------------------------

            # q = zakończenie programu
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


    except KeyboardInterrupt:

        print("\nProgram przerwany przez Ctrl+C.")


# ---------------------------------------------------------
# 4. Zatrzymanie kamery
# ---------------------------------------------------------

picam2.stop()

cv2.destroyAllWindows()

print("Koniec programu.")