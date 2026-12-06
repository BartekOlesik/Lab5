import time
import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------------------------------------------------
# 1. Konfiguracja modelu klasyfikatora
# ---------------------------------------------------------

MODEL_PATH = "efficientnet_lite0.tflite"

# >>> ZADANIE 5.3 - ustawienia wypisywania do terminala
TOP_K = 3                   # ile najlepszych klas pobieramy z każdej klatki
PROG_TERMINAL = 0.40        # do terminala tylko klasy z score >= 0.40
WYPISZ_CO_N_KLATEK = 1      # 1 = każda klatka; np. 10, jeśli terminal przewija się za szybko
# <<< ZADANIE 5.3

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.ImageClassifierOptions(
    base_options=base_options,
    max_results=TOP_K,      # 3 najbardziej prawdopodobne klasy
    # >>> ZADANIE 5.3: usunięty score_threshold=0.2, żeby z KAŻDEJ klatki
    # zawsze dostać 3 najlepsze klasy (wymaganie 1). Próg 0.40 stosujemy
    # dopiero przy wypisywaniu do terminala (wymaganie 3).
)

classifier = vision.ImageClassifier.create_from_options(options)


# ---------------------------------------------------------
# >>> ZADANIE 5.3: wypisywanie wyników klasyfikacji w terminalu
# ---------------------------------------------------------

def wypisz_wyniki_terminal(classification_result):
    """Wypisuje 3 najlepsze klasy, ale tylko te z score >= PROG_TERMINAL."""

    print("--- Wyniki klasyfikacji ---")

    if not classification_result.classifications:
        print("(brak wyników)")
        return

    categories = classification_result.classifications[0].categories

    wypisano = 0
    for nr, category in enumerate(categories[:TOP_K], start=1):
        if category.score >= PROG_TERMINAL:
            print(
                f"{nr}. {category.category_name:<20} "
                f"score: {category.score:.2f} "
                f"({category.score * 100:.0f}%)"
            )
            wypisano += 1

    if wypisano == 0:
        print(f"(żadna z {TOP_K} najlepszych klas nie ma score >= {PROG_TERMINAL:.2f})")

# <<< ZADANIE 5.3


# ---------------------------------------------------------
# 2. Konfiguracja kamery Picamera2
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

# Czekamy chwilę na uruchomienie kamery
time.sleep(1)

print("Kamera uruchomiona.")
print("Nacisnij 'q', aby zakonczyc program.")


# ---------------------------------------------------------
# 3. Główna pętla programu
# ---------------------------------------------------------

prev_time = 0
nr_klatki = 0   # >>> ZADANIE 5.3: licznik klatek

try:

    while True:

        # -------------------------------------------------
        # Pobranie klatki z Picamera2
        # -------------------------------------------------

        rgb_frame = picam2.capture_array()


        # -------------------------------------------------
        # Konwersja obrazu do MediaPipe Image
        # -------------------------------------------------

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        # -------------------------------------------------
        # Klasyfikacja obrazu
        # -------------------------------------------------

        classification_result = classifier.classify(mp_image)

        # >>> ZADANIE 5.3: wyniki w terminalu
        nr_klatki += 1
        if nr_klatki % WYPISZ_CO_N_KLATEK == 0:
            wypisz_wyniki_terminal(classification_result)
        # <<< ZADANIE 5.3


        # -------------------------------------------------
        # Obliczanie FPS
        # -------------------------------------------------

        curr_time = time.time()

        fps = (
            1 / (curr_time - prev_time)
            if prev_time > 0
            else 0
        )

        prev_time = curr_time


        # -------------------------------------------------
        # Przygotowanie obrazu do OpenCV
        # -------------------------------------------------

        # Picamera2 daje nam RGB888.
        # OpenCV oczekuje obrazu BGR.
        display_frame = cv2.cvtColor(
            rgb_frame,
            cv2.COLOR_RGB2BGR
        )


        # -------------------------------------------------
        # Wyświetlenie FPS
        # -------------------------------------------------

        cv2.putText(
            display_frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


        # -------------------------------------------------
        # Wyświetlenie wyników klasyfikacji
        # -------------------------------------------------

        if classification_result.classifications:

            categories = (
                classification_result
                .classifications[0]
                .categories
            )

            for idx, category in enumerate(categories):

                label = (
                    f"{category.category_name}: "
                    f"{category.score:.2f}"
                )

                cv2.putText(
                    display_frame,
                    label,
                    (10, 70 + idx * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )


        # -------------------------------------------------
        # Wyświetlenie obrazu
        # -------------------------------------------------

        cv2.imshow(
            "MediaPipe - Image Classifier",
            display_frame
        )


        # q = zakończenie programu
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


except KeyboardInterrupt:

    print("\nProgram przerwany przez Ctrl+C.")


finally:

    # -----------------------------------------------------
    # 4. Zatrzymanie kamery i zamknięcie okien
    # -----------------------------------------------------

    picam2.stop()
    classifier.close()

    cv2.destroyAllWindows()

    print("Koniec programu.")