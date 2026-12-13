"""
Lab5 - Zadanie 3.3: rozpoznawanie prostych gestów dłoni ze zdjęcia (.jpg / .png)
MediaPipe Hand Landmarker -> 21 punktów dłoni -> proste reguły na współrzędnych.

Program sprawdza kolejno:
  1. czy palec wskazujący jest wyprostowany,
  2. czy palec środkowy jest wyprostowany,
  3. gest OK / NIE OK (kciuk w górę / kciuk w dół),
i wypisuje komentarz w konsoli. Dodatkowo zapisuje kopię zdjęcia z narysowanymi
punktami i wynikiem (<nazwa>_wynik.jpg) - przydatne do sprawozdania.

Uruchomienie (w katalogu Lab5, gdzie leży hand_landmarker.task):
    python lab5_zad3_3_gesty.py                     # domyślnie photo.jpg
    python lab5_zad3_3_gesty.py kciuk_gora.jpg
    python lab5_zad3_3_gesty.py *.jpg *.png         # kilka zdjęć naraz

Układ współrzędnych punktów MediaPipe (znormalizowany, 0..1):
  x - od lewej (0) do prawej (1) krawędzi obrazu,
  y - od górnej (0) do dolnej (1) krawędzi obrazu -> "wyżej na zdjęciu" = MNIEJSZE y,
  z - głębia względem nadgarstka; im mniejsze (bardziej ujemne), tym bliżej kamery.
"""

import math
import os
import sys

import mediapipe as mp

try:
    import cv2  # tylko do zapisu zdjęcia z narysowanym wynikiem
except ImportError:
    cv2 = None

MODEL_PATH = "hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# Numery punktów (zgodnie z rysunkiem w instrukcji)
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

# Połączenia punktów - tylko do rysowania szkieletu dłoni
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # kciuk
    (0, 5), (5, 6), (6, 7), (7, 8),            # wskazujący
    (5, 9), (9, 10), (10, 11), (11, 12),       # środkowy
    (9, 13), (13, 14), (14, 15), (15, 16),     # serdeczny
    (13, 17), (17, 18), (18, 19), (19, 20),    # mały
    (0, 17),
]


def odleglosc(a, b):
    """Odległość dwóch punktów w płaszczyźnie obrazu (x, y)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def palec_w_gore(hand, tip, pip):
    """Palec wyprostowany do góry: czubek (TIP) leży wyżej niż staw PIP,
    czyli ma MNIEJSZE y (oś y rośnie w dół obrazu)."""
    return hand[tip].y < hand[pip].y


def palec_zgiety(hand, tip, pip):
    """Palec zgięty - reguła niezależna od obrotu dłoni:
    czubek zgiętego palca jest bliżej nadgarstka niż jego staw PIP.
    Potrzebne przy geście kciuka, bo wtedy dłoń jest ustawiona bokiem."""
    return odleglosc(hand[tip], hand[WRIST]) < odleglosc(hand[pip], hand[WRIST])


def analizuj_dlon(hand):
    """Na podstawie 21 punktów zwraca stan palców i rozpoznany gest."""
    # --- 1, 2: palce wyprostowane do góry (reguła z podpowiedzi) ---
    index_up = palec_w_gore(hand, INDEX_TIP, INDEX_PIP)
    middle_up = palec_w_gore(hand, MIDDLE_TIP, MIDDLE_PIP)
    ring_up = palec_w_gore(hand, RING_TIP, RING_PIP)
    pinky_up = palec_w_gore(hand, PINKY_TIP, PINKY_PIP)

    # --- 3: gest kciuka ---
    # pozostałe cztery palce zwinięte w pięść
    piesc = all(
        palec_zgiety(hand, tip, pip)
        for tip, pip in ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
                         (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP))
    )
    # y wszystkich punktów pozostałych palców (5..20)
    reszta_y = [hand[i].y for i in range(5, 21)]

    # kciuk w górę: TIP nad IP nad MCP i czubek kciuka najwyżej z całej dłoni
    kciuk_w_gore = (hand[THUMB_TIP].y < hand[THUMB_IP].y < hand[THUMB_MCP].y
                    and hand[THUMB_TIP].y < min(reszta_y))
    # kciuk w dół: odwrotnie - czubek kciuka najniżej z całej dłoni
    kciuk_w_dol = (hand[THUMB_TIP].y > hand[THUMB_IP].y > hand[THUMB_MCP].y
                   and hand[THUMB_TIP].y > max(reszta_y))

    if kciuk_w_gore and piesc:
        kciuk = "kciuk w górę -> OK"
    elif kciuk_w_dol and piesc:
        kciuk = "kciuk w dół -> NIE OK"
    else:
        kciuk = "brak (kciuk nie wskazuje w górę ani w dół przy zaciśniętej pięści)"

    # --- komentarz końcowy (najpierw gesty kciuka, potem układy palców) ---
    if kciuk_w_gore and piesc:
        komentarz = "Gest OK - kciuk w górę"
    elif kciuk_w_dol and piesc:
        komentarz = "Gest NIE OK - kciuk w dół"
    elif index_up and middle_up and not ring_up and not pinky_up:
        komentarz = "Palec wskazujący i środkowy wyprostowane (znak V)"
    elif index_up and not middle_up and not ring_up and not pinky_up:
        komentarz = "Palec wskazujący wyprostowany"
    elif middle_up and not index_up and not ring_up and not pinky_up:
        komentarz = "Palec środkowy wyprostowany"
    elif index_up and middle_up and ring_up and pinky_up:
        komentarz = "Otwarta dłoń - wszystkie palce wyprostowane"
    else:
        komentarz = "Gest nierozpoznany"

    return {
        "index_up": index_up,
        "middle_up": middle_up,
        "ring_up": ring_up,
        "pinky_up": pinky_up,
        "piesc": piesc,
        "kciuk": kciuk,
        "komentarz": komentarz,
    }


def tak_nie(v):
    return "TAK" if v else "NIE"


def bez_ogonkow(tekst):
    """cv2.putText nie obsługuje polskich znaków."""
    return tekst.translate(str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ"))


def zapisz_podglad(plik, hand, komentarz):
    """Zapisuje kopię zdjęcia z narysowanymi punktami i komentarzem."""
    if cv2 is None:
        return None
    img = cv2.imread(plik)
    if img is None:
        return None
    h, w = img.shape[:2]
    skala = max(0.6, w / 1000)
    gr = max(1, int(2 * skala))
    pkt = [(int(lm.x * w), int(lm.y * h)) for lm in hand]

    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pkt[a], pkt[b], (0, 255, 0), gr)
    for i, p in enumerate(pkt):
        cv2.circle(img, p, gr + 3, (0, 0, 255), -1)
        cv2.putText(img, str(i), (p[0] + 6, p[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * skala, (255, 255, 255), max(1, gr - 1))

    tekst = bez_ogonkow(komentarz)
    (tw, th), _ = cv2.getTextSize(tekst, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * skala, gr)
    cv2.rectangle(img, (5, 5), (15 + tw, 20 + th), (0, 0, 0), -1)
    cv2.putText(img, tekst, (10, 12 + th), cv2.FONT_HERSHEY_SIMPLEX,
                0.8 * skala, (0, 255, 255), gr)

    nazwa, _ = os.path.splitext(plik)
    wyjscie = f"{nazwa}_wynik.jpg"
    cv2.imwrite(wyjscie, img)
    return wyjscie


def main():
    pliki = sys.argv[1:] or ["Zdjecia/photo.jpg"]

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
    )

    with HandLandmarker.create_from_options(options) as landmarker:
        for plik in pliki:
            print("=" * 60)
            if not os.path.isfile(plik):
                print(f"Brak pliku: {plik}")
                continue

            image = mp.Image.create_from_file(plik)
            print(f"Plik: {plik}  ({image.width} x {image.height})")
            result = landmarker.detect(image)

            if not result.hand_landmarks:
                print("Nie wykryto dłoni.")
                continue

            hand = result.hand_landmarks[0]
            w = analizuj_dlon(hand)

            print(f"1. Palec wskazujący wyprostowany?  {tak_nie(w['index_up'])}"
                  f"   (y8={hand[8].y:.3f}, y6={hand[6].y:.3f})")
            print(f"2. Palec środkowy wyprostowany?    {tak_nie(w['middle_up'])}"
                  f"   (y12={hand[12].y:.3f}, y10={hand[10].y:.3f})")
            print(f"3. Gest OK / NIE OK:               {w['kciuk']}"
                  f"   (y4={hand[4].y:.3f}, y3={hand[3].y:.3f}, y2={hand[2].y:.3f})")
            print(f"   (serdeczny w górę: {tak_nie(w['ring_up'])}, "
                  f"mały w górę: {tak_nie(w['pinky_up'])}, "
                  f"pięść: {tak_nie(w['piesc'])})")
            print(f">>> Komentarz: {w['komentarz']}")

            podglad = zapisz_podglad(plik, hand, w["komentarz"])
            if podglad:
                print(f"Zapisano podgląd: {podglad}")


if __name__ == "__main__":
    main()