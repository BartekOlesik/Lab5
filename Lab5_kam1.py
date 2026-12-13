from picamera2 import Picamera2, Preview
from time import sleep

picam2 = Picamera2()
config = picam2.create_still_configuration()
picam2.configure(config)

picam2.start_preview(Preview.QTGL)
picam2.start()
print("Przygotowanie kamery...")
sleep(3)

picam2.capture_file("Zdjecia/zdjecie.jpg")
print("Zdjęcie zapisane jako: zdjecie.jpg")

sleep(2)
picam2.stop()
picam2.stop_preview()