"""İki demonun ortak kamera açma yardımcısı."""
import os
import cv2


def kamera_ac(indeks=0):
    """Bilgisayarın kamerasını açar. Windows'ta DirectShow daha hızlı açılır."""
    kam = cv2.VideoCapture(indeks, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(indeks)
    if not kam.isOpened():
        kam = cv2.VideoCapture(indeks)
    if not kam.isOpened():
        raise SystemExit(f"Kamera {indeks} açılamadı. Başka bir uygulama (Zoom, Teams...) kamerayı kullanıyor olabilir "
                         "ya da farklı bir kamera için:  --kamera 1")
    kam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    kam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return kam
