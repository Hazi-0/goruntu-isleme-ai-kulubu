@echo off
rem ============================================================
rem  Goruntu Isleme - AR-GE AI Kulubu : demo menusu (Windows)
rem  Cift tiklayin. Once "cv" conda ortamini kurmus olmalisiniz:
rem    conda create -n cv python=3.11 -y
rem    conda activate cv
rem    pip install -r requirements.txt
rem ============================================================
rem <nul: chcp, girdi yonlendirildiginde (echo 1| demo.bat) stdin'i tuketiyor
chcp 65001 >nul <nul
setlocal
set /a BOS=0
cd /d "%~dp0"

rem --- conda ortamini etkinlestir ---
set "CONDA_ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
    if not defined CONDA_ACT if exist "%%~P\Scripts\activate.bat" set "CONDA_ACT=%%~P\Scripts\activate.bat"
)
if defined CONDA_ACT goto conda_bulundu
call conda activate cv 2>nul
goto kontrol
:conda_bulundu
call "%CONDA_ACT%" cv

:kontrol
python -c "import cv2, torch" 1>nul 2>nul
if errorlevel 1 goto ortam_yok
goto menu

:ortam_yok
echo.
echo [HATA] "cv" ortami bulunamadi ya da paketler eksik.
echo Anaconda Prompt'u acip su uc satiri calistirin:
echo    conda create -n cv python=3.11 -y
echo    conda activate cv
echo    pip install -r requirements.txt
echo.
pause
exit /b 1

:menu
cls
echo ==============================================
echo    GÖRÜNTÜ İŞLEME - AR-GE AI KULÜBÜ DEMOLARI
echo ==============================================
echo.
echo   1. Görüntü temelleri            (3 sn)
echo   2. Konvolüsyon ve filtreler     (5 sn)
echo   3. Klasik görüntü işleme        (5 sn)
echo   4. İlk CNN                      (2-5 dk)
echo   5. Transfer learning            (15-25 dk, önce 4)
echo   6. Gimbal takip simülasyonu     (20 sn)
echo   7. YOLO A tahmin (sıfırdan)     (önce 8)
echo   8. YOLO A: veri üret + sıfırdan 10 epoch eğit (10-15 dk)
echo   9. YOLO B: COCO'dan transfer, eğit + tahmin + karşılaştır (~45 dk, internet)
echo.
echo   Kendi kameranda dene (canlı, q ile çık):
echo   K1. Yüz tespiti (Haar Cascade)
echo   K2. Renk analizi (kırmızı / yeşil / mavi)
echo   0. Çıkış
echo.
set "secim="
set /p "secim=Seçiminiz: "
rem Girdi akisi bittiyse (arka arkaya 5 bos secim) sonsuz donguye girme
if defined secim (set /a BOS=0) else (set /a BOS+=1)
if %BOS% GEQ 5 goto son
if "%secim%"=="1" goto d1
if "%secim%"=="2" goto d2
if "%secim%"=="3" goto d3
if "%secim%"=="4" goto d4
if "%secim%"=="5" goto d5
if "%secim%"=="6" goto d6
if "%secim%"=="7" goto d7
if "%secim%"=="8" goto d8
if "%secim%"=="9" goto d9
if /i "%secim%"=="K1" goto k1
if /i "%secim%"=="K2" goto k2
if "%secim%"=="0" goto son
goto menu

:d1
python dersler\01_goruntu_temelleri\goruntu_temelleri.py
set "KLASOR=dersler\01_goruntu_temelleri\ciktilar"
goto bitti
:d2
python dersler\02_konvolusyon_ve_filtreler\konvolusyon_filtreler.py
set "KLASOR=dersler\02_konvolusyon_ve_filtreler\ciktilar"
goto bitti
:d3
python dersler\03_klasik_goruntu_isleme\klasik_cv.py
set "KLASOR=dersler\03_klasik_goruntu_isleme\ciktilar"
goto bitti
:d4
python dersler\04_ilk_cnn\ilk_cnn.py
set "KLASOR=dersler\04_ilk_cnn\ciktilar"
goto bitti
:d5
if not exist "dersler\04_ilk_cnn\ciktilar\kucuk_cnn.pt" goto d5_once4
python dersler\05_transfer_learning\transfer_learning.py
set "KLASOR=dersler\05_transfer_learning\ciktilar"
goto bitti
:d5_once4
echo.
echo Transfer learning, Ders 04'ün modelini kullanır. Önce 4'ü çalıştırın.
pause
goto menu
:d6
python projeler\gimbal_takip_simulasyonu\gimbal_takip_sim.py
set "KLASOR=projeler\gimbal_takip_simulasyonu\ciktilar"
goto bitti
:d7
if not exist "dersler\06_nesne_tespiti_yolo\calismalar\sentetik\weights\best.pt" goto d7_model_yok
python dersler\06_nesne_tespiti_yolo\tahmin_et.py --mod sifirdan
set "KLASOR=dersler\06_nesne_tespiti_yolo\a_sifirdan\ciktilar"
goto bitti
:d7_model_yok
echo.
echo Eğitilmiş YOLO modeli bulunamadı. Önce 8 numarayı çalıştırın.
pause
goto menu
:d8
python dersler\06_nesne_tespiti_yolo\veri_uret.py
python dersler\06_nesne_tespiti_yolo\egit.py --mod sifirdan --epochs 10
set "KLASOR=dersler\06_nesne_tespiti_yolo\calismalar\sentetik"
goto bitti
:d9
if not exist "data\sentetik_tespit\data.yaml" python dersler\06_nesne_tespiti_yolo\veri_uret.py
python dersler\06_nesne_tespiti_yolo\egit.py --mod coco
if errorlevel 1 goto d9_hata
python dersler\06_nesne_tespiti_yolo\tahmin_et.py --mod coco
python dersler\06_nesne_tespiti_yolo\karsilastir.py
set "KLASOR=dersler\06_nesne_tespiti_yolo\b_transfer_coco\ciktilar"
goto bitti
:d9_hata
echo.
echo COCO eğitimi başarısız oldu. İnternet bağlantısını kontrol edin (yolov8n.pt indirilmeli).
pause
goto menu

:k1
python kendi_kameranda_dene\1_yuz_tespiti_haar\yuz_tespiti.py
goto menu
:k2
python kendi_kameranda_dene\2_renk_analizi\renk_analizi.py
goto menu

:bitti
echo.
if errorlevel 1 echo [UYARI] Script hata ile bitti, yukarıdaki mesaja bakın.
echo Çıktılar: %KLASOR%
if exist "%KLASOR%" start "" "%KLASOR%"
pause
goto menu

:son
endlocal
exit /b 0
