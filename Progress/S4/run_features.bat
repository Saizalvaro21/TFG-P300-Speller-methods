@echo off

REM Ajusta si tu Python no está en PATH
set PYTHON=python

REM Bucle de A_01 a A_19
for /L %%i in (1,1,19) do (
    REM Formatear con cero a la izquierda
    if %%i LSS 10 (
        set ID=0%%i
    ) else (
        set ID=%%i
    )

    call set SESSION=A://TFG/physionet.org/files/bigp3bci/1.0.0/bigP3BCI-data/StudyA/A_01/SE001

    echo ================================
    echo Procesando A_!ID!
    echo Session: !SESSION!
    echo ================================

    %PYTHON% save_features64.py ^
        --session "!SESSION!" ^
        --outdir inputs/SE001_timewin64

    %PYTHON% make_xdawn_features.py ^
        --session "!SESSION!" ^
        --outdir inputs/SE001_xdawn ^
        --ncomp 3 ^
        --t0 0.0 ^
        --t1 0.6 ^
        --win 0.15 ^
        --step 0.15 ^
        --decim 2 ^
        --max-files-train 2 ^
        --max-files-test 2 ^
        --max-epochs-train 4000 ^
        --max-epochs-test 4000
)

echo Todos los sujetos procesados.
pause
