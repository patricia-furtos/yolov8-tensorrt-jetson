# Raport de proiect - YOLO26n TensorRT pe Jetson Orin Nano

## Obiectiv

Evaluarea modelului YOLO26n în PyTorch FP32, ONNX și TensorRT FP32/FP16 pe Jetson Orin Nano.

## Mediu

Motorul principal este `yolo26n.pt`. Setul final conține 500 de imagini fixe din `datasets/benchmark_images/`.
Raportul tehnic al mediului se generează cu `scripts/verify_environment.py`.

## Rezultate existente

Testele locale existente în `results/` arată, pe Windows/CPU, următoarele tendințe:

- PyTorch FP32 și ONNX au fost rulate pe întregul set fix.
- ONNX a avut aproximativ 91.83% acord la nivelul cutiilor cu PyTorch.
- Comparația IoU medie dintre PyTorch și ONNX a fost aproximativ 0.9533.
- Clasele și numărul de detectări au fost identice în aproximativ 72.2% dintre imagini.

Aceste rezultate nu sunt benchmark-ul Jetson și nu pot demonstra speedup-ul TensorRT.

## Verificare față de roadmap (8 decembrie)

| Etapă | Stare verificată în repository | Ce mai lipsește |
|---|---|---|
| 1. Mediu și prima detecție | Există captura istorică `results/environment.json`; mediul PC curent cu CUDA și NVIDIA este în `results/nvidia_pc_gpu_environment.json`. | Confirmarea mediului și demonstrația pe Jetson rămân de făcut pe placă. |
| 2. Model de referință | Există scripturile de export/test/build și rezultate comparative istorice. În checkout este `yolov8n.pt`, nu `yolo26n.pt`; modelul ONNX YOLO26n și setul fix `datasets/benchmark_images/` lipsesc. | Pregătirea artefactelor și verificarea motoarelor TensorRT FP32/FP16 pe Jetson. |
| 3. Integrare TensorRT | Există scripturile pentru build și comparații, dar nu există motoare `.engine` în checkout. | Comparațiile TensorRT și validarea acurateței pe datasetul fix trebuie rulate după build pe Jetson. |
| 4. Optimizare CUDA | Ambele fișiere `.cu` au fost compilate pentru `sm_75`, iar smoke testul GPU pentru preprocesare și decodare a trecut pe GTX 1660 SUPER. | Kernelurile nu sunt conectate la un executabil TensorRT/CUDA; echivalența completă și măsurătorile end-to-end rămân de făcut. NMS GPU și transferurile optimizate sunt opționale. |
| 5. Testare și documentare | Benchmark-ul PyTorch CUDA FP32 pe PC a rulat pe cele două imagini demonstrative. Există benchmark-ul Jetson și generatorul său de raport cu CSV/grafice; RAM Jetson se măsoară prin `tegrastats`. | Benchmark-ul final TensorRT, măsurătorile RAM pe Jetson și artefactele comparative complete încă lipsesc. |

### Rezultate suplimentare pe GPU desktop (8 decembrie)

Test efectuat pe NVIDIA GeForce GTX 1660 SUPER (compute capability 7.5), PyTorch 2.11.0+cu128,
CUDA runtime 12.8, YOLO26n FP32 la 640 px. Pentru fiecare dintre cele două imagini s-au făcut
5 warm-up-uri și 30 de măsurători. Latența totală include apelul Ultralytics, preprocesarea,
transferurile și inferența; latența inference este cea raportată de Ultralytics.

| Imagine | Latență totală medie | Latență inferență medie | FPS | Detectări |
|---|---:|---:|---:|---:|
| `bus.jpg` | 16.148 ms | 8.915 ms | 61.926 | 5 |
| `zidane.jpg` | 14.846 ms | 9.228 ms | 67.359 | 3 |

CSV-ul brut este `results/nvidia_pc_gpu_benchmark.csv`, iar configurația mediului este
`results/nvidia_pc_gpu_environment.json`. Kernelurile CUDA au trecut testul GPU minimal
`tests/cuda_kernel_smoke_test.cu`; `cuda/preprocess.cu` a fost reparat pentru compilare prin
eliminarea unui caracter `W` rămas la finalul fișierului.

### Limitările dovezilor curente

- `results/environment.json` rămâne captura istorică Windows/CPU; testul GPU desktop curent este descris separat în fișierul de mediu NVIDIA.
- `results/nvidia_pc_gpu_benchmark.csv` conține doar două imagini demonstrative; setul de 500 de imagini lipsește din checkout.
- Fișierele comparative existente sunt PyTorch vs ONNX. Nu există rezultate TensorRT curente.
- Nu se poate construi ori valida integrarea CUDA/TensorRT aici; orice concluzie de performanță pe Jetson trebuie să provină din rularea pe placă.
- Metrica `peak_system_ram_delta_mb` este bazată pe citiri RAM ale întregului Jetson la interval de o secundă; include activitatea altor procese și trebuie interpretată ca estimare comparativă, nu ca utilizare izolată a procesului.

## Metodologie Jetson

Pentru fiecare variantă se va executa warm-up, sincronizare CUDA înainte și după inferență și cel puțin trei repetări pe fiecare imagine.
Se măsoară latența end-to-end, latența inferenței, preprocesarea, postprocesarea, FPS și numărul de detectări.
Memoria se colectează prin `tegrastats` ca vârf de RAM sistem peste nivelul inițial; nu este izolată per proces.

## Completare pe Jetson

1. Generează `yolo26n_fp32.engine` și `yolo26n_fp16.engine`.
2. Rulează `scripts/benchmark_jetson_yolo26.py`.
3. Rulează `scripts/generate_final_report.py`.
4. Adaugă în acest raport valorile din `results/final_benchmark_summary.csv`.
5. Atașează graficele și capturi cu detectări.

## Concluzie provizorie

Scripturile de test și kernelurile CUDA au fost validate separat pe GPU-ul desktop, dar modelul YOLO26n și datasetul fix de benchmark lipsesc din checkout. Pipeline-ul CUDA nu este integrat în aplicația TensorRT; rezultatele finale TensorRT și măsurătorile Jetson trebuie produse și validate pe placă. Până atunci, etapele 2–5 nu sunt completate.
