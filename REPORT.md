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
| 1. Mediu și prima detecție | Există capturi de mediu și o imagine cu detecție. Captura Windows este CPU-only; există și rezultate istorice de pe un PC cu GTX 1660 SUPER. | Verificarea mediului și demonstrația pe Jetson rămân de făcut pe placă. |
| 2. Model de referință | În directorul local există `yolo26n.pt`, `yolo26n.onnx` și setul fix de 500 de imagini. Există rezultate PyTorch–ONNX pe întregul set. Aceste fișiere sunt ignorate de Git și lipsesc din checkout-ul urmărit. | Copierea artefactelor pe Jetson și construirea/verificarea motoarelor TensorRT FP32 și FP16. |
| 3. Integrare TensorRT | Există scripturi pentru build și comparații, dar nu există motoare `.engine` sau rezultate comparative TensorRT. | Build-ul, testele de detecție și validarea TensorRT față de PyTorch pe Jetson. |
| 4. Optimizare CUDA | Kernelurile au trecut, conform testelor anterioare, smoke testul pe GTX 1660 SUPER (`sm_75`). În mediul local verificat la 8 decembrie nu există CUDA Toolkit sau GPU CUDA. | Kernelurile rămân neintegrate cu TensorRT; lipsesc validarea pe imagini reale și măsurătorile end-to-end. NMS GPU și transferurile optimizate sunt opționale. |
| 5. Testare și documentare | Există benchmark-ul Jetson și generatorul de raport, plus benchmark-uri PC exploratorii. | Nu există încă benchmark final Jetson, măsurători RAM Jetson, sumar/grafice finale sau speedup TensorRT. |

### Verificare offline (8 decembrie)

Mediul `.venv` local folosește Python 3.13.7, PyTorch 2.14.1+cpu,
Ultralytics 8.4.215 și ONNX Runtime 1.32.0 cu `CPUExecutionProvider`.
CUDA nu este disponibilă, TensorRT și `nvcc` lipsesc. Toate scripturile Python
au trecut compilarea sintactică.

Comparațiile PyTorch–ONNX au fost executate din scripturile curente pe cele două
imagini demonstrative, cu fișierele CSV scrise temporar: clasele și numărul
detecțiilor au coincis în 2/2 imagini, iar IoU mediu al cutiilor a fost 0.9854.
Acesta este un test CPU limitat la două imagini, nu validare TensorRT sau Jetson.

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

- `results/environment.json` este o captură Windows/CPU. Benchmark-ul desktop NVIDIA este o măsurătoare separată și folosește doar două imagini demonstrative.
- `yolo26n.pt`, `yolo26n.onnx` și `datasets/benchmark_images/` sunt disponibile local, dar sunt excluse din Git prin `.gitignore`; un clone proaspăt nu le va conține. `yolov8n.pt` este urmărit, dar este un model YOLOv8 vechi și nu înlocuiește modelul YOLO26n cerut de scripturi.
- Fișierele comparative existente sunt PyTorch vs ONNX. Nu există rezultate TensorRT curente.
- Mediul local verificat nu are CUDA Toolkit, GPU CUDA sau TensorRT. Nu se poate construi ori valida integrarea CUDA/TensorRT aici; orice concluzie de performanță pe Jetson trebuie să provină din rularea pe placă.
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

Validarea offline confirmă că modelele locale PyTorch și ONNX rulează pe imaginile demonstrative și că scripturile Python sunt sintactic valide. Modelul YOLO26n și setul fix există doar local, nu în checkout-ul Git. Kernelurile CUDA au o validare smoke anterioară pe GPU desktop, dar nu sunt integrate în TensorRT. Motoarele, măsurătorile și concluziile finale TensorRT trebuie produse și validate pe Jetson; etapele 1–5 rămân incomplete până la acea rulare.
