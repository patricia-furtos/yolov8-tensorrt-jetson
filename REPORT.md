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
| 1. Mediu și prima detecție | Structura Git, scriptul de verificare, raportul `results/environment.json` și imaginea `results/first_detection.jpg` există. Raportul identifică Windows, PyTorch CPU și lipsa CUDA/TensorRT/NVCC. | Confirmarea mediului Jetson și rularea demonstrativă pe Jetson nu pot fi certificate de pe acest calculator. |
| 2. Model de referință | Modelul `.pt`, exportul `.onnx`, scripturile de export/test/build, setul fix de 500 de imagini și rezultate PyTorch/ONNX există. | Nu există motoare `.engine` TensorRT în checkout, deci FP32/FP16 nu au fost validate aici. |
| 3. Integrare TensorRT | Există scriptul de build și comparații PyTorch/ONNX. Scripturile de comparație acceptă acum mai multe modele candidate, inclusiv motoare TensorRT. | Comparațiile TensorRT, măsurătorile și validarea acurateței rămân de rulat după build-ul motoarelor pe Jetson. |
| 4. Optimizare CUDA | Există kernelurile CUDA pentru preprocesare și decodare. | Kernelurile nu sunt încă legate într-o aplicație TensorRT/CUDA; lipsesc build-ul CUDA, testele de echivalență și măsurătorile end-to-end. NMS GPU și transferurile optimizate sunt opționale. |
| 5. Testare și documentare | Există benchmark-ul Jetson și generatorul de raport cu CSV și grafice de latență/FPS; generatorul produce și sumar/grafic pentru comparația acurateței dacă există comparații. Benchmark-ul colectează RAM sistem prin `tegrastats`. README-ul documentează comenzile. | Benchmark-ul final, măsurătorile RAM pe Jetson, CSV-urile/graficele finale și demonstrația nu sunt încă produse. Etapa este planificată pentru 9–16 decembrie. |

### Limitările dovezilor curente

- `results/environment.json` este o captură Windows: `cuda_available=false`, TensorRT și `nvcc` indisponibile.
- Captura locală folosește Python 3.13.7, în timp ce README-ul indică Python 3.10/3.11 pentru mediul Jetson; mediul de pe placă trebuie verificat separat.
- `results/yolo26_benchmark_results.csv` conține două imagini de demonstrație pe CPU, nu măsurători Jetson.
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

Modelul de referință, datasetul și instrumentele de comparație sunt pregătite. Pipeline-ul CUDA nu este încă integrat în aplicație, iar rezultatele finale TensorRT și CUDA trebuie produse și validate pe Jetson. Până atunci, proiectul nu îndeplinește integral etapele 3–5.
