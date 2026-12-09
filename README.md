# YOLO26n TensorRT pe Jetson Orin Nano

Acest proiect compară inferența YOLO26n în PyTorch FP32, ONNX și TensorRT FP32/FP16 pe NVIDIA Jetson Orin Nano.

## Structura proiectului

- `scripts/` - export, comparații, verificare și benchmark
- `cuda/` - preprocesare și decodare CUDA
- `datasets/benchmark_images/` - setul fix de 500 de imagini
- `datasets/test_images/` - imagini rapide pentru demonstrație
- `results/` - CSV-uri, grafice și rezultate de detecție

## Cerințe pe Jetson

- JetPack cu CUDA și TensorRT
- `tegrastats` disponibil (inclus cu JetPack) pentru măsurarea RAM
- Python 3.10/3.11
- PyTorch CUDA
- Ultralytics
- ONNX
- Matplotlib

PyTorch CUDA și TensorRT Python trebuie să corespundă versiunii JetPack și se instalează
conform pachetelor NVIDIA pentru Jetson; nu sunt fixate în `requirements.txt`.
Mediul virtual trebuie să poată vedea aceste pachete de sistem.

Pe Jetson se poate instala proiectul cu:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Modele și imagini de benchmark

Fișierele `*.pt`, `*.onnx`, `*.engine`, `datasets/coco/` și
`datasets/benchmark_images/` sunt excluse din Git prin `.gitignore`. Scripturile
presupun că `yolo26n.pt`, `yolo26n.onnx` și setul de 500 de imagini există local
în căile de mai sus. Înainte de rularea pe Jetson, asigură-te că aceste artefacte
sunt copiate separat pe placă; arhiva completă COCO nu este necesară pentru
scripturile de benchmark, doar directorul `datasets/benchmark_images/`.

În checkout-urile curente, `yolov8n.pt` este urmărit de Git, dar este un model
YOLOv8 vechi și nu înlocuiește `yolo26n.pt`.

## Etapa 1 - verificarea mediului

```bash
python scripts/verify_environment.py --require-jetson --output results/jetson_environment.json
python scripts/first_detection_yolo26.py
```

Livrabile: `results/jetson_environment.json`, prima detecție și mediul verificat.
Opțiunea `--output` păstrează captura existentă din `results/environment.json`.
`--require-jetson` face comanda să eșueze explicit dacă lipsesc placa, PyTorch CUDA,
TensorRT Python, `nvcc` sau `tegrastats`. Elimină acest flag doar pentru o captură
informativă pe un PC.

## Etapa 2 - export și modelul de referință

```bash
python scripts/export_onnx_yolo26.py
python scripts/test_onnx_yolo26.py
python scripts/build_tensorrt_yolo26.py --precision both
```

Motorul FP32 este `yolo26n_fp32.engine`; motorul FP16 este `yolo26n_fp16.engine`.

## Etapa 3 - comparația preciziei

```bash
python scripts/compare_predictions_yolo26.py --candidates yolo26n.onnx
python scripts/compare_boxes_yolo26.py --candidates yolo26n.onnx
python scripts/compare_pytorch_onnx_yolo26.py
```

Rezultatele sunt salvate în `results/prediction_comparison.csv` și `results/box_comparison.csv`.
Aceleași scripturi acceptă modelele TensorRT; după construirea motoarelor, compară toate variantele
pe același set de imagini:

```bash
python scripts/compare_predictions_yolo26.py --candidates yolo26n.onnx yolo26n_fp32.engine yolo26n_fp16.engine
python scripts/compare_boxes_yolo26.py --candidates yolo26n.onnx yolo26n_fp32.engine yolo26n_fp16.engine
```

Opțiunile `--reference`, `--image-dir` și `--output` permit schimbarea referinței, setului și fișierului rezultat.
Comparațiile măsoară acordul dintre implementări, nu acuratețea față de adnotări
COCO; scripturile nu calculează mAP, precizie sau recall.

## Etapa 4 - pipeline CUDA

Kernelurile din `cuda/preprocess.cu` și `cuda/postprocess.cu` implementează preprocesarea letterbox CHW
și decodarea candidaților YOLO pe GPU. Sunt însă implementări izolate: proiectul nu include încă un
executabil care să le conecteze la contextul TensorRT, să gestioneze buffer-ele și să valideze rezultatele
față de pipeline-ul Ultralytics.

Kernelurile pot fi compilate și verificate separat pe un PC cu GPU CUDA compatibil și NVCC.
Integrarea cu TensorRT și benchmark-ul final trebuie realizate pe Jetson cu versiunile potrivite
de JetPack. Kernelurile nu depind de PyTorch.

Smoke test pentru GPU-ul Orin Nano (compute capability `sm_87`):

```bash
nvcc -arch=sm_87 tests/cuda_kernel_smoke_test.cu -o /tmp/cuda_kernel_smoke_test
/tmp/cuda_kernel_smoke_test
```

Acest test verifică doar kernelurile izolate; nu demonstrează integrarea cu TensorRT.

## Etapa 5 - benchmark final

```bash
python scripts/benchmark_jetson_yolo26.py
python scripts/generate_final_report.py
```

Scriptul măsoară preprocesarea, inferența, postprocesarea, latența end-to-end, FPS și numărul mediu de detectări.
Memoria este estimată ca vârful creșterii RAM raportate de `tegrastats` față de valoarea inițială,
pentru a include și alocările TensorRT care nu apar în allocatorul PyTorch. Este o măsurare a întregului
sistem Jetson, nu o măsurare izolată per proces.
Raportul final este scris în `results/final_benchmark_summary.csv`, împreună cu graficele
`latency_comparison.png`, `fps_comparison.png` și, dacă există comparații, `accuracy_comparison.png`.
Sumarul numeric al acurateței este salvat în `results/final_accuracy_summary.csv`.

Benchmark-ul cere ambele motoare TensorRT în configurația implicită; construiește orice motor lipsă
în etapa 2 înainte de rularea finală.

## Teste rapide pe PC cu GPU NVIDIA

Acest benchmark separat rulează YOLO26n FP32 prin PyTorch CUDA pe imaginile din `datasets/test_images`.
Instalează PyTorch cu suport CUDA pentru sistemul PC-ului, apoi dependențele proiectului și rulează:

```bash
python scripts/benchmark_nvidia_pc_yolo26.py --model yolo26n.pt
```

Implicit, se fac 5 rulări de warm-up și 30 de măsurători pentru fiecare imagine. CSV-ul și detaliile
mediului GPU sunt salvate în `results/nvidia_pc_gpu_benchmark.csv` și
`results/nvidia_pc_gpu_environment.json`. Aceste măsurători nu înlocuiesc benchmark-ul Jetson și
nu includ TensorRT sau RAM-ul întregului sistem.

Pe GTX 1660 (compute capability `sm_75`), smoke testul kernelurilor CUDA poate fi compilat și rulat astfel:

```bash
nvcc -arch=sm_75 tests/cuda_kernel_smoke_test.cu -o /tmp/cuda_kernel_smoke_test
/tmp/cuda_kernel_smoke_test
```

## Limitări

Benchmark-ul final cu TensorRT FP32/FP16 și măsurarea RAM prin `tegrastats` trebuie executate pe Jetson.
Rezultatele obținute pe PC sunt doar măsurători exploratorii pentru GPU-ul desktop și nu pot fi
comparabile direct cu cele de pe Jetson.
