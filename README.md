# Vehicle Detection and Classification in Indian Traffic Using YOLOv8n

**AAI-521 Group 4 · M.S. in Artificial Intelligence, University of San Diego**
Vishal Tyagi, Manish Panjwani, Purushothama V S

Fine-tuning the smallest YOLOv8 model (YOLOv8n) to detect and classify **12 vehicle types** in mixed South Asian street traffic, including locally common vehicles such as auto-rickshaws, rickshaws, toto (electric rickshaws), and motarvans.

## Results (validation set)

| Metric | Value |
|---|---|
| Precision | 0.960 |
| Recall | 0.963 |
| mAP@0.50 | 0.979 |
| mAP@0.50:0.95 | 0.860 |
| Speed (batched, Tesla T4) | ~5.4 ms/image (0.4 pre + 2.4 inference + 2.6 post) |
| Model size | 6.5 MB (3.14 M parameters, 8.7 GFLOPs) |

- Strongest classes: bus (F1 0.997), Motorized2wheleer (0.993), autorickshaw (0.990), car (0.986), van (0.985).
- Weakest classes: truck (F1 0.871) and minitruck (0.866), which are easily confused with each other.
- Detection at IoU 0.50 is nearly solved; the gap to mAP@0.50:0.95 shows looser boxes for thin or cargo-laden vehicles (bicycle, motarvan, Motorized2wheleer).

## Dataset

- **Source:** Road Vehicle Images Dataset (Yeafi, 2021), via [Dataset Ninja](https://datasetninja.com/road-vehicle). *TODO: add one sentence on how the 12-class version was derived, since the catalog lists 3,004 images and 21 classes.*
- **Size:** 5,191 images, 3,893 train and 1,298 validation (75/25). There is no separate test split.
- **Classes (12):** Motorized2wheleer, ambasador_taxi, autorickshaw, bicycle, bus, car, minitruck, motarvan, rickshaw, toto, truck, van.
- **Imbalance:** car (179 validation instances) is about 22 times larger than toto (8).
- **Format:** YOLO text labels, one vehicle per validation image.

The dataset is not stored in this repository. Download it from the source and place it in the folder layout below.

## Method

- Start from COCO-pretrained `yolov8n.pt`; replace the 80-class head with a 12-class head (355/355 weight items transferred).
- 50 epochs, 640 x 640 images, batch 16, AdamW (auto, lr 0.000625), mixed precision, 3 warm-up epochs.
- Default augmentation (mosaic, flips, scale, translate, HSV jitter, random erasing); mosaic is turned off for the last 10 epochs.
- Training took about 1.0 hour on a Colab Tesla T4.
- Framework: Ultralytics 8.4.226 (PyTorch).

## Repository contents

```
.
├── Vehicle_Object_Detection_using_YOLOv8.ipynb   # full notebook: training, validation, plots, predictions
├── report/
│   └── Team04_FinalReport.pdf                    # final report (APA 7)
├── figures/                                      # dataset EDA, training curves, P/R/F1, mAP gap, sample predictions
├── weights/
│   └── best.pt                                   # best checkpoint (6.5 MB)
├── results/
│   └── results.csv                               # per-epoch training log
└── README.md
```

*Adjust the tree to match the files you actually upload.*

## How to reproduce

1. Open the notebook in Google Colab and select a **T4 GPU** runtime.
2. Mount Google Drive and place the dataset so it matches `data.yaml`:

   ```
   AAI-521_project/data/
   ├── train/   (images and labels)
   ├── valid/   (images and labels)
   └── test/
   ```
3. Install the dependency:

   ```bash
   pip install ultralytics
   ```
4. Run the notebook cells in order. The core training call is:

   ```python
   from ultralytics import YOLO
   model = YOLO("yolov8n.pt")
   model.train(data="data.yaml", epochs=50, imgsz=640, batch=16, device=0)
   ```
5. Validate and predict with the saved checkpoint:

   ```python
   model = YOLO("weights/best.pt")
   model.val(data="data.yaml", split="val", imgsz=640)
   model.predict(source="path/to/images", conf=0.25, save=True)
   ```

**Tip:** copy the dataset from Google Drive to local Colab storage first. Scanning labels directly on Drive took about 41 minutes for the training set and 14 minutes for the validation set.

## Limitations

- No held-out test set; the best checkpoint was selected on the validation data, so scores are likely slightly optimistic.
- Each image holds one vehicle, so crowded multi-vehicle scenes are untested.
- Toto (8) and motarvan (11) have very few validation examples, so their scores are not statistically stable.
- Speed was measured on batched validation on a T4, not on embedded hardware or live video.

## Future work

Hold out a true test set, add multi-vehicle scenes, collect more examples of toto, motarvan, truck, and minitruck, compare larger YOLOv8 variants, and benchmark exported models on edge devices.

## References

- Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* (Version 8.4.226) [Computer software]. https://github.com/ultralytics/ultralytics
- Yeafi, A. (2021). *Road vehicle images dataset* [Data set]. Dataset Ninja. https://datasetninja.com/road-vehicle
- Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. *ECCV 2014*, 740-755.
- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. *CVPR 2016*, 779-788.

## License

*TODO: add a license (for example MIT for the code). Check the dataset's own license (listed as DbCL v1.0 on Dataset Ninja) before redistributing any images.*
